"""Inference only. Reproduce gpu_run.py, then vary speed dispersion and eligible vehicles."""

from pathlib import Path
import sys

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out))
from common import model, HCVRPEnv, args, torch, json, np, linear_sum_assignment


def batch(pol, env, data, mode, delta):
    td = env.reset(data)
    b, m = td["current_node"].shape
    rows = torch.arange(b, device="cuda")[:, None]
    idx = torch.arange(m, device="cuda")
    hidden, _ = pol.encoder(td)
    td, env, cache = pol.decoder.pre_decoder_hook(td, env, hidden, 0)
    speed = td["agents_speed"]
    count = torch.zeros_like(td["current_node"])
    visits = torch.zeros_like(td["visited"], dtype=torch.long)
    length = torch.zeros(b, dtype=torch.long, device="cuda")
    bad = torch.zeros(b, dtype=torch.bool, device="cuda")
    last = torch.zeros_like(count)
    for step in range(1, 200):
        if td["done"].all():
            break
        length += (~td["done"]).reshape(b)
        logits, orig = pol.decoder(td, cache, num_starts=0)
        cur = td["current_node"]
        if mode == "orig":
            lp = logits.masked_fill(~orig, -1e9).log_softmax(-1)
            act, _, _ = pol.agent_handler(lp.argmax(-1), cur, td, probs=lp.exp())
        else:
            clock = td["current_length"] / speed
            eligible = clock <= clock.amin(1, keepdim=True) + delta
            mask = orig.clone()
            depot = (cur < m) & mask[:, :, m:].any(-1)
            if mode == "allow":
                # Only relax the compulsory departure rule for vehicles ahead of the window.
                depot &= eligible
            mask[:, idx, idx] &= ~depot
            lp = logits.masked_fill(~mask, -1e9).log_softmax(-1)
            cost = (-lp).cpu().numpy()
            cost[~mask.cpu().numpy()] = np.inf
            ib, im = np.nonzero(((cur < m) & ~mask[:, idx, idx]).cpu().numpy())
            cost[ib, im, im] = 1e9
            if mode == "gate":
                # Reserve own private dummy column, then map it to a zero-distance hold.
                ib, im = np.nonzero((~eligible).cpu().numpy())
                cost[ib, im, :] = np.inf
                cost[ib, im, im] = 0
            act = torch.from_numpy(np.stack([linear_sum_assignment(c)[1] for c in cost])).cuda()
            if mode == "gate":
                act = torch.where(eligible, act, cur)
        new = (act >= m) & (act != cur)
        count += new
        last[new] = step
        visits.scatter_add_(1, act, new.long())
        bad |= ((act < m) & (act != idx)).any(1) | (
            new & ~orig.gather(-1, act[..., None]).squeeze(-1)
        ).any(1)
        td = env.step(td.set("action", act))["next"]
        bad |= (td["used_capacity"] > td["agents_capacity"]).any(1)
    else:
        raise RuntimeError("stalled")
    assert not bad.any() and (visits[:, m:] == 1).all()
    back = (td["locs"][rows, td["current_node"]] - td["locs"][rows, td["depot_node"]]).norm(
        dim=-1
    )
    dist = td["current_length"] + back
    times = dist / speed
    ms = -env.get_reward(td, None)
    torch.testing.assert_close(times.amax(1), ms)
    return {
        k: v.tolist()
        for k, v in dict(
            speed=speed,
            count=count,
            dist=dist,
            times=times,
            ms=ms,
            steps=length,
            last=last,
            capacity=td["agents_capacity"],
        ).items()
    }


@torch.inference_mode()
def main():
    pol = model().cuda().eval()
    test = int(sys.argv[3])
    torch.manual_seed(test)
    env = HCVRPEnv(generator_params=dict(num_loc=60, num_agents=7)).to("cuda")
    data = env.generator([100]).to("cuda")
    with (out / f"probe_{test}.jsonl").open("x") as log:
        for seed in [0, 101, 202, 303]:
            if seed:
                pol.load_state_dict(
                    torch.load(args.run / f"E3_{seed}_2000.pt", weights_only=True), strict=True
                )
            base = "hard" if seed else "orig"
            trials = [(base, 0, "real"), (base, 0, "batch100"), (base, 0, "equal")]
            if seed:
                trials += [
                    (method, d, "real")
                    for method in ["gate", "allow"]
                    for d in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5]
                ]
            for mode, d, setting in trials:
                x = data.clone()
                if setting == "equal":
                    x["speed"] = (
                        data["speed"].mean(1, keepdim=True).expand_as(data["speed"]).clone()
                    )
                # Keep historical batches for exact comparisons; probes use all instances together.
                size = 10 if setting == "real" and mode == base else 100
                parts = [batch(pol, env, x[i : i + size], mode, d) for i in range(0, 100, size)]
                r = {k: sum([p[k] for p in parts], []) for k in parts[0]}
                if test == 2026 and mode == base and setting == "real":
                    prev = args.run / (f"E3_{seed}_eval.jsonl" if seed else "E0_0_eval.jsonl")
                    ref = next(
                        row
                        for row in map(json.loads, prev.read_text().splitlines())
                        if row["n"] == 60
                        and row["m"] == 7
                        and row["mode"] == ("legal" if seed else "orig")
                    )
                    assert r["ms"] == sum([b["ms"] for b in ref["batches"]], [])
                r.update(mode=mode, seed=seed, setting=setting, delta=d)
                print(json.dumps(r), file=log, flush=True)
                print(seed, mode, d, setting, np.mean(r["ms"]), np.mean(r["steps"]), flush=True)
    print("probe complete")


main()
