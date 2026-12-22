"""Paired event-driven UAV pilot. python -I experiments/uav_pilot.py ROOT run_uav_01"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uavedcs import UAVEDCSEnv, generate
from uavedcs.policy import assign, build
from uavedcs.envs.events import READY


def digest(data):
    sha = hashlib.sha256()
    for k in sorted(data.keys()):
        sha.update(k.encode())
        sha.update(data[k].numpy().tobytes())
    return sha.hexdigest()


def simulate(env, data, arm, model=None, training=False, trace=None, *, escape=False):
    td = env.reset(data)
    if model is not None:
        hidden, _ = model.encoder(td)
        td, _, cache = model.decoder.pre_decoder_hook(td, env, hidden)
    ll = torch.zeros_like(td["load"][:, 0])
    fixes = torch.zeros_like(td["events"][:, 0])
    rounds = torch.zeros_like(fixes)
    forwards = 0
    while not td["done"].all():
        rounds += ((td["state"] == READY).any(1) & ~td["done"][:, 0]).long()
        logits = None
        if model is not None:
            logits, _ = model.decoder(td, cache)
            forwards += 1
        actions, lp, forced = assign(td, logits, arm, training, escape=escape)
        ll = ll + lp
        fixes += forced.long()
        if trace is not None:
            trace.append(actions)
        td = env.step(td.set("action", actions))["next"]
    td["forced"] = fixes
    td["rounds"] = rounds
    return td, ll, forwards


def metrics(td):
    return dict(
        success=td["success"][:, 0],
        failure=td["failure"][:, 0],
        seconds=td["clock"][:, 0],
        metres=td["distance"].sum(1),
        flight_wh=td["flight_wh"].sum(1),
        service_wh=td["service_wh"].sum(1),
        charge_count=td["charges"].sum(1),
        public_charges=td["public_charges"].sum(1),
        queue_s=td["queue_s"].sum(1),
        charge_s=td["charge_s"].sum(1),
        idle_s=td["idle_s"].sum(1),
        waits=td["waits"].sum(1),
        forced=td["forced"],
        events=td["events"][:, 0],
        decision_rounds=td["rounds"],
        decisions=td["decisions"][:, 0],
        assigned=td["pickups"][:, 0],
        delivered_kg=td["delivered"].sum(1),
    )


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def evaluate(args, env, arm, model, step, plugs):
    if model is not None:
        model.eval()
    data = generate(args.test_size, args.n, args.m, seed=args.test_seed, plugs=plugs)
    sha = digest(data)
    data = data.to(args.device)
    actions = []
    sync(args.device)
    start = time.perf_counter()
    td, _, calls = simulate(env, data, arm, model, trace=actions)
    sync(args.device)
    elapsed = time.perf_counter() - start
    rows = {k: v.cpu().tolist() for k, v in metrics(td).items()}
    success = td["success"][:, 0]
    assert not ((td["failure"] == 1) | (td["failure"] == 3)).any(), rows["failure"]
    assert (td["completed"][success]).all()
    torch.testing.assert_close(td["delivered"].sum(1)[success], td["demand"].sum(1)[success])
    if plugs >= args.m:
        assert not td["queue_s"].any()
    path = args.run / f"{arm}_{step}_p{plugs}"
    torch.save(torch.stack(actions, 1).cpu(), path.with_suffix(".pt"))
    summary = {k: round(sum(v) / len(v), 5) for k, v in rows.items()}
    row = dict(
        arm=arm,
        step=step,
        plugs=plugs,
        data_sha256=sha,
        batch_forwards=calls,
        wall_s=round(elapsed, 4),
        means=summary,
        instances=rows,
    )
    with path.with_suffix(".json").open("x") as out:
        json.dump(row, out, allow_nan=False)
    print("EVAL", arm, step, plugs, summary, flush=True)


def train(args, env, arm, initial, hashes):
    pol = build().to(args.device)
    pol.load_state_dict(initial, strict=True)
    evaluate(args, env, arm, pol, 0, 1)
    pol.train()
    optimizer = torch.optim.Adam(pol.parameters(), lr=2e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=3e-5)
    sync(args.device)
    start = time.monotonic()
    with (args.run / f"{arm}.jsonl").open("x") as log:
        for i in range(1, args.steps + 1):
            seed = args.seed * 10000 + i
            data = generate(args.batch, args.n, args.m, seed)
            sha = digest(data)
            assert hashes.setdefault(i, sha) == sha
            torch.manual_seed(seed)
            data = data[torch.arange(args.batch).repeat_interleave(4)].to(args.device)
            optimizer.zero_grad(set_to_none=True)
            td, ll, calls = simulate(env, data, arm, pol, training=True)
            reward = env.get_reward(td).reshape(-1, 4) / 1000
            adv = (reward - reward.mean(1, keepdim=True)).detach()
            loss = -(adv * ll.reshape(-1, 4)).mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                pol.parameters(), 1.0, error_if_nonfinite=True
            )
            if i == 1:
                assert norm > 0 and all(
                    p.grad is None or p.grad.isfinite().all() for p in pol.parameters()
                )
            optimizer.step()
            schedule.step()
            assert not ((td["failure"] == 1) | (td["failure"] == 3)).any(), td["failure"]
            sync(args.device)
            elapsed = time.monotonic() - start
            row = dict(
                arm=arm,
                step=i,
                data_sha256=sha,
                loss=loss.item(),
                grad_norm=norm.item(),
                success=td["success"].float().mean().item(),
                seconds=td["clock"].mean().item(),
                batch_forwards=calls,
                elapsed=round(elapsed, 3),
                peak_mb=torch.cuda.max_memory_allocated() // 1048576,
            )
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if i in (1, 3, 5, 10, args.steps) or i % 20 == 0:
                print(time.strftime("%T"), row, flush=True)
            if i % 50 == 0 or i == args.steps:
                torch.save(pol.state_dict(), args.run / f"{arm}_{i}.pt")
    for plugs in (1, args.m):
        evaluate(args, env, arm, pol, args.steps, plugs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    for key, value in [
        ("seed", 101),
        ("test-seed", 2026),
        ("steps", 100),
        ("batch", 16),
        ("test-size", 100),
        ("n", 12),
        ("m", 3),
    ]:
        parser.add_argument("--" + key, type=int, default=value)
    args = parser.parse_args()
    if args.steps < 1 or args.m < 2:
        parser.error("positive steps and at least two UAVs required")
    sys.path.insert(0, str(args.root / "src"))
    args.run.mkdir(parents=True, exist_ok=False)
    config = {k: v for k, v in vars(args).items() if k not in ("root", "run")}
    config["hardware"] = torch.cuda.get_device_name() if args.device == "cuda" else "cpu"
    print(config, flush=True)
    (args.run / "config.json").write_text(json.dumps(config, indent=2))
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    initial = build().state_dict()
    torch.save(initial, args.run / "initial.pt")
    env = UAVEDCSEnv()
    for arm in ("U0", "U1"):
        for plugs in (1, args.m):
            evaluate(args, env, arm, None, 0, plugs)
    hashes = {}
    for arm in ("U2", "U3", "U4"):
        train(args, env, arm, initial, hashes)
    print("PILOT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
