"""Capture actual actions; postprocessing reconstructs depot-separated trips."""

import sys
from pathlib import Path

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out))
from common import model, HCVRPEnv, args, rollout, torch, json, np, time


@torch.inference_mode()
def run():
    pol = model().cuda().eval()
    official = {k: v.clone() for k, v in pol.state_dict().items()}
    test = int(sys.argv[3])
    dest = out / f"spatial{test}"
    dest.mkdir()
    refs = {
        (r["n"], r["seed"], r["mode"]): r
        for r in map(json.loads, (out / "compare.jsonl").read_text().splitlines())
        if r["step"] in [0, 2000]
    }
    models = [(0, "orig", 0)] + [
        (s, mode, 0) for mode in ["legal", "relax"] for s in (101, 202, 303)
    ]
    experiments = models + [(s, "legal", w) for w in [1, 5, 20] for s in (101, 202, 303)]
    if "--holdout" in sys.argv:
        experiments = [e for e in models if e[1] != "relax"]
    sets = {}
    for n, m in [(60, 7), (500, 40), (1000, 80)]:
        torch.manual_seed(test)
        env = HCVRPEnv(generator_params=dict(num_loc=n, num_agents=m)).to("cuda")
        data = env.generator([100]).to("cuda")
        sets[n] = (env, data)
        td = env.reset(data.clone())
        np.savez(
            dest / f"data_{n}.npz",
            xy=td["locs"][:, m - 1 :].cpu().numpy(),
            speed=td["agents_speed"].cpu().numpy(),
            cap=td["agents_capacity"].cpu().numpy(),
            demand=td["demand"][:, 0, m - 1 :].cpu().numpy(),
        )
    for seed, mode, w in experiments:
        pol.load_state_dict(
            official
            if not seed
            else torch.load(args.run / f"E3_{seed}_2000.pt", weights_only=True),
            strict=True,
        )
        for n, (env, data) in sets.items():
            traces = []
            rows = []
            start = time.monotonic()
            for i in range(0, 100, 10):
                trace = []
                r = rollout(
                    pol, env, data[i : i + 10].clone(), mode, trace=trace, distance_weight=w
                )
                assert not any(
                    sum(r[k])
                    for k in ["bad_visits", "overload", "foreign_depot", "bad_customer"]
                )
                traces.append(torch.stack(trace, 1).short().cpu().numpy())
                rows.append(r)
            vals = {
                k: np.array(sum([r[k] for r in rows], []))
                for k in ["ms", "dist", "lengths", "trips", "hub", "between"]
            }
            if test == 2026 and w == 0:
                for k, x in vals.items():
                    np.testing.assert_array_equal(x, refs[n, seed, mode][k])
            path = dest / f"trace_{n}_{seed}_{mode}_{w}.npz"
            np.savez_compressed(path, **vals, **{f"a{i}": t for i, t in enumerate(traces)})
            print(
                path.name,
                *[round(v.mean(), 5) for v in vals.values()],
                round(time.monotonic() - start, 1),
                flush=True,
            )
    print("complete")


run()
