from pathlib import Path
import sys

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out))
from common import model, rollout, HCVRPEnv, args, torch, json, np


@torch.inference_mode()
def main():
    pol = model().cuda().eval()
    original = {k: v.clone() for k, v in pol.state_dict().items()}
    curve = {
        (r["n"], r["m"], r["seed"], r["step"]): r["ms"]
        for r in map(json.loads, (out / "curve.jsonl").read_text().splitlines())
        if r["arm"] == "E3"
    }
    with (out / "compare.jsonl").open("x") as log:
        for n, m in [(60, 7), (1000, 80), (500, 40)]:
            torch.manual_seed(2026)
            env = HCVRPEnv(generator_params=dict(num_loc=n, num_agents=m)).to("cuda")
            data = env.generator([100]).to("cuda")
            for seed in [0, 101, 202, 303]:
                for step in [0] if not seed else [2000, 500]:
                    pol.load_state_dict(
                        original
                        if not seed
                        else torch.load(args.run / f"E3_{seed}_{step}.pt", weights_only=True),
                        strict=True,
                    )
                    for mode in (
                        ["orig"]
                        if not seed
                        else ["legal", "relax"]
                        if step == 2000
                        else ["legal"]
                    ):
                        rows = [
                            rollout(pol, env, data[i : i + 10].clone(), mode)
                            for i in range(0, 100, 10)
                        ]
                        assert not any(
                            sum(r[k])
                            for r in rows
                            for k in ["bad_visits", "overload", "foreign_depot", "bad_customer"]
                        )
                        metrics = {
                            k: sum([r[k] for r in rows], [])
                            for k in [
                                "ms",
                                "lengths",
                                "dist",
                                "hub",
                                "between",
                                "trips",
                                "work",
                                "hub_work",
                                "imbalance",
                            ]
                        }
                        if mode == "orig":
                            prev = next(
                                r
                                for r in map(
                                    json.loads,
                                    (args.run / "E0_0_eval.jsonl").read_text().splitlines(),
                                )
                                if r["n"] == n and r["m"] == m and r["mode"] == "orig"
                            )
                            assert metrics["ms"] == sum([r["ms"] for r in prev["batches"]], [])
                        if mode == "legal":
                            assert metrics["ms"] == curve[n, m, seed, step]
                        print(
                            json.dumps(
                                dict(n=n, m=m, mode=mode, seed=seed, step=step, **metrics)
                            ),
                            file=log,
                            flush=True,
                        )
                        print(
                            n,
                            m,
                            seed,
                            step,
                            mode,
                            *[round(float(np.mean(v)), 4) for v in metrics.values()],
                            flush=True,
                        )
    print("complete")


main()
