from pathlib import Path
import sys

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out))
from common import model, rollout, HCVRPEnv, args, torch, json, np


@torch.inference_mode()
def main():
    pol = model().cuda().eval()
    with (out / "curve.jsonl").open("x") as log:
        for n, m in [(60, 7), (500, 40), (1000, 80)]:
            torch.manual_seed(2026)
            env = HCVRPEnv(generator_params=dict(num_loc=n, num_agents=m)).to("cuda")
            data = env.generator([100]).to("cuda")
            for arm in ["E3", "E1"]:
                for seed in [101, 202, 303]:
                    for step in [500, 1000, 1500, 2000]:
                        pol.load_state_dict(
                            torch.load(args.run / f"{arm}_{seed}_{step}.pt", weights_only=True),
                            strict=True,
                        )
                        rows = [
                            rollout(pol, env, data[i : i + 10].clone(), "legal")
                            for i in range(0, 100, 10)
                        ]
                        assert not any(
                            sum(r[k])
                            for r in rows
                            for k in ["bad_visits", "overload", "foreign_depot", "bad_customer"]
                        )
                        ms = sum([r["ms"] for r in rows], [])
                        if step == 2000:
                            prev = next(
                                r
                                for r in map(
                                    json.loads,
                                    (args.run / f"{arm}_{seed}_eval.jsonl")
                                    .read_text()
                                    .splitlines(),
                                )
                                if r["n"] == n and r["m"] == m and r["mode"] == "legal"
                            )
                            assert ms == sum([r["ms"] for r in prev["batches"]], [])
                        row = dict(
                            n=n,
                            m=m,
                            arm=arm,
                            seed=seed,
                            step=step,
                            mean=np.mean(ms),
                            steps=np.mean([r["lengths"] for r in rows]),
                            ms=ms,
                        )
                        print(json.dumps(row), file=log, flush=True)
                        print(n, m, arm, seed, step, row["mean"], row["steps"], flush=True)
    print("curve complete")


main()
