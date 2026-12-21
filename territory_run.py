from pathlib import Path
import sys

import hashlib
import json
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
sys.path.insert(0, str(here / "diag_v100"))
from common import args, model, HCVRPEnv, rollout
from territory_model import build


def train(pol, arm, seed, check=False):
    name = f"{arm}_{seed}"
    ref = list(
        map(json.loads, (here / "v100_01" / f"E3_{seed}.jsonl").read_text().splitlines())
    )
    assert len(ref) == 2000
    import random

    env = HCVRPEnv().to("cuda")
    pol.train()
    opt = torch.optim.Adam(pol.parameters(), lr=1.5e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 2000, eta_min=2e-5)
    rng = random.Random(seed)
    start = time.monotonic()
    digest = hashlib.sha256()
    with (args.run / (name + ".jsonl")).open("x") as log:
        for step in range(1, 4 if check else 2001):
            n, m = rng.randint(60, 100), rng.randint(3, 7)
            env.generator.num_loc, env.generator.num_agents = n, m
            torch.manual_seed(seed * 10000 + step)
            data = env.generator([16])
            for k in sorted(data.keys()):
                digest.update(data[k].numpy().tobytes())
            assert digest.hexdigest() == ref[step - 1]["data_sha256"], (
                "training data mismatch",
                step,
            )
            data = data[torch.arange(16).repeat_interleave(4)].to("cuda")
            opt.zero_grad(set_to_none=True)
            r, ll, t = rollout(pol, env, data, "A", True)
            r = r.reshape(16, 4)
            adv = (r - r.mean(1, keepdim=True)).detach()
            loss = -(adv[..., None] * ll.reshape(16, 4, m)).mean()
            loss.backward()
            if step == 1:
                assert abs(-r.mean().item() - ref[0]["ms"]) < 1e-5
                assert abs(loss.item() - ref[0]["loss"]) < 1e-5
                for k, v in pol.territory.named_parameters():
                    assert v.grad is not None and v.grad.norm() > 0, k
                    print(name, "initial gradient", k, v.grad.norm().item())
            norm = torch.nn.utils.clip_grad_norm_(
                pol.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            schedule.step()
            row = dict(
                step=step,
                n=n,
                m=m,
                ms=-r.mean().item(),
                steps=t,
                loss=loss.item(),
                norm=norm.item(),
                data_sha256=digest.hexdigest(),
                seconds=round(time.monotonic() - start, 3),
                peak_MB=torch.cuda.max_memory_allocated() // 1048576,
            )
            print(json.dumps(row), file=log, flush=True)
            if step in (1, 5, 10) or step % 25 == 0:
                print(time.strftime("%F %T"), name, row, flush=True)
            if step % 500 == 0:
                torch.save(pol.state_dict(), args.run / f"{name}_{step}.pt")
                tmp = args.run / f"{name}.tmp"
                torch.save(
                    dict(
                        step=step,
                        model=pol.state_dict(),
                        opt=opt.state_dict(),
                        schedule=schedule.state_dict(),
                        rng=rng.getstate(),
                    ),
                    tmp,
                )
                tmp.replace(args.run / f"{name}_latest.pt")


@torch.inference_mode()
def evaluate(pol, arm, seed, check=False):
    name = f"{arm}_{seed}"
    pol.eval()
    log = (args.run / f"{name}_eval.jsonl").open("x")
    scales = [(60, 7), (500, 40), (1000, 80), (60, 3), (60, 5), (100, 7), (100, 25)]
    for n, m in scales[:1] if check else scales:
        torch.manual_seed(2026)
        env = HCVRPEnv(generator_params=dict(num_loc=n, num_agents=m)).to("cuda")
        data = env.generator([100]).to("cuda")
        for mode in ["legal", "relax"]:
            vals = []
            traces = []
            torch.cuda.synchronize()
            begin = time.monotonic()
            for i in range(0, 100, 10):
                trace = []
                res = rollout(pol, env, data[i : i + 10].clone(), mode, trace=trace)
                assert not any(
                    sum(res[k])
                    for k in ["bad_visits", "overload", "foreign_depot", "bad_customer"]
                )
                traces.append(torch.stack(trace, 1).cpu().numpy())
                vals.append(res)
            torch.cuda.synchronize()
            seconds = time.monotonic() - begin
            owners = np.full((100, n), -1, dtype=int)
            for j, actions in enumerate(traces):
                b, t, v = np.nonzero(actions >= m)
                owners[j * 10 + b, actions[b, t, v] - m] = v
            assert owners.min() >= 0
            locs = data["locs"].cpu().numpy()
            purity = []
            for xy, own in zip(locs, owners):
                nn = cKDTree(xy).query(xy, k=6)[1][:, 1:]
                purity.append(float(100 * np.mean(own[nn] == own[:, None])))
            metrics = {
                k: sum([r[k] for r in vals], [])
                for k in ["ms", "lengths", "dist", "hub", "between", "trips"]
            }
            metrics["knn5"] = purity
            np.savez_compressed(
                args.run / f"{name}_{n}_{m}_{mode}.npz", owners=owners, **metrics
            )
            row = dict(
                n=n,
                m=m,
                mode=mode,
                seconds=seconds,
                **{k: float(np.mean(v)) for k, v in metrics.items()},
            )
            print(json.dumps(row), file=log, flush=True)
            print(name, row, flush=True)
    log.close()


def main():
    arm = sys.argv[3]
    seed = int(sys.argv[4])
    check = "--check" in sys.argv
    args.run.mkdir(exist_ok=True, parents=True)
    if arm == "E3":
        pol = model().cuda()
        pol.load_state_dict(
            torch.load(here / "v100_01" / f"E3_{seed}_2000.pt", weights_only=True), strict=True
        )
        evaluate(pol, arm, seed, check)
        return
    pol = build(arm)
    if check:
        with torch.inference_mode():
            env = HCVRPEnv(generator_params=dict(num_loc=60, num_agents=7)).to("cuda")
            torch.manual_seed(2026)
            data = env.generator([10]).to("cuda")
            pol.territory.reset(env.reset(data.clone()))
            assert not pol.territory.margin(env.reset(data.clone())).any()
            baseline = model().cuda().eval()
            for mode in ["legal", "relax"]:
                refs = []
                acts = []
                rollout(baseline, env, data.clone(), mode, trace=refs)
                rollout(pol.eval(), env, data.clone(), mode, trace=acts)
                assert torch.equal(torch.stack(refs), torch.stack(acts))
            print("Initial actions match in both modes")
        train(pol, arm, seed, check=True)
        evaluate(pol, arm, seed, check=True)
        print("CHECK PASSED", arm, seed, flush=True)
        return
    train(pol, arm, seed)
    evaluate(pol, arm, seed)


main()
