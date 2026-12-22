"""Original corridor only: recover legacy Adam, run paired low LR, then extend.

python -I experiments/uav_budget.py PARCO_ROOT NEW_RUN [--smoke | --resume STATE]
Resume writes one continuation to a fresh directory; never append to a past run.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from uav_objective import Sampler, build, digest, generate

PILOT = ROOT / "run_uav_01" / "U4_100.pt"
LEGACY = ROOT / "run_objectives_01"
PAIRS = tuple((arm, seed) for seed in (101, 202, 303) for arm in ("M", "ME"))
MODELS = (1, 10, 25, 50, 75, 100, 500, 1000, 1500, 2000)
STATES = (500, 1000, 1500, 2000)
BATCH = 16
FLOOR = 1e-5


def draw_seed(seed, step):
    return 10_000_000 + seed * 10000 + step


def optimizer(policy, low=False):
    opt = torch.optim.Adam(policy.parameters(), lr=2e-5 if low else 8e-5)
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, 500, eta_min=FLOOR)


def save(path, obj):
    # Readers see either a complete checkpoint or no checkpoint. Never replace one.
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as f:
        torch.save(obj, f)
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def check_adam(opt, step):
    if not opt.state or any(s["step"].item() != step for s in opt.state.values()):
        raise RuntimeError(f"wrong Adam update count at {step}")
    moments = [s[k].flatten() for s in opt.state.values() for k in ("exp_avg", "exp_avg_sq")]
    if not torch.isfinite(torch.cat(moments)).all():
        raise FloatingPointError(f"nonfinite Adam state at {step}")


def snapshot(policy, opt, cosine, arm, seed, step):
    check_adam(opt, step)
    return dict(
        arm=arm, seed=seed, step=step, model=policy.state_dict(),
        optimizer=opt.state_dict(), scheduler=cosine.state_dict(),
        cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
    )


def restore(policy, opt, cosine, state):
    step = state["step"]
    policy.load_state_dict(state["model"], strict=True)
    opt.load_state_dict(state["optimizer"])
    cosine.load_state_dict(state["scheduler"])
    check_adam(opt, step)
    if cosine.last_epoch != min(step, 500):
        raise RuntimeError("wrong cosine epoch")
    if step >= 500 and opt.param_groups[0]["lr"] != FLOOR:
        raise RuntimeError("expected flat continuation at 1e-5")
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])


def compare_row(row, old):
    for key in ("step", "label", "data_sha256"):
        if row[key] != old[key]:
            raise RuntimeError(f"legacy {key} mismatch {row['label']} step {row['step']}")
    return {k: abs(row[k] - old[k]) for k in
            ("seconds", "energy", "loss", "grad", "replay_err", "events")}


def compare_model(policy, path):
    old = load(path)
    current = policy.state_dict()
    if current.keys() != old.keys():
        raise RuntimeError(f"legacy keys differ: {path}")
    diffs = []
    for key, tensor in current.items():
        if tensor.dtype != old[key].dtype or tensor.shape != old[key].shape:
            raise RuntimeError(f"legacy tensor mismatch: {path} {key}")
        diffs.append((tensor.cpu().double() - old[key].double()).flatten())
    delta = torch.cat(diffs)
    return dict(different=int(delta.count_nonzero()), total=delta.numel(),
                max_abs=delta.abs().max().item(), l2=delta.norm().item())


def update(policy, sampler, opt, arm, seed, step, hashes, *, generator=generate, time_key="clock",
           failure_path=None):
    draw = draw_seed(seed, step)
    data = generator(BATCH, 60, 10, seed=draw)
    sha = digest(data)
    if hashes.setdefault((seed, step), sha) != sha:
        raise RuntimeError(f"unpaired data at {seed} {step}")
    torch.manual_seed(draw)
    data = data[torch.arange(BATCH).repeat_interleave(4)].cuda()
    td = sampler.env.reset(data)
    opt.zero_grad(set_to_none=True)
    hidden, _ = policy.encoder(td)
    end, history = sampler.sample_batch(td, hidden)
    if not end["success"].all():
        if failure_path is not None:
            bad = ~end['success'][:, 0]
            save(failure_path, dict(draw=draw, step=step, seed=seed, rows=bad.nonzero().flatten(),
                                    end={k: end[k][bad] for k in end.keys()},
                                    history={k: torch.stack(v)[:, bad] for k, v in history.items()}))
        raise RuntimeError(f"incomplete training batch: {end['failure'].flatten()}")
    seconds = end[time_key].float().flatten()
    energy = (end["flight_wh"] + end["service_wh"]).sum(1)
    if step == 1:
        first = (seconds.tolist(), energy.tolist())
        if hashes.setdefault(("first", seed), first) != first:
            raise RuntimeError(f"unpaired initial rollouts at {seed}")
    cost = 0.5 * (seconds / 1200 + energy / 650) if arm == "ME" else seconds / 1200
    ll, err = sampler.replay(td, hidden, history)
    cost = cost.view(-1, 4)
    loss = ((cost - cost.mean(1, keepdim=True)).detach() * ll.view(-1, 4)).mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
    if step == 1 and not norm > 0:
        raise RuntimeError("zero initial gradient")
    opt.step()
    if not torch.isfinite(torch.cat([p.detach().flatten() for p in policy.parameters()])).all():
        raise FloatingPointError(f"nonfinite weights at {step}")
    torch.cuda.synchronize()
    return dict(
        step=step, label=f"{arm}_{seed}", draw=draw, lr=opt.param_groups[0]["lr"],
        data_sha256=sha, seconds=seconds.mean().item(), energy=energy.mean().item(),
        loss=loss.item(), grad=norm.item(), replay_err=err, events=int(end["events"].max()),
        peak_mb=torch.cuda.max_memory_allocated() // 1048576,
    )


def train(run, policy, sampler, initial, hashes, arm, seed, *, low=False, state=None, smoke=False):
    label = f"{arm}_{seed}"
    folder = run / ("low" if low else "main")
    opt, cosine = optimizer(policy, low)
    policy.train()
    if state is None:
        policy.load_state_dict(initial, strict=True)
        start, stop = 1, 100 if low else 500
        reference = [json.loads(line) for line in (LEGACY / f"{label}.jsonl").read_text().splitlines()]
        log_path = folder / f"{label}.jsonl"
    else:
        if (state["arm"], state["seed"]) != (arm, seed):
            raise RuntimeError("wrong continuation state")
        restore(policy, opt, cosine, state)
        start, stop = state["step"] + 1, 2000
        log_path = folder / f"{label}_continue.jsonl"
    if smoke:
        stop = 1 if low else 3
    print(time.strftime("%T"), "TRAIN", folder.name, label, start, stop, flush=True)
    begin = time.monotonic()
    maxima, first_diff = {}, {}
    with log_path.open("x") as log:
        for step in range(start, stop + 1):
            row = update(policy, sampler, opt, arm, seed, step, hashes)
            if step <= 500:
                cosine.step()
            row.update(elapsed=round(time.monotonic() - begin, 3), branch=folder.name)
            if step <= 500:
                diffs = compare_row(row, reference[step - 1])
                if not low:
                    for key, diff in diffs.items():
                        if diff:
                            first_diff.setdefault(key, step)
                        maxima[key] = max(diff, maxima.get(key, 0))
                    row["legacy_abs"] = diffs
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if not low and step in (100, 500):
                weights = compare_model(policy, LEGACY / f"{label}_{step}.pt")
                matched = min(first_diff.get(k, step + 1) for k in ("seconds", "energy", "events")) - 1
                report = dict(label=label, step=step, weights=weights, first_diff=first_diff,
                              max_abs=maxima, matched_rollout_summary_prefix=matched)
                text = json.dumps(report, allow_nan=False)
                with (folder / f"{label}_{step}.compare.json").open("x") as out:
                    print(text, file=out)
                print("PREFIX_COMPARE", text, flush=True)
            if step in MODELS:
                save(folder / f"{label}_{step}.pt", policy.state_dict())
            if step in STATES or (smoke and not low and step == 2):
                path = run / "states" / f"{label}_{step}.pt"
                save(path, snapshot(policy, opt, cosine, arm, seed, step))
                if smoke:
                    # Recreate Adam from disk; the next update must still match legacy.
                    opt, cosine = optimizer(policy)
                    restore(policy, opt, cosine, load(path))
            if step in (start, 3, 10, stop) or step % 25 == 0:
                print(time.strftime("%T"), row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--resume", type=Path, help="single 500/1000/1500 state")
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=False)
    for folder in ("main", "low", "states"):
        (args.run / folder).mkdir()
    sys.path.insert(0, str(args.root / "src"))
    torch.set_num_threads(1)
    print(time.strftime("%F %T"), torch.cuda.get_device_name(), torch.__version__, args, flush=True)
    policy = build().cuda().train()
    initial = load(PILOT)
    policy.load_state_dict(initial, strict=True)
    sampler = Sampler(policy, generate(BATCH * 4, 60, 10).cuda())
    common = (args.run, policy, sampler, initial, {})
    if args.resume:
        state = load(args.resume)
        pair = state["arm"], state["seed"]
        if pair not in PAIRS or state["step"] not in STATES[:-1]:
            raise ValueError("not a resumable continuation boundary")
        train(*common, *pair, state=state)
    else:
        pairs = PAIRS[:2] if args.smoke else PAIRS
        for low in (False, True):
            for pair in pairs:
                train(*common, *pair, low=low, smoke=args.smoke)
        if args.smoke:
            print("SMOKE_COMPLETE", flush=True)
            return
        print(time.strftime("%T"), "PHASE1_COMPLETE", flush=True)
        for arm, seed in PAIRS:
            path = args.run / "states" / f"{arm}_{seed}_500.pt"
            train(*common, arm, seed, state=load(path))
    print(time.strftime("%F %T"), "BUDGET_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
