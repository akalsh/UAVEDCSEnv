"""Frozen-model probes and event traces. No windowing is applied to physical time."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uav_pilot import UAVEDCSEnv, generate, digest, build, metrics, assign, READY
from uavedcs.policy import candidate_mask


@torch.no_grad()
def evaluate(folder, label, arm, data, model, device="cuda", window=None):
    env = UAVEDCSEnv()
    sha = digest(data)
    td = env.reset(data.to(device))
    first = 1 + td["plugs"].size(1)
    if model is not None:
        model.eval()
        hidden, _ = model.encoder(td)
        td, _, cache = model.decoder.pre_decoder_hook(td, env, hidden)
    history = []
    prev_ready = torch.zeros_like(td["state"], dtype=torch.bool)
    forced = torch.zeros_like(td["events"][:, 0])
    start = time.monotonic()
    while not td["done"].all():
        ready = (td["state"] == READY) & ~td["done"]
        feasible = td["action_mask"][..., first:].any(-1)
        movable = candidate_mask(td)[..., 1:].any(-1)
        raw = model.decoder(td, cache)[0] if model is not None else None
        a, _, fix = assign(td, raw, arm)
        if window is not None:
            # Explicit scheduling intervention, not a change to event dynamics.
            a = a.masked_fill(window(td, feasible)[:, None], 0)
        history.append((td["clock"][:, 0], ready, ready & ~prev_ready, feasible, movable, a))
        prev_ready = ready
        forced += fix.long()
        td = env.step(td.set("action", a))["next"]
    elapsed = time.monotonic() - start
    clock, ready, fresh, eligible, movable, actions = [
        torch.stack(col, 1) for col in zip(*history)
    ]
    td["rounds"] = ready.any(2).sum(1)
    td["forced"] = forced
    assert torch.equal(ready.sum((1, 2)), td["decisions"][:, 0])
    assert not ((td["failure"] == 1) | (td["failure"] == 3)).any()
    ok = td["success"][:, 0]
    assert td["completed"][ok].all()
    torch.testing.assert_close(td["delivered"].sum(1)[ok], td["demand"].sum(1)[ok])
    assert not (eligible & ~ready).any()
    assert not ((actions >= first) & ~eligible).any()
    arrays = dict(
        clock=clock,
        ready=ready,
        fresh=fresh,
        eligible=eligible,
        movable=movable,
        actions=actions.short(),
        **metrics(td),
    )
    arrays = {k: v.cpu().numpy() for k, v in arrays.items()}
    with (folder / f"{label}.npz").open("xb") as out:
        np.savez_compressed(out, **arrays, sha=sha, wall=elapsed, first=first)
    row = dict(
        label=label,
        elapsed=round(elapsed, 2),
        calls=len(history),
        sha=sha,
        success=float(ok.float().mean()),
        **{
            k: float(arrays[k].mean())
            for k in ("seconds", "metres", "queue_s", "flight_wh", "forced")
        },
    )
    print(time.strftime("%T"), json.dumps(row), flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pilot", type=Path, default=Path("run_uav_01"))
    p.add_argument("--test-size", type=int, default=100)
    args = p.parse_args()
    sys.path.insert(0, str(args.root / "src"))
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    model = build().cuda()
    weights = {
        arm: torch.load(args.pilot / f"{arm}_100.pt", weights_only=True, map_location="cpu")
        for arm in ("U2", "U3", "U4")
    }

    def probe(n, m, arm, battery=1.0, plugs=1):
        data = generate(args.test_size, n, m, seed=2026, plugs=plugs, battery_scale=battery)
        if arm in weights:
            model.load_state_dict(weights[arm], strict=True)
        label = f"{arm}_{n}_{m}_b{battery:g}_p{plugs}"
        return evaluate(args.out, label, arm, data, model if arm in weights else None)

    for n, m in [(30, 5), (60, 10), (100, 20)]:
        for arm in ("U1", "U2", "U3", "U4"):
            probe(n, m, arm)
    print("SCALES_COMPLETE", flush=True)
    # One factor at a time, fixed demand/geometry and weights.
    for arm in ("U4", "U2"):
        for battery in (0.8, 1.25):
            probe(60, 10, arm, battery=battery)
        for plugs in (2, 10):
            probe(60, 10, arm, plugs=plugs)
    print("PROBES_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
