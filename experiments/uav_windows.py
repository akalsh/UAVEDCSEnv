"""60/10 bounded event-jump holds with the frozen U4 weights, not offline regrouping."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uav_scale import evaluate, build, generate
from uavedcs.envs.events import SERVICING, CHARGING


class ReleaseWindow:
    def __init__(self, delta):
        self.delta = delta
        self.start = None

    def __call__(self, td, eligible):
        # Only use already scheduled service and charge completion times, not
        # future actions. An intermediate arrival wakes sleepers but never
        # extends the original window. Do not delay initial or final returns.
        now = td["clock"][:, 0]
        if self.start is None:
            self.start = torch.full_like(now, torch.inf)
        anchor = torch.minimum(now, self.start)
        releasing = (td["state"] == SERVICING) | (td["state"] == CHARGING)
        next_ready = td["due"].masked_fill(~releasing, torch.inf).amin(1)
        remaining = (~td["claimed"]).sum(1)
        hold = (now > 0) & eligible.any(1) & (remaining > eligible.sum(1))
        hold &= (next_ready > now) & (next_ready <= anchor + self.delta)
        self.start = anchor.masked_fill(~hold, torch.inf)
        return hold


def main(root, out, reference):
    sys.path.insert(0, str(root / "src"))
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    model = build().cuda()
    model.load_state_dict(
        torch.load("run_uav_01/U4_100.pt", weights_only=True, map_location="cpu")
    )
    data = generate(100, 60, 10, seed=2026)
    ix = np.random.default_rng(42).integers(0, 100, (10000, 100))
    with np.load(reference) as ref:
        for delta in (0, 1, 5, 10, 30):
            name = f"U4_60_10_w{delta}"
            evaluate(out, name, "U4", data, model, window=ReleaseWindow(delta))
            with np.load(out / f"{name}.npz") as row:
                assert row["sha"] == ref["sha"] and row["success"].all()
                if not delta:
                    np.testing.assert_array_equal(ref["actions"], row["actions"])
                n = (row["actions"][:, 1:] >= 4).sum(-1)
                mean = n.sum(1) / (n > 0).sum(1)
                diff = row["seconds"] - ref["seconds"]
                print(
                    "WINDOW",
                    delta,
                    "pickups",
                    mean.mean(),
                    "ms_diff_s",
                    diff.mean(),
                    "ci",
                    np.quantile(diff[ix].mean(1), [0.025, 0.975]),
                    "queue",
                    row["queue_s"].mean(),
                    "energy",
                    (row["flight_wh"] + row["service_wh"]).mean(),
                    flush=True,
                )
    print("WINDOW_COMPLETE")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
