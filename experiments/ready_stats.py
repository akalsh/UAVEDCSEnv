"""Paired readiness statistics. Window counts are descriptive, not rescheduled flights."""

import csv
from pathlib import Path
import sys
import numpy as np


def windows(clock, flags, delta):
    """Start each non-overlapping window on its first post-launch observation.

    Count each UAV once per window, even if it waited through several events.
    No events, including those exactly at the right endpoint, are counted twice.
    """
    valid = (clock > 0) & flags.any(1)
    t = clock[valid]
    if not len(t):
        return np.nan
    ids = flags[valid]
    i = total = groups = 0
    endpoints = np.searchsorted(t, t + delta, side="right")
    while i < len(t):
        j = endpoints[i]
        total += ids[i:j].any(0).sum()
        groups += 1
        i = j
    return total / groups


def summarize(f):
    ready, fresh, eligible = f["ready"], f["fresh"], f["eligible"]
    pickup = f["actions"] >= int(f["first"])
    clock = f["clock"]
    assert (clock[:, 0] == 0).all() and ready[:, 0].all()
    assert (np.diff(clock, axis=1) >= 0).all()
    assert not ((fresh | eligible) & ~ready).any()
    assert np.array_equal(ready.sum((1, 2)), f["decisions"])
    assert np.array_equal(pickup.sum((1, 2)), f["assigned"])
    live = (clock > 0) & ready.any(2)

    def avg(x, mask=live):
        # Average over qualifying epochs of each instance, then over instances.
        return np.divide(
            (x * mask).sum(1), mask.sum(1), out=np.full(len(x), np.nan), where=mask.any(1)
        )

    r, e, v = (x.sum(2) for x in (ready, eligible, fresh))
    vals = dict(
        success=f["success"],
        ready0=r[:, 0],
        pickup0=pickup[:, 0].sum(1),
        later=avg(r),
        later_rounds=live.sum(1),
        fresh_when_any=avg(v, live & (v > 0)),
        eligible=avg(e, live & (e > 0)),
        multi_eligible=avg(e >= 2, live & (e > 0)),
        newly_ready=avg(v),
        multi_fresh=avg(v >= 2, live & (v > 0)),
        recycled_share=((ready & ~fresh) & live[..., None]).sum((1, 2))
        / np.maximum(1, (r * live).sum(1)),
        movable=avg(f["movable"].sum(2)),
        pickup=avg(pickup.sum(2), live & pickup.any(2)),
        queue_incidence=f["queue_s"] > 0,
        energy=f["flight_wh"] + f["service_wh"],
    )
    for k in ("seconds", "metres", "queue_s", "charge_count", "public_charges", "forced"):
        vals[k] = f[k]
    for key, flag in [("release", fresh), ("dispatch", pickup)]:
        for dt in (0, 1, 5, 10, 30):
            vals[f"{key}_{dt}"] = np.array([windows(t, x, dt) for t, x in zip(clock, flag)])
    return vals


def main(folder):
    summaries = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as f:
            vals = summarize(f)
            success = vals["success"]
            row = {
                "label": path.stem,
                "sha": str(f["sha"]),
                "count": len(success),
                "success": success.mean(),
            }
            row.update(
                {
                    k: np.nanmean(v[success]) if success.any() else np.nan
                    for k, v in vals.items()
                    if k != "success"
                }
            )
            summaries.append(row)
            print(
                path.stem,
                *(
                    f"{k}={row[k]:.3f}"
                    for k in (
                        "success",
                        "ready0",
                        "pickup0",
                        "later",
                        "recycled_share",
                        "fresh_when_any",
                        "eligible",
                        "pickup",
                        "release_5",
                        "release_10",
                        "release_30",
                        "seconds",
                        "queue_s",
                        "energy",
                    )
                ),
            )
    with (folder / "ready.csv").open("x") as out:
        writer = csv.DictWriter(out, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
