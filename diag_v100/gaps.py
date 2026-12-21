"""Paired decomposition by instance, treating the three model seeds as fixed."""

import csv
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent


def read(name):
    return list(map(json.loads, (root / name).read_text().splitlines()))


rows = read("compare.jsonl")
curves = read("curve.jsonl")
assert len(rows) == 30 and len(curves) == 72
rng = np.random.default_rng(2026)
bootstrap = rng.integers(0, 100, (10000, 100))


def ci(d):
    return np.quantile(d[bootstrap].mean(1), [0.025, 0.975])


def select(n, mode, step):
    sub = [r for r in rows if r["n"] == n and r["mode"] == mode and r["step"] == step]
    assert len(sub) == (1 if mode == "orig" else 3)
    vals = {
        k: np.mean([r[k] for r in sub], axis=0) for k in sub[0] if isinstance(sub[0][k], list)
    }
    vals["between_work"] = vals["work"] - vals["hub_work"]
    np.testing.assert_allclose(vals["work"] + vals["imbalance"], vals["ms"], atol=1e-6)
    return vals


def write(name, summary):
    with (root / name).open("x") as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys())
        w.writeheader()
        w.writerows(summary)


summary = []
slopes = []
for n in [60, 500, 1000]:
    original = select(n, "orig", 0)
    hard = select(n, "legal", 2000)
    relax = select(n, "relax", 2000)
    for mode, step in [("orig", 0), ("legal", 500), ("legal", 2000), ("relax", 2000)]:
        x = select(n, mode, step)
        gap = x["ms"] - original["ms"]
        lo, hi = ci(gap)
        pct = gap.mean() / original["ms"].mean() * 100
        delta = {
            k: (x[k] - original[k]).mean() for k in ["hub_work", "between_work", "imbalance"]
        }
        summary.append(
            dict(
                n=n,
                mode=mode,
                step=step,
                **{k: v.mean() for k, v in x.items()},
                gap=gap.mean(),
                gap_pct=pct,
                lo=lo,
                hi=hi,
                **{"delta_" + k: v for k, v in delta.items()},
            )
        )
        print(
            n,
            mode,
            step,
            "MS steps dist hub between trips gap% depot/inner/imbalance:",
            np.round(
                [
                    *[
                        x[k].mean()
                        for k in ["ms", "lengths", "dist", "hub", "between", "trips"]
                    ],
                    pct,
                    *delta.values(),
                ],
                4,
            ),
            "gap CI",
            np.round([lo, hi], 4),
        )
    diff = relax["ms"] - hard["ms"]
    print(
        "relax diff vs hard",
        diff.mean(),
        ci(diff),
        "wins",
        sum(diff < 0),
        "hard wins vs orig",
        sum(hard["ms"] < original["ms"]),
    )
    for arm in ["E3", "E1"]:
        y = np.array(
            [
                [r["ms"] for r in curves if r["n"] == n and r["arm"] == arm and r["step"] == k]
                for k in [500, 1000, 1500, 2000]
            ]
        )
        assert y.shape == (4, 3, 100)
        d = (y[-1] - y[-2]).mean(0)
        lo, hi = ci(d)
        slopes.append(
            dict(
                n=n,
                arm=arm,
                **{f"step{t}": y[j].mean() for j, t in enumerate([500, 1000, 1500, 2000])},
                last_pct=100 * d.mean() / y[-2].mean(),
                last_change=d.mean(),
                lo=lo,
                hi=hi,
            )
        )
write("gap_components.csv", summary)
write("slopes.csv", slopes)
