from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
rows = []
b = np.random.default_rng(5).integers(0, 100, (10000, 100))
for seed in [2026, 2028]:
    f = root / f"spatial{seed}"
    d = pd.read_csv(f / "audit.csv")
    if not (f / "summary.csv").exists():
        d.groupby(["n", "mode", "weight"]).mean(numeric_only=True).drop(
            columns=["instance", "seed"]
        ).to_csv(f / "summary.csv", mode="x")
    for n in [60, 500, 1000]:
        a = d[(d.n == n) & (d["mode"] == "orig")].set_index("instance").sort_index()
        e = (
            d[(d.n == n) & (d["mode"] == "legal") & (d.weight == 0)]
            .groupby("instance")
            .mean(numeric_only=True)
        )
        assert a.index.equals(e.index) and len(e) == 100
        x = e.mean(numeric_only=True)
        y = a.mean(numeric_only=True)
        print(
            seed,
            n,
            "e0",
            y.km,
            y.ms,
            y.fleet_km,
            y.fleet_ms,
            "e3",
            x.km,
            x.ms,
            x.fleet_km,
            x.fleet_ms,
        )
        print(
            "cross,knn,nearest,regret,free_regret,util,spare",
            [
                (round(y[k], 4), round(x[k], 4))
                for k in [
                    "inner_cross",
                    "knn5",
                    "nearest",
                    "regret",
                    "free_regret",
                    "util",
                    "spare",
                ]
            ],
        )
        print(
            "time",
            np.mean(
                [
                    float(np.load(f / "repaired" / f"{n}_{s}.npz")["seconds"])
                    for s in [101, 202, 303]
                ]
            ),
        )
        for k in ["km", "order_km", "same_km", "swap_km", "fleet_km", "ms", "fleet_ms"]:
            g = x[k] / y[k] - 1
            gap = x[k] - y[k]
            raw = k.split("_")[-1]
            closed = 1 - gap / (x[raw] - y[raw])
            ci = np.percentile(
                100 * (e[k].values[b].mean(1) / a[k].values[b].mean(1) - 1), [2.5, 97.5]
            )
            print(k, round(g * 100, 2), round(closed * 100, 2), ci.round(2))
            rows.append(
                dict(
                    seed=seed,
                    n=n,
                    metric=k,
                    orig=y[k],
                    e3=x[k],
                    gap_pct=g * 100,
                    gap_low=ci[0],
                    gap_high=ci[1],
                    gap_closed_pct=closed * 100,
                )
            )
pd.DataFrame(rows).to_csv(root / "spatial_paired.csv", index=False, mode="x")
