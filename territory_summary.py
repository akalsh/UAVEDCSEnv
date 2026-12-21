"""Paired E3/E5/E6 ablation, measured before any local search."""

from pathlib import Path
import sys
import json
import csv
import numpy as np

root = Path(__file__).resolve().parent
folder = Path(sys.argv[1])
seeds = [101, 202, 303]
arms = ["E3", "E5", "E6"]
if "--baseline-check" in sys.argv:
    seeds = [101]
    arms = ["E3"]
refs = {}
for line in (root / "diag_v100/compare.jsonl").read_text().splitlines():
    r = json.loads(line)
    if r["step"] in [0, 2000]:
        refs[r["n"], r["m"], r["mode"], r["seed"]] = r
rows = []
for n, m in [(60, 7), (500, 40), (1000, 80), (60, 3), (60, 5), (100, 7), (100, 25)]:
    official = refs.get((n, m, "orig", 0))
    for mode in ["relax", "legal"]:
        for arm in arms:
            data = []
            for seed in seeds:
                with np.load(folder / f"{arm}_{seed}_{n}_{m}_{mode}.npz") as f:
                    data.append(
                        {k: f[k] for k in ["ms", "lengths", "dist", "knn5", "hub", "trips"]}
                    )
                    assert f["owners"].shape == (100, n) and f["owners"].min() >= 0
                    if official and arm == "E3":
                        for k in ["ms", "lengths", "dist"]:
                            np.testing.assert_array_equal(f[k], refs[n, m, mode, seed][k])
            vals = {k: np.stack([d[k] for d in data]) for k in data[0]}
            avg = {k: v.mean() for k, v in vals.items()}
            if arm == "E3":
                base = vals
            row = dict(
                n=n,
                m=m,
                mode=mode,
                arm=arm,
                **avg,
                ms_sd=vals["ms"].mean(1).std(ddof=1 if len(seeds) > 1 else 0),
                ms_vs_E3_pct=100 * (avg["ms"] / base["ms"].mean() - 1),
                dist_vs_E3_pct=100 * (avg["dist"] / base["dist"].mean() - 1),
                knn5_change_pp=avg["knn5"] - base["knn5"].mean(),
                dist_wins=int((vals["dist"].mean(0) < base["dist"].mean(0)).sum()),
                dist_gap_pct="",
                ms_gap_pct="",
                fraction_excess_removed="",
            )
            if official:
                dist0 = np.mean(official["dist"])
                row.update(
                    dist_gap_pct=100 * (avg["dist"] / dist0 - 1),
                    ms_gap_pct=100 * (avg["ms"] / np.mean(official["ms"]) - 1),
                    fraction_excess_removed=(base["dist"].mean() - avg["dist"])
                    / (base["dist"].mean() - dist0),
                )
            rows.append(row)
if len(arms) > 1:
    for arm in ["E5", "E6"]:
        for seed in seeds:
            logs = [
                list(map(json.loads, p.read_text().splitlines()))
                for p in [folder / f"{arm}_{seed}.jsonl", root / "v100_01" / f"E3_{seed}.jsonl"]
            ]
            assert all(len(log) == 2000 for log in logs)
            assert all(x["data_sha256"] == y["data_sha256"] for x, y in zip(*logs))
    with (folder / "paired.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
print("Validated", len(rows), "paired cells for", arms, seeds)
