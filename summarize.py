"""Audit paired inputs and aggregate repeated order trials before comparing instances."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("folder", type=Path)
parser.add_argument("suffix", default="2026", nargs="?")
args = parser.parse_args()
seeds = [101, 202, 303]


def read(stem):
    return [
        json.loads(line) for line in (args.folder / (stem + ".jsonl")).read_text().splitlines()
    ]


for seed in seeds:
    a, b = [read(f"{arm}_{seed}") for arm in ["E1", "E3"]]
    assert len(a) == len(b) == 200
    assert all(
        x["data_sha256"] == y["data_sha256"] and x["step"] == y["step"] == i
        for i, (x, y) in enumerate(zip(a, b), 1)
    )


def load(stem):
    groups = {}
    for r in read(f"{stem}_eval{args.suffix}"):
        key = (r["n"], r["m"], r["mode"])
        groups.setdefault(key, []).append(r)
    out = {}
    for key, rows in groups.items():
        assert len(rows) == (3 if key[-1] == "A" else 1)
        out[key] = {
            k: np.mean([r[k] for r in rows], axis=0)
            for k in ["ms", "steps", "lengths", "seconds"]
        }
        for k in ["bad_visits", "bad_customer", "overload", "foreign_depot", "masked"]:
            out[key][k] = sum(sum(r[k]) for r in rows)
    return out


base = load("E0_0")
arms = [[load(f"{arm}_{s}") for s in seeds] for arm in ["E1", "E3"]]
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    "N M decoder orig E0 E1 E3 E3_sample_sd E3_win_seeds_vs_E1 paired_instances_won total_instances E3_batch_steps E3_mean_steps E3_vs_orig_pct bad_customer_or_capacity_or_visit foreign_depot C_masked".split()
)
for key in sorted(base):
    n, m, mode = key
    if mode == "orig":
        continue
    orig = base[n, m, "orig"]["ms"].mean()
    a, b = [np.stack([run[key]["ms"] for run in arm]) for arm in arms]
    models = [base] + arms[0] + arms[1]
    allrows = [run[key] for run in models]
    bad = sum(r[k] for r in allrows for k in ["bad_visits", "bad_customer", "overload"])
    row = [
        n,
        m,
        mode,
        orig,
        base[key]["ms"].mean(),
        a.mean(),
        b.mean(),
        b.mean(1).std(ddof=1),
        int((b.mean(1) < a.mean(1)).sum()),
        int((b.mean(0) < a.mean(0)).sum()),
        a.shape[1],
        np.mean([run[key]["steps"] for run in arms[1]]),
        np.mean([run[key]["lengths"] for run in arms[1]]),
        (b.mean() / orig - 1) * 100,
        bad,
        sum(r["foreign_depot"] for r in allrows),
        sum(r["masked"] for r in allrows) if mode == "C" else "",
    ]
    writer.writerow([round(x, 4) if isinstance(x, float) else x for x in row])
