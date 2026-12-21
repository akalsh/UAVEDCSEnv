"""Rebuild frozen tables in a temporary directory. No PARCO, weights or GPU required."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_runs():
    for seed in (101, 202, 303):
        logs = []
        for arm in ("E1", "E3", "E5", "E6"):
            folder = "v100_01" if arm in ("E1", "E3") else "territory_v100_01"
            log = records(DATA / folder / f"{arm}_{seed}.jsonl")
            assert len(log) == 2000
            logs.append(log)
        for i, rows in enumerate(zip(*logs), 1):
            assert all(r["step"] == i for r in rows)
            assert len({(r["n"], r["m"], r["data_sha256"]) for r in rows}) == 1, (seed, i)

    for run in ["E0_0"] + [f"{a}_{s}" for a in ("E1", "E3") for s in (101, 202, 303)]:
        rows = records(DATA / "v100_01" / f"{run}_eval.jsonl")
        assert len(rows) == (21 if run == "E0_0" else 14)
        for row in rows:
            batches = row["batches"]
            assert len(batches) == 10 and all(len(b["ms"]) == 10 for b in batches)
            for b in batches:
                for key in ("bad_visits", "bad_customer", "overload", "foreign_depot"):
                    assert not any(b[key]), (run, key)
            np.testing.assert_allclose(np.mean([b["ms"] for b in batches]), row["ms"])
            np.testing.assert_allclose(np.mean([b["lengths"] for b in batches]), row["steps"])
    print("Verified training input hashes and V100 E0/E1/E3 evaluation records.", flush=True)


def rebuild(work, routes):
    def run(*args, stdout=None):
        subprocess.run([sys.executable, "-I", *args], cwd=work, stdout=stdout, check=True)

    def compare(path):
        pd.testing.assert_frame_equal(
            pd.read_csv(work / path), pd.read_csv(DATA / path), rtol=1e-8, atol=1e-9
        )
        print("Matched", path, flush=True)

    # Original scripts resolve inputs relative to their own location and create outputs exclusively.
    shutil.copytree(DATA, work, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.csv"))
    for script in ("territory_summary.py", "summarize.py"):
        shutil.copy(ROOT / script, work)
    for script in (ROOT / "diag_v100").glob("*.py"):
        shutil.copy(script, work / "diag_v100")
    for suffix, name in [("2026_before", "paired2026.csv"), ("2026", "paired_after.csv")]:
        with (work / name).open("x") as out:
            run("summarize.py", "run1", suffix, stdout=out)
        compare(name)
    run("territory_summary.py", "territory_v100_01")
    compare("territory_v100_01/paired.csv")
    run("diag_v100/summarize.py")
    run("diag_v100/gaps.py")
    for name in ("summary.csv", "gap_components.csv", "slopes.csv"):
        compare("diag_v100/" + name)
    if not routes:
        return

    diag = work / "diag_v100"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            ROOT / "diag_v100/spatial.cpp",
            "-o",
            diag / "spatial.so",
        ],
        check=True,
    )
    shutil.copy(diag / "spatial.so", diag / "repair.so")
    for year in ("2026", "2028"):
        run("diag_v100/spatial_eval.py", year)
        compare(f"diag_v100/spatial{year}/audit.csv")
    run("diag_v100/export_repair.py", "2026", "2028")
    run("diag_v100/spatial_stats.py")
    for year in ("2026", "2028"):
        compare(f"diag_v100/spatial{year}/summary.csv")
    compare("diag_v100/spatial_paired.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--routes", action="store_true", help="also compile and replay C++ route audits"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions must be enabled")
    check_runs()
    with TemporaryDirectory() as tmp:
        rebuild(Path(tmp), args.routes)
    print("All requested checks passed.")
