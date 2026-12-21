import sys
import csv
import ctypes as c
import time
import concurrent.futures as cf
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
folder = root / ("spatial" + sys.argv[1])
lib = c.CDLL(str(root / "spatial.so"))
call = lib.audit
call.argtypes = [c.c_int] * 3 + [c.c_void_p] * 6 + [c.c_int]
call.restype = None
key = ["km", "ms", "trips", "hub"]
geo = ["inner_cross", "depot_cross", "knn5"]
fields = (
    key
    + geo
    + ["util", "spare", "nearest", "regret", "free_regret", "fallback"]
    + [f"{stage}_{k}" for stage in ["order", "swap", "same", "fleet"] for k in key]
    + ["fleet_" + k for k in geo]
)
data = {}
for n in [60, 500, 1000]:
    with np.load(folder / f"data_{n}.npz") as file:
        data[n] = [
            np.ascontiguousarray(file[k], dtype="d") for k in ["xy", "speed", "cap", "demand"]
        ]


def evaluate(path):
    _, ns, seed, mode, weight = path.stem.split("_")
    n = int(ns)
    full = int(weight == "0")
    with np.load(path) as f:
        actions = np.concatenate(
            [
                np.pad(
                    f[f"a{i}"],
                    ((0, 0), (0, int(f["lengths"].max()) - f[f"a{i}"].shape[1]), (0, 0)),
                )
                for i in range(10)
            ]
        )
        actions = np.ascontiguousarray(actions, dtype=np.int16)
        m = actions.shape[-1]
        out = np.full((100, len(fields)), np.nan)
        lengths = f["lengths"]
        t = time.perf_counter()
        for j in range(100):
            call(
                n,
                m,
                int(lengths[j]),
                *[x[j].ctypes.data for x in data[n]],
                actions[j].ctypes.data,
                out[j].ctypes.data,
                full,
            )
        dt = time.perf_counter() - t
        for i, k in enumerate(["dist", "ms", "trips", "hub"]):
            np.testing.assert_allclose(out[:, i], f[k], rtol=2e-6, atol=2e-5)
        if full:
            assert np.isfinite(out).all()
            for k in ["order", "same", "swap", "fleet"]:
                assert (out[:, fields.index(k + "_km")] <= out[:, 0] + 1e-6).all()
                assert (out[:, fields.index(k + "_ms")] <= out[:, 1] + 1e-6).all()
        rows = [
            dict(
                n=n,
                seed=seed,
                mode=mode,
                weight=weight,
                instance=j,
                steps=lengths[j],
                **dict(zip(fields, line)),
            )
            for j, line in enumerate(out)
        ]
        print(
            path.name,
            round(dt, 3),
            out.mean(0)[[0, 1, 4, 5, 6, 13, 17, 21, 25]].round(3),
            flush=True,
        )
        return rows


paths = sorted(folder.glob("trace_*.npz"))
with cf.ThreadPoolExecutor(max_workers=8) as pool, (folder / "audit.csv").open("x") as f:
    writer = csv.DictWriter(
        f, fieldnames=["n", "seed", "mode", "weight", "instance", "steps"] + fields
    )
    writer.writeheader()
    for rows in pool.map(evaluate, paths):
        writer.writerows(rows)
print("validated", len(paths) * 100)
