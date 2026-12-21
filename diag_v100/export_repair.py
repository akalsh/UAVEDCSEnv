"""Export and independently verify repaired schedules from saved, trusted evaluation traces.
Build: g++ -std=c++17 -O3 -fPIC -shared spatial.cpp -o repair.so
Run: python -I export_repair.py 2026 2028
"""

import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
repair = ct.CDLL(str(root / "repair.so")).repair
repair.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 6
repair.restype = None


def check(xy, speed, cap, demand, routes):
    # Customer i+1 has exactly one (vehicle, trip, position) triple.
    v, t, p = routes.T
    assert routes.min() >= 0 and v.max() < len(speed)
    idx = np.lexsort((p, t, v))
    v, t, p = routes[idx].T
    first = np.r_[True, (v[1:] != v[:-1]) | (t[1:] != t[:-1])]
    last = np.r_[first[1:], True]
    assert (p[first] == 0).all() and (np.diff(p)[~first[1:]] == 1).all()
    assert (np.add.reduceat(demand[idx + 1], np.flatnonzero(first)) <= cap[v[first]]).all()
    points = xy[idx + 1]
    prev = np.roll(points, 1, axis=0)
    prev[first] = xy[0]
    dist = np.linalg.norm(points - prev, axis=1)
    dist[last] += np.linalg.norm(points[last] - xy[0], axis=1)
    per_vehicle = np.bincount(v, weights=dist, minlength=len(speed))
    return dist.sum(), (per_vehicle / speed).max()


def run(test):
    folder = root / f"spatial{test}"
    audit = pd.read_csv(folder / "audit.csv")
    dst = folder / "repaired"
    dst.mkdir()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for n in [60, 500, 1000]:
            with np.load(folder / f"data_{n}.npz") as f:
                data = [
                    np.ascontiguousarray(f[k], dtype="d")
                    for k in ["xy", "speed", "cap", "demand"]
                ]
            for seed in [0, 101, 202, 303]:
                mode = "legal" if seed else "orig"
                ref = audit[
                    (audit.n == n)
                    & (audit.seed == seed)
                    & (audit["mode"] == mode)
                    & (audit.weight == 0)
                ].sort_values("instance")
                with np.load(folder / f"trace_{n}_{seed}_{mode}_0.npz") as f:
                    actions = [
                        np.ascontiguousarray(a, dtype="int16")
                        for j in range(10)
                        for a in f[f"a{j}"]
                    ]
                    lengths = f["lengths"]
                routes = np.full((100, n, 3), -1, dtype="int32")

                def one(i):
                    repair(
                        n,
                        len(data[1][i]),
                        int(lengths[i]),
                        *[x[i].ctypes.data for x in data],
                        actions[i].ctypes.data,
                        routes[i].ctypes.data,
                    )

                start = perf_counter()
                list(pool.map(one, range(100)))
                elapsed = perf_counter() - start
                observed = np.array(
                    [check(*[x[i] for x in data], routes[i]) for i in range(100)]
                )
                np.testing.assert_allclose(
                    observed, ref[["fleet_km", "fleet_ms"]].values, atol=1e-6
                )
                np.savez_compressed(
                    dst / f"{n}_{seed}.npz",
                    routes=routes,
                    dist=observed[:, 0],
                    ms=observed[:, 1],
                    seconds=elapsed,
                )
                print(
                    test,
                    n,
                    seed,
                    "100 verified, repair-only seconds:",
                    round(elapsed, 3),
                    flush=True,
                )


for test in sys.argv[1:]:
    run(test)
