"""Independent CPU replay of event traces and paired three-seed objective summaries."""

import json
from pathlib import Path
import re
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_pilot import routes, UAVEDCSEnv, generate, digest
from uavedcs.envs.events import READY


def check(path):
    name = path.stem
    match = re.fullmatch(r"U\d_(\d+)_(\d+)_b([.\d]+)_p(\d+)", name)
    n, m, battery, plugs = match.groups() if match else (60, 10, 1, 1)
    with np.load(path) as record:
        acts = record["actions"].astype(np.int64)
        data = generate(
            len(acts), int(n), int(m), seed=2026, plugs=int(plugs), battery_scale=float(battery)
        )
        assert digest(data) == record["sha"] and record["success"].all()
        knn5 = routes(data, acts, record)
        env = UAVEDCSEnv()
        td = env.reset(data)
        times, ready, eligible = [], [], []
        for a in torch.from_numpy(acts).unbind(1):
            times.append(td["clock"][:, 0])
            ready.append((td["state"] == READY) & ~td["done"])
            eligible.append(td["action_mask"][..., int(record["first"]) :].any(2))
            td = env.step(td.set("action", a))["next"]
        assert td["success"].all(), name
        np.testing.assert_allclose(
            torch.stack(times, 1), record["clock"], atol=0.002, rtol=2e-5
        )
        flags = torch.stack(ready, 1).numpy()
        fresh = flags.copy()
        fresh[:, 1:] &= ~flags[:, :-1]
        np.testing.assert_array_equal(flags, record["ready"])
        np.testing.assert_array_equal(fresh, record["fresh"])
        np.testing.assert_array_equal(torch.stack(eligible, 1), record["eligible"])
        for key, target in [
            ("clock", "seconds"),
            ("queue_s", "queue_s"),
            ("charges", "charge_count"),
            ("idle_s", "idle_s"),
        ]:
            np.testing.assert_allclose(td[key].sum(1), record[target], atol=0.002, rtol=2e-5)
        print("REPLAY", name, len(acts), "knn5", round(knn5.mean(), 3), flush=True)
        seconds = record["seconds"]
        energy = record["flight_wh"] + record["service_wh"]
        return dict(
            seconds=seconds,
            energy=energy,
            queue_s=record["queue_s"],
            metres=record["metres"],
            objective=0.5 * (seconds / 1200 + energy / 650),
            knn5=knn5,
        )


def compare(folder, rows):
    seeds = (101, 202, 303)
    for seed in seeds:
        a, b = [
            list(map(json.loads, (folder / f"{label}_{seed}.jsonl").read_text().splitlines()))
            for label in ("M", "ME")
        ]
        assert len(a) == len(b) == 500
        for i, (x, y) in enumerate(zip(a, b), 1):
            assert x["step"] == y["step"] == i and x["data_sha256"] == y["data_sha256"]
            for r in (x, y):
                assert r["replay_err"] < 1e-3 and np.isfinite([r["grad"], r["loss"]]).all()
        assert a[0]["seconds"] == b[0]["seconds"] and a[0]["energy"] == b[0]["energy"]
    draw = np.random.default_rng(42).integers(0, 100, (10000, 100))
    for key in rows["M_101"]:
        x, y = [np.stack([rows[f"{label}_{s}"][key] for s in seeds]) for label in ("ME", "M")]
        # Aggregate over model seeds per instance, not as 300 independent cases.
        delta = (x - y).mean(0)
        print(
            key,
            "M",
            round(y.mean(), 4),
            "ME",
            round(x.mean(), 4),
            "changes per seed",
            (x - y).mean(1).round(4),
            "paired absolute CI",
            np.percentile(delta[draw].mean(1), [2.5, 97.5]).round(4),
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name in sys.argv[1:]:
        folder = Path(name)
        rows = {f.stem: check(f) for f in sorted(folder.glob("*.npz"))}
        assert rows
        if "M_101" in rows:
            compare(folder, rows)
        print("AUDIT_COMPLETE", folder, len(rows))
