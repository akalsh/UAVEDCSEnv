"""Check paired inputs, replay saved dispatches on CPU, and audit routes in NumPy."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uav_pilot import digest, generate, UAVEDCSEnv


def routes(data, actions, rows):
    # Reconstruct distance, load and Wh without using simulator transitions or power().
    xy = data["locs"].numpy().astype(float)
    weight = data["demand"].numpy()
    service = data["service"].numpy()
    empty = data["empty"].numpy().astype(float)
    speed = data["speed"].numpy().astype(float)
    first = data["plugs"].shape[1] + 1
    b, _, m = actions.shape
    batch = np.arange(b)[:, None]
    pos = np.ones((b, m), dtype=int)
    load, dist, flight, hover = [np.zeros((b, m)) for _ in range(4)]
    owner = np.full(weight.shape, -1, dtype=int)
    for a in actions.transpose(1, 0, 2):
        dest = np.where(a == 0, pos, a)
        d = np.linalg.norm(xy[batch, dest] - xy[batch, pos], axis=-1)
        dist += d
        watts = 80 + 28 * (empty + load) ** 1.5
        flight += (watts + 0.04 * speed**3) * d / (3600 * speed)
        i, j = np.where(a >= first)
        c = a[i, j] - first
        assert (owner[i, c] == -1).all()
        owner[i, c] = j
        hover[i, j] += watts[i, j] * service[i, c] / 3600
        load[i, j] += weight[i, c]
        load[a == 1] = 0
        assert (load <= data["payload_max"].numpy() + 1e-5).all()
        pos = dest
    assert (owner >= 0).all() and (pos == 1).all() and (load == 0).all()
    for key, x in [("metres", dist), ("flight_wh", flight), ("service_wh", hover)]:
        np.testing.assert_allclose(x.sum(1), rows[key], rtol=2e-6, atol=1e-5)
    customers = xy[:, first:]
    d = np.linalg.norm(customers[:, :, None] - customers[:, None, :], axis=-1)
    nn = d.argsort(-1)[:, :, 1:6]
    return (owner[np.arange(b)[:, None, None], nn] == owner[:, :, None]).mean((1, 2)) * 100


def audit(folder):
    cfg = json.loads((folder / "config.json").read_text())
    m, n, steps = cfg["m"], cfg["n"], cfg["steps"]
    env = UAVEDCSEnv()
    inputs = [
        digest(generate(cfg["batch"], n, m, cfg["seed"] * 10000 + i))
        for i in range(1, steps + 1)
    ]
    results = {}
    for arm in ("U0", "U1", "U2", "U3", "U4"):
        trained = arm not in ("U0", "U1")
        if trained:
            log = list(map(json.loads, (folder / f"{arm}.jsonl").read_text().splitlines()))
            assert [r["data_sha256"] for r in log] == inputs
            assert [r["step"] for r in log] == list(range(1, steps + 1))
            assert all(np.isfinite(r["grad_norm"]) and np.isfinite(r["loss"]) for r in log)
            print(
                arm,
                "train success",
                np.mean([r["success"] for r in log]),
                "time",
                log[-1]["elapsed"],
            )
        for p in (1, m):
            data = generate(cfg["test_size"], n, m, cfg["test_seed"], plugs=p)
            path = folder / f"{arm}_{steps if trained else 0}_p{p}"
            record = json.loads(path.with_suffix(".json").read_text())
            assert record["data_sha256"] == digest(data)
            rows = record["instances"]
            actions = torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu")
            td = env.reset(data)
            for a in actions.unbind(1):
                td = env.step(td.set("action", a))["next"]
            for key in (
                "clock",
                "failure",
                "events",
                "queue_s",
                "idle_s",
                "charge_s",
                "charges",
                "public_charges",
            ):
                x = td[key].sum(1).numpy()
                metric = {"clock": "seconds", "charges": "charge_count"}.get(key, key)
                np.testing.assert_allclose(x, rows[metric], rtol=2e-5, atol=0.002)
            assert td["success"].all(), (
                arm,
                p,
                "incomplete trajectories; inspect failures before comparing means",
            )
            rows["knn5"] = routes(data, actions.numpy(), rows)
            results[arm, p] = {k: np.asarray(v) for k, v in rows.items()}
            print(
                arm,
                p,
                " ".join(
                    f"{k}={np.mean(rows[k]):.3f}"
                    for k in (
                        "seconds",
                        "metres",
                        "flight_wh",
                        "charge_count",
                        "public_charges",
                        "queue_s",
                        "knn5",
                        "forced",
                    )
                ),
            )
    b = cfg["test_size"]
    draws = np.random.default_rng(42).integers(0, b, (10000, b))
    for arm in ("U0", "U1", "U2", "U3", "U4"):
        delta = results[arm, 1]["seconds"] - results[arm, m]["seconds"]
        print(
            arm,
            "single minus uncongested makespan (s), paired CI:",
            round(delta.mean(), 2),
            np.quantile(delta[draws].mean(1), [0.025, 0.975]).round(2),
        )
    for arm, baseline in (("U3", "U2"), ("U4", "U3"), ("U4", "U1")):
        for key in ("seconds", "flight_wh", "metres", "queue_s"):
            x, y = results[arm, 1][key], results[baseline, 1][key]
            # Most trajectories have no queue. A bootstrap sample may have
            # exactly zero baseline waiting, so use absolute seconds there.
            if key == "queue_s":
                delta = (x - y).mean()
                samples = (x - y)[draws].mean(1)
                unit = "s"
            else:
                delta = 100 * (x.mean() / y.mean() - 1)
                samples = 100 * (x[draws].mean(1) / y[draws].mean(1) - 1)
                unit = "%"
            print(
                arm,
                "vs",
                baseline,
                key,
                round(delta, 2),
                unit,
                np.quantile(samples, [0.025, 0.975]).round(2),
            )
    print("AUDIT_COMPLETE")


if __name__ == "__main__":
    torch.set_num_threads(1)
    audit(Path(sys.argv[1]))
