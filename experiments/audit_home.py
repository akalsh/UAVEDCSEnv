"""Independent route-clock audit for immediate-dispatch, home-only U5 plans."""

from pathlib import Path
import json
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_pilot import generate, digest, routes


def audit(data, actions, rows):
    assert not ((actions == 2) | (actions == 3)).any()
    knn = routes(data, actions, rows)
    speed = data["speed"].numpy().astype(float)
    empty = data["empty"].numpy().astype(float)
    xy = data["locs"].numpy().astype(float)
    batch = np.arange(len(actions))[:, None]
    pos = np.ones_like(actions[:, 0])
    t, finish, load, wh, last_claim = (np.zeros_like(speed) for _ in range(5))
    counts = np.zeros_like(pos)
    for a in actions.transpose(1, 0, 2):
        dest = np.where(a == 0, pos, a)
        task = a >= 4
        last_claim[task] = t[task]
        flight = np.linalg.norm(xy[batch, dest] - xy[batch, pos], axis=2) / speed
        hover = 80 + 28 * (empty + load) ** 1.5
        service = data["service"].numpy()[batch, (dest - 4).clip(min=0)] * task
        wh += ((hover + 0.04 * speed**3) * flight + hover * service) / 3600
        load += data["demand"].numpy()[batch, (dest - 4).clip(min=0)] * task
        assert (wh <= data["battery_max"].numpy() - data["reserve"].numpy() + 1e-4).all()
        t += flight + service + 15 * (a == 1)
        finish = np.where(a == 1, t, finish)
        counts += a == 1
        t += (a == 1) * wh * 3600 / (0.9 * data["watts"].numpy()[:, :1])
        wh[a == 1] = 0
        load[a == 1] = 0
        pos = dest
    # An unload completed before or at the last dispatch still triggers charging.
    # The charge is non-preemptible, even if this UAV receives no further job.
    recharge = (finish <= last_claim.max(1, keepdims=True)) & (counts > 0)
    makespan = np.where(recharge, t, finish).max(1)
    np.testing.assert_array_equal(
        (counts - ((counts > 0) & ~recharge)).sum(1), rows["charge_count"]
    )
    np.testing.assert_allclose(makespan, rows["seconds"], atol=0.003, rtol=0)
    print(
        "knn5",
        knn.mean(),
        "max error (s)",
        np.abs(makespan - rows["seconds"]).max(),
        "terminal charge critical in",
        int((makespan > finish.max(1)).sum()),
        "instances",
    )


if __name__ == "__main__":
    data = generate(100, 60, 10, seed=2026)
    for name in ("U5", "U5_equal"):
        path = Path(sys.argv[1]) / f"{name}_0_p1"
        record = json.loads(path.with_suffix(".json").read_text())
        assert record["data_sha256"] == digest(data)
        actions = torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu")
        audit(data, actions.numpy(), record["instances"])
