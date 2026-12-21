from pathlib import Path
import numpy as np
import json
import csv

out = Path(__file__).resolve().parent
rng = np.random.default_rng(123)


def read(name):
    return list(map(json.loads, (out / name).read_text().splitlines()))


def corr(x, y):
    a = x - x.mean(1, keepdims=True)
    b = y - y.mean(1, keepdims=True)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide((a * b).sum(1), denom, out=np.full(len(a), np.nan), where=denom > 0)


def ci(diff):
    return np.quantile(rng.choice(diff, size=(10000, len(diff))).mean(1), [0.025, 0.975]).round(
        4
    )


def audit(rows):
    def mat(k):
        return np.vstack([r[k] for r in rows])

    v = mat("speed")
    c = mat("count")
    d = mat("dist")
    t = mat("times")
    order = v.argsort(1)
    rank = np.take_along_axis(t, order, 1).argmax(1)
    j = np.arange(len(v))
    s = order[:, 0]
    f = order[:, -1]
    return dict(
        ms=t.max(1).mean(),
        steps=mat("steps").mean(),
        corr_count=corr(v, c).mean(),
        corr_dist=corr(v, d).mean(),
        ratio=(t.min(1) / t.max(1)).mean(),
        slow1=(rank == 0).mean(),
        slow2=(rank < 2).mean(),
        count_min=c.min(1).mean(),
        count_max=c.max(1).mean(),
        count_slow=c[j, s].mean(),
        count_fast=c[j, f].mean(),
        dist_slow=d[j, s].mean(),
        dist_fast=d[j, f].mean(),
        time_slow=t[j, s].mean(),
        time_fast=t[j, f].mean(),
        sum_dist=d.sum(1).mean(),
    )


curves = read("curve.jsonl")
assert len(curves) == 72
for n in [60, 500, 1000]:
    for a in ["E3", "E1"]:
        y = np.array(
            [
                [r["mean"] for r in curves if r["arm"] == a and r["n"] == n and r["step"] == k]
                for k in [500, 1000, 1500, 2000]
            ]
        )
        print(n, a, y.mean(1).round(4), "last paired change", (y[-1] - y[-2]).round(4))
summary = []
for test in [2026, 2027]:
    data = read(f"probe_{test}.jsonl")
    assert len(data) == 54

    def group(mode, setting="real", delta=0):
        return [
            r for r in data if (r["mode"], r["setting"], r["delta"]) == (mode, setting, delta)
        ]

    def ms(rs):
        return np.mean([r["ms"] for r in rs], axis=0)

    for mode in ["orig", "hard"]:
        print(test, mode, {k: round(float(v), 4) for k, v in audit(group(mode)).items()})
        if mode == "hard":
            print("slow2 by seed", [audit([r])["slow2"] for r in group(mode)])
    for setting in ["real", "batch100", "equal"]:
        e0 = ms(group("orig", setting))
        e3 = ms(group("hard", setting))
        print(test, setting, e0.mean(), e3.mean(), e3.mean() / e0.mean() - 1)
    gap = lambda s: ms(group("hard", s)) - ms(group("orig", s))
    diff = gap("batch100") - gap("equal")
    print("speed interaction", diff.mean(), ci(diff))
    for mode, setting, delta in dict.fromkeys(
        (r["mode"], r["setting"], r["delta"]) for r in data
    ):
        rs = group(mode, setting, delta)
        metrics = audit(rs)
        summary.append(dict(test=test, mode=mode, setting=setting, delta=delta, **metrics))
        if mode in ["gate", "allow"]:
            diff = ms(rs) - ms(group("hard", "batch100"))
            print(
                mode,
                delta,
                *(
                    round(metrics[k], 4)
                    for k in ["ms", "steps", "slow2", "corr_count", "ratio"]
                ),
                "wins",
                sum(diff < 0),
                "delta",
                diff.mean().round(4),
                ci(diff),
            )
with (out / "summary.csv").open("x") as f:
    w = csv.DictWriter(f, fieldnames=summary[0])
    w.writeheader()
    w.writerows(summary)
