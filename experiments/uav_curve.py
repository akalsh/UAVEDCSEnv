"""Frozen 60/10 curves and home-only decoding. Run stages: curve, controls, audit."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from audit_pilot import routes
from audit_scale import check
from uav_pilot import metrics, simulate
from uav_scale import UAVEDCSEnv, build, digest, evaluate, generate

from uavedcs.envs.env import DEADLOCK, INVALID, TIMEOUT, UNSAFE
from uavedcs.envs.events import HOME, READY

SEEDS = (101, 202, 303)
ARMS = ("M", "ME")
STEPS = (100, 200, 300, 400, 500)
BASE = "U4_100"
TRAIN = ROOT / "run_objectives_01"
PILOT = ROOT / "run_uav_01"
SCALE = ROOT / "run_scale_01"


def checkpoints(final_only=False):
    yield BASE, PILOT / f"{BASE}.pt", SCALE / "U4_60_10_b1_p1.npz"
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}_{seed}"
            for step in STEPS[-1:] if final_only else STEPS:
                label = f"{name}_{step}"
                yield (
                    label,
                    TRAIN / f"{label}.pt",
                    TRAIN / f"{name}.npz" if step == 500 else None,
                )


def compare_trace(path, reference):
    with np.load(path) as got, np.load(reference) as old:
        assert set(got.files) == set(old.files)
        keys = sorted(set(old.files) - {"wall"})
        for key in keys:
            np.testing.assert_array_equal(
                got[key], old[key], err_msg=f"{path.stem}: {key}"
            )
        print("EXACT", path.stem, len(keys), "fields except wall", flush=True)


@torch.no_grad()
def run(args):
    sys.path.insert(0, str(args.root / "src"))
    controls = args.stage == "controls"
    folder = args.out / args.stage
    folder.mkdir(parents=True, exist_ok=False)
    data = generate(100, 60, 10, seed=2026)
    print(
        args.stage,
        torch.cuda.get_device_name(),
        torch.__version__,
        digest(data),
        flush=True,
    )
    model = build().cuda().eval().requires_grad_(False)
    with (folder / "weights.sha256").open("x") as manifest:
        for label, path, reference in checkpoints(controls):
            model.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True), strict=True
            )
            print(
                hashlib.sha256(path.read_bytes()).hexdigest(),
                path,
                file=manifest,
                flush=True,
            )
            if not controls:
                evaluate(folder, label, "U4", data, model)
                if reference:
                    compare_trace(folder / f"{label}.npz", reference)
            else:
                decode_controls(folder, label, data, model)
    print(args.stage.upper() + "_COMPLETE", flush=True)


class HomeOnly(UAVEDCSEnv):
    """Keep station tokens and encoder inputs; change masks before each decision."""

    def __init__(self, safe):
        super().__init__()
        self.safe = safe

    def get_action_mask(self, td):
        if self.safe:
            # energy.feasibility uses bottleneck for both station moves and
            # post-pickup escape. Only home (column 0, distance 0) remains viable.
            td["bottleneck"][:, 1:] = torch.inf
        mask = super().get_action_mask(td)
        mask[..., HOME + 1 : 1 + td["plugs"].size(1)] = False
        return mask


def stranded(td):
    # At deadlock no flight or service is pending. A loaded UAV which cannot
    # fly straight home cannot do better via further pickups without recharging.
    away = td["current_node"] != HOME
    return (away & (td["leg_wh"][..., HOME] > td["battery"] - td["reserve"])).sum(1)


def decode_controls(folder, label, data, model):
    for mode in ("ban", "safe"):
        trace = []
        env = HomeOnly(safe=mode == "safe")
        td, _, _ = simulate(env, data.cuda(), "U4", model=model, trace=trace)
        actions = torch.stack(trace, 1)
        first = 1 + td["plugs"].size(1)
        assert not ((actions > HOME) & (actions < first)).any()
        assert not td["public_charges"].any() and not td["queue_s"].any()
        assert not ((td["failure"] == INVALID) | (td["failure"] == UNSAFE)).any()
        ok = td["success"][:, 0]
        assert td["completed"][ok].all()
        torch.testing.assert_close(
            td["delivered"].sum(1)[ok], data["demand"].cuda().sum(1)[ok]
        )
        arrays = dict(actions=actions.short(), stranded=stranded(td), **metrics(td))
        rows = {k: v.cpu().numpy() for k, v in arrays.items()}
        name = f"{mode}_{label}"
        with (folder / f"{name}.npz").open("xb") as out:
            np.savez_compressed(out, **rows, sha=digest(data), first=first)
        print(
            name,
            "success",
            rows["success"].sum(),
            "deadlock",
            (rows["failure"] == DEADLOCK).sum(),
            "stranded",
            (rows["stranded"] > 0).sum(),
            "timeout",
            (rows["failure"] == TIMEOUT).sum(),
            flush=True,
        )


def check_control(path, data, safe):
    # Replay in the original, unmodified simulator, not the HomeOnly subclass.
    env = UAVEDCSEnv()
    td = env.reset(data)
    first = 1 + data["plugs"].size(1)
    bad_escape = torch.zeros_like(td["state"], dtype=torch.bool)
    rounds = torch.zeros(len(data), dtype=torch.long)
    with np.load(path) as record:
        actions = record["actions"].astype(np.int64)
        assert record["sha"] == digest(data) and int(record["first"]) == first
        assert not ((actions > HOME) & (actions < first)).any()
        for a in torch.from_numpy(actions).unbind(1):
            ready = (td["state"] == READY) & ~td["done"]
            rounds += ready.any(1)
            # Independent loaded-return energy for the actual pickup, not a
            # replay of the modified feasibility routine or its bottleneck.
            task = a >= first
            idx = (a - first).clamp_min(0)
            speed, mass = td["speed"].double(), (td["empty"] + td["load"]).double()
            loaded = mass + td["demand"].gather(1, idx)
            xy = td["locs"].double()
            dest = xy.gather(1, a[..., None].expand(-1, -1, 2))
            cur = xy.gather(1, td["current_node"][..., None].expand(-1, -1, 2))
            outbound = (dest - cur).norm(dim=-1) / speed
            inbound = (dest - xy[:, HOME : HOME + 1]).norm(dim=-1) / speed
            hover = 80 + 28 * mass**1.5
            wh = (
                (hover + 0.04 * speed**3) * outbound
                + hover * td["service"].gather(1, idx)
                + (80 + 28 * loaded**1.5 + 0.04 * speed**3) * inbound
            ) / 3600
            bad_escape |= task & (wh > td["battery"] - td["reserve"] + 1e-4)
            td = env.step(td.set("action", a))["next"]
        assert (
            td["done"].all()
            and not td["public_charges"].any()
            and not td["queue_s"].any()
        )
        np.testing.assert_array_equal(stranded(td), record["stranded"])
        np.testing.assert_array_equal(bad_escape.sum(1), record["stranded"])
        np.testing.assert_array_equal(
            record["failure"] == DEADLOCK, record["stranded"] > 0
        )
        if safe:
            assert not bad_escape.any()
        td["rounds"] = rounds
        td["forced"] = torch.zeros_like(
            rounds
        )  # projection cannot be inferred from actions
        for key, value in metrics(td).items():
            if key == "forced":
                continue
            if value.is_floating_point():
                np.testing.assert_allclose(value, record[key], atol=0.002, rtol=2e-5)
            else:
                np.testing.assert_array_equal(value, record[key])
        ok = record["success"]
        if ok.any():
            routes(
                data[torch.from_numpy(ok)],
                actions[ok],
                {k: record[k][ok] for k in ("metres", "flight_wh", "service_wh")},
            )
        print(
            "CONTROL_REPLAY",
            path.stem,
            "ok",
            ok.sum(),
            "unsafe returns avoided by deadlock",
            int(bad_escape.sum()),
            flush=True,
        )


def paired(deltas, valid):
    # Filter to paired successes in every supplied seed; resample only instances.
    assert deltas.ndim == 2 and deltas.shape == valid.shape
    delta = deltas[:, valid.all(0)].mean(0)
    n = len(delta)
    row = {
        "n": n,
        "positive": int((delta > 0).sum()),
        "negative": int((delta < 0).sum()),
        "mean": None,
        "lo": None,
        "hi": None,
    }
    if n:
        row["mean"] = delta.mean()
    if n > 1:
        draws = np.random.default_rng(42).integers(0, n, (10000, n))
        row["lo"], row["hi"] = np.percentile(delta[draws].mean(1), [2.5, 97.5])
    return row


def write_csv(path, rows):
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def objectives(seconds, energy):
    return {
        "seconds": seconds,
        "energy": energy,
        "mixed": 0.5 * (seconds / 1200 + energy / 650),
    }


def read_outcomes(path, sha):
    with np.load(path) as r:
        assert r["sha"] == sha and r["success"].shape == (100,)
        return dict(
            success=r["success"].astype(float),
            **objectives(r["seconds"], r["flight_wh"].astype(float) + r["service_wh"]),
            public=r["public_charges"],
            queue_s=r["queue_s"],
            stranded=r["stranded"] if "stranded" in r else np.zeros(100),
        )


def plot_curve(out):
    from matplotlib.figure import Figure

    with (out / "means.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "open"]
    base = next(r for r in rows if r["arm"] == "U4")
    fig = Figure(figsize=(13, 4.3), layout="constrained")
    fig.suptitle(
        "Frozen greedy, 60/10 • 100 matched instances (2026) • thin lines: individual seeds"
    )
    steps = (0, *STEPS)
    metrics = (
        ("seconds", "Makespan (s)"),
        ("energy", "Flight + service (Wh)"),
        ("mixed", "Mixed objective"),
    )
    for ax, (key, title) in zip(fig.subplots(1, 3), metrics):
        ax.axhline(float(base[key]), color="0.4", ls=":", label="U4 start")
        for arm, color in zip(ARMS, ("#13629b", "#c64c16")):
            values = np.array(
                [
                    [float(base[key])]
                    + [
                        float(r[key])
                        for r in rows
                        if r["arm"] == arm and r["seed"] == str(seed)
                    ]
                    for seed in SEEDS
                ]
            )
            ax.plot(steps, values.T, color=color, lw=1, alpha=0.33)
            ax.plot(
                steps,
                values.mean(0),
                "o-",
                lw=2.3,
                ms=4,
                color=color,
                label=arm + " mean",
            )
        ax.set(title=title, xlabel="Fine-tuning updates", xticks=steps)
        ax.grid(alpha=0.2)
    fig.axes[0].legend(frameon=False)
    with (out / "curve.png").open("xb") as file:
        fig.savefig(file, format="png", dpi=170)


def summarize(out):
    sha = digest(generate(100, 60, 10, seed=2026))
    means, comparisons, logs = [], [], []
    results = {}
    for label, _, _ in checkpoints():
        arm, seed, step = ("U4", "base", 0) if label == BASE else label.split("_")
        modes = ("open", "ban", "safe") if int(step) in (0, 500) else ("open",)
        for mode in modes:
            path = out / (
                f"curve/{label}.npz"
                if mode == "open"
                else f"controls/{mode}_{label}.npz"
            )
            row = read_outcomes(path, sha)
            results[arm, str(seed), int(step), mode] = row
            ok = row["success"].astype(bool)
            assert mode != "open" or ok.all()
            stats = {
                k: v[ok].mean() if ok.any() else None
                for k, v in row.items()
                if k not in ("success", "stranded")
            }
            means.append(
                dict(
                    arm=arm,
                    seed=seed,
                    step=step,
                    mode=mode,
                    successes=ok.sum(),
                    stranded_cases=(row["stranded"] > 0).sum(),
                    **stats,
                )
            )
    write_csv(out / "means.csv", means)

    def group(arm, step, mode="open"):
        if step == 0:
            base = results["U4", "base", 0, mode]
            rows = [base] * (1 if arm == "U4" else 3)
        else:
            rows = [results[arm, str(s), step, mode] for s in SEEDS]
        return {k: np.stack([row[k] for row in rows]) for k in rows[0]}

    def contrast(arm, name, x, y, fields):
        for key in fields:
            d = x[key] - y[key]
            valid = (x["success"] * y["success"]).astype(bool)
            if key == "success":
                valid[:] = True
            groups = (
                [("base", slice(None))]
                if arm == "U4"
                else [
                    *((seed, [i]) for i, seed in enumerate(SEEDS)),
                    ("fixed3", slice(None)),
                ]
            )
            for seed, idx in groups:
                comparisons.append(
                    dict(
                        arm=arm,
                        contrast=name,
                        metric=key,
                        seed=seed,
                        **paired(d[idx], valid[idx]),
                    )
                )

    fields = ("seconds", "energy", "mixed")
    for arm in ARMS:
        for start, end in [*zip((0, *STEPS), STEPS), (100, 500), (0, 500)]:
            contrast(
                arm,
                f"step{end}-step{start}",
                group(arm, end),
                group(arm, start),
                fields,
            )
        # Least-squares slope over the five fine-tuned checkpoints, per 100 updates.
        series = [group(arm, t) for t in STEPS]
        slope = {
            k: sum((i - 2) * r[k] for i, r in enumerate(series)) / 10 for k in fields
        }
        zero = {k: np.zeros_like(v) for k, v in slope.items()}
        slope["success"] = zero["success"] = series[0]["success"]
        contrast(arm, "slope100-500", slope, zero, fields)
    for step in STEPS:
        contrast("ME-M", f"step{step}", group("ME", step), group("M", step), fields)
    for arm in (*ARMS, "U4"):
        step = 0 if arm == "U4" else 500
        for mode in ("ban", "safe"):
            contrast(
                arm,
                mode + "-open",
                group(arm, step, mode),
                group(arm, step),
                ("success", *fields),
            )
    contrast(
        "ME-M", "safe500", group("ME", 500, "safe"), group("M", 500, "safe"), fields
    )
    write_csv(out / "paired.csv", comparisons)

    for seed in SEEDS:
        for arm in ARMS:
            data = [
                json.loads(s)
                for s in (TRAIN / f"{arm}_{seed}.jsonl").read_text().splitlines()
            ]
            assert [r["step"] for r in data] == list(range(1, 501))
            hashes = [r["data_sha256"] for r in data]
            if arm == "M":
                baseline = hashes
            else:
                assert hashes == baseline
            for width, ends in ((100, STEPS), (50, (450, 500))):
                for end in ends:
                    sample = data[end - width : end]
                    scores = objectives(
                        *(np.mean([r[k] for r in sample]) for k in fields[:2])
                    )
                    logs.append(
                        dict(
                            arm=arm, seed=seed, start=end - width + 1, end=end, **scores
                        )
                    )
    write_csv(out / "training.csv", logs)


def audit(out):
    data = generate(100, 60, 10, seed=2026)
    for label, _, reference in checkpoints():
        path = out / "curve" / f"{label}.npz"
        if reference:
            compare_trace(path, reference)
            for mode in ("ban", "safe"):
                check_control(
                    out / "controls" / f"{mode}_{label}.npz", data, mode == "safe"
                )
        check(path)
    summarize(out)
    plot_curve(out)
    print("CURVE_AUDIT_COMPLETE")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("curve", "controls", "audit"))
    p.add_argument("root", type=Path, help="PARCO checkout containing src/")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.stage == "audit":
        audit(args.out)
    else:
        run(args)


if __name__ == "__main__":
    main()
