"""Frozen 60/10 early-checkpoint diagnostics. No training or GPU.

Run with python -I uav_early.py decode PARCO_SRC OUT, then replace decode by summarize.
GF, GP, SF, SP = greedy/sample × fixed/permuted aircraft order. The common probe
scores the baseline GF states *and its proposal prefixes*, not new trajectories.
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import uav_breakdown as bd
from uav_curve import ARMS, BASE, SEEDS, checkpoints
from uav_pilot import READY, UAVEDCSEnv, assign, build, digest, generate, metrics

from uavedcs.policy import HOME, WAIT, neural_scores

MODES = ("GF", "GP", "SF", "SP")
DRAWS = (7101, 7102, 7103, 7104)
REFERENCE = ROOT / "run_curve_01" / "curve"


def grid():
    return {
        label: path
        for label, path, _ in checkpoints()
        if label == BASE or label.endswith(("_100", "_500"))
    }


def jobs():
    for mode in MODES:
        for draw in DRAWS if mode != "GF" else (0,):
            for label in grid():
                yield label, mode, draw


def load_model(label):
    model = build().eval().requires_grad_(False)
    model.load_state_dict(
        torch.load(grid()[label], weights_only=True, map_location="cpu"), strict=True
    )
    return model


def proposal_stats(td, raw, record, action, picked, t):
    """Log only genuine choices (>=2 legal proposals), before joint projection.

    `allowed` is in physical UAV order including earlier agents' exclusions,
    candidate restrictions and the gate. Do not use the environment mask here.
    """
    allowed = record["allowed"]
    count = allowed.sum(-1)
    case, agent = ((td["state"] == READY) & ~td["done"] & (count > 1)).nonzero(
        as_tuple=True
    )
    idx = (case, agent)
    first = 1 + td["plugs"].shape[1]
    logits = neural_scores(td, raw)[idx].masked_fill(~allowed[idx], -torch.inf)
    logp = logits.log_softmax(-1)
    p = logp.exp()
    best = logits.argmax(1)
    top = p.topk(2).values
    return {
        "case": case.short(),
        "uav": agent.byte(),
        "event": torch.full_like(case, t).short(),
        "node": td["current_node"][idx].short(),
        "picked": picked[idx].short(),
        "n_legal": count[idx].short(),
        "n_task": allowed[idx][:, first:].sum(1).short(),
        "home_legal": allowed[idx][:, HOME],
        "entropy": -(p * logp.nan_to_num()).sum(1),
        "p_top": top[:, 0],
        "p_gap": top[:, 0] - top[:, 1],
        "p_home": p[:, HOME],
        "p_wait": p[:, WAIT],
        "p_task": p[:, first:].sum(1),
        "p_public": p[:, 2:first].sum(1),
        "p_best_task": p[:, first:].amax(1),
        "argmax": best.short(),
        "proposed": record["proposed"][idx].short(),
        "action": action[idx].short(),
    }


def save_choices(path, records):
    columns = {k: torch.cat([r[k] for r in records]).numpy() for k in records[0]}
    bd.check(
        sum(columns["p_" + k] for k in ("home", "wait", "task", "public")), 1, 1e-6
    )
    np.savez_compressed(path, **columns)


def compare_actions(actions, original):
    """Ignore extra all-WAIT batch padding, but count every shifted dispatch."""
    width = max(actions.shape[1], original.shape[1])

    def pad(x):
        return np.pad(x, ((0, 0), (0, width - x.shape[1]), (0, 0)))

    changed = pad(actions) != pad(original)
    return {
        "action_diffs": int(changed.sum()),
        "cases_changed": int(changed.any((1, 2)).sum()),
        "first_diff_event": int(np.nonzero(changed)[1].min())
        if changed.any()
        else None,
    }


def setup(model, env, td):
    hidden, _ = model.encoder(td)
    return model.decoder.pre_decoder_hook(td, env, hidden)[2]


def update_picked(picked, a, first):
    return (picked + (a >= first)).masked_fill(a == HOME, 0)


@torch.inference_mode()
def rollout(data, model, mode, draw):
    env = UAVEDCSEnv()
    td = env.reset(data)
    first = td["plugs"].size(1) + 1
    cache = setup(model, env, td)
    # Independent streams: sample has identical Gumbel draws by (event, rank,
    # case, node) across checkpoints and orders. Order is shared across cases
    # at a given event, as during fine-tuning. No permutation RNG in assign().
    order_rng = torch.Generator().manual_seed(draw + 10000)
    torch.manual_seed(draw)
    identity = torch.arange(td["state"].size(1))
    picked = torch.zeros_like(td["state"])
    actions, orders, choices = [], [], []
    forced = torch.zeros(len(td), dtype=torch.long)
    rounds = torch.zeros_like(forced)
    while not td["done"].all():
        rounds += ((td["state"] == READY) & ~td["done"]).any(1)
        raw = model.decoder(td, cache)[0]
        order = (
            torch.randperm(len(identity), generator=order_rng)
            if mode[1] == "P"
            else identity
        )
        rec = {}
        a, _, fix = assign(td, raw, "U4", mode[0] == "S", permutation=order, record=rec)
        choices.append(proposal_stats(td, raw, rec, a, picked, len(actions)))
        actions.append(a)
        orders.append(order)
        forced += fix
        picked = update_picked(picked, a, first)
        td = env.step(td.set("action", a))["next"]
    if not td["success"].all() or not td["completed"].all():
        raise ValueError(f"incomplete rollout: {td['failure'].flatten()}")
    td["forced"], td["rounds"] = forced, rounds
    rows = {k: v.numpy() for k, v in metrics(td).items()}
    return (
        torch.stack(actions, 1).short().numpy(),
        torch.stack(orders).byte().numpy(),
        rows,
        choices,
    )


# TT means are undefined when all 60 tasks are singletons. Keep all cases in
# outcome and additive effect estimates; do not average undefined leg lengths.
FIELDS = (
    "tasks",
    "sorties",
    "tasks_per_sortie",
    "singletons",
    "singleton_fraction",
    "public_charges",
    "km",
    "km_per_sortie",
    "flight_wh",
    "service_wh",
    "wh",
    "flight_wh_per_km",
    "public_detour_km",
    "public_legs_km",
    "makespan_s",
    "objective",
    "mean_finish_s",
    "imbalance_s",
    "terminal_extension_s",
    *(prefix + k for k in bd.TIME for prefix in ("mean_", "critical_")),
    *(leg + suffix for leg in bd.CORE for suffix in ("_count", "_km", "_mean_km")),
    *("direct_" + leg + "_mean_km" for leg in bd.CORE),
)


def singleton_ledger(data, actions, rows):
    """Specialize breakdown to verified H-T-H only (no public, no TT)."""
    td, u = bd.replay(data, actions, rows)
    n = data["demand"].size(1)
    first = 1 + data["plugs"].size(1)
    for route in actions.transpose(0, 2, 1).reshape(-1, actions.shape[1]):
        legs = route[route != WAIT]
        if len(legs) % 2 or (legs[::2] < first).any() or (legs[1::2] != HOME).any():
            raise ValueError("not a pure singleton route")
    xy = data["locs"].double().numpy()
    radial = (
        np.linalg.norm(xy[:, first:] - xy[:, HOME : HOME + 1], axis=2).sum(1) / 1000
    )
    km = radial * 2
    bd.check(km * 1000, rows["metres"], 1e-5, 2e-6)
    finish = u["finish_s"]
    seconds, mean = finish.max(1), finish.mean(1)
    bd.check(seconds, rows["seconds"], 0.002)
    for key in ("flight_wh", "service_wh"):
        bd.check(td[key].sum(1).numpy(), rows[key], 1e-5, 2e-6)
    flight = td["flight_wh"].double().sum(1).numpy()
    service = td["service_wh"].double().sum(1).numpy()
    wh = flight + service
    ones = np.ones_like(km)
    r = {
        "tasks": n * ones,
        "sorties": n * ones,
        "tasks_per_sortie": ones,
        "singletons": n * ones,
        "singleton_fraction": ones,
        "public_charges": 0 * ones,
        "km": km,
        "km_per_sortie": km / n,
        "flight_wh": flight,
        "service_wh": service,
        "wh": wh,
        "flight_wh_per_km": flight / km,
        "public_detour_km": 0 * ones,
        "public_legs_km": 0 * ones,
        "makespan_s": seconds,
        "objective": 0.5 * (seconds / 1200 + wh / 650),
        "mean_finish_s": mean,
        "imbalance_s": seconds - mean,
        "terminal_extension_s": seconds - u["last_unload_s"].max(1),
    }
    for k in bd.TIME:
        r["mean_" + k] = u[k].mean(1)
        r["critical_" + k] = u[k][np.arange(len(km)), finish.argmax(1)]
    for leg in bd.CORE:
        r[leg + "_count"] = 0 * ones if leg == "TT" else n * ones
        r[leg + "_km"] = 0 * ones if leg == "TT" else radial
        r[leg + "_mean_km"] = r["direct_" + leg + "_mean_km"] = (
            np.nan * ones if leg == "TT" else radial / n
        )
    return r


def account(data, actions, rows):
    special = (actions == HOME).sum((1, 2)) == data["demand"].size(1)
    result = {k: np.empty(len(data)) for k in FIELDS}
    for take, singleton in ((~special, False), (special, True)):
        if not take.any():
            continue
        subset = {k: v[take] for k, v in rows.items() if v.ndim > 0}
        args = data[torch.from_numpy(take)], actions[take], subset
        r = singleton_ledger(*args) if singleton else bd.account(*args)[0]
        for k, dest in result.items():
            dest[take] = r[k]
    return result


def run_one(job):
    out, label, mode, draw = job
    start = time.monotonic()
    data = generate(100, 60, 10, seed=2026)
    model = load_model(label)
    name = f"{label}_{mode}_{draw}"
    a, orders, rows, choices = rollout(data, model, mode, draw)
    decoded = time.monotonic()
    ledger = account(data, a, rows)
    audit = {
        "label": label,
        "mode": mode,
        "draw": draw,
        "events": a.shape[1],
        "successes": int(rows["success"].sum()),
        "forced": int(rows["forced"].sum()),
    }
    if mode == "GF":
        with np.load(REFERENCE / f"{label}.npz") as ref:
            if ref["sha"] != digest(data):
                raise ValueError("wrong reference cases")
            audit.update(compare_actions(a, ref["actions"]))
            audit["max_seconds_diff"] = float(
                np.abs(rows["seconds"] - ref["seconds"]).max()
            )
    np.savez_compressed(out / "actions" / name, actions=a, orders=orders, **rows)
    np.savez_compressed(out / "cases" / name, **ledger)
    save_choices(out / "choices" / name, choices)
    audit.update(decode_s=decoded - start, replay_save_s=time.monotonic() - decoded)
    print(
        name,
        *(round(ledger[k].mean(), 3) for k in ("makespan_s", "wh", "sorties")),
        "changed",
        audit.get("cases_changed", "-"),
        "s",
        round(time.monotonic() - start, 2),
        flush=True,
    )
    return audit


@torch.inference_mode()
def common(out, data):
    """Teacher-force original GF U4 prefixes for every checkpoint, even at t=0."""
    env = UAVEDCSEnv()
    td = env.reset(data)
    first = td["plugs"].size(1) + 1
    models = {k: load_model(k) for k in grid()}
    caches = {k: setup(v, env, td) for k, v in models.items()}
    history = {k: [] for k in models}
    picked = torch.zeros_like(td["state"])
    with np.load(REFERENCE / f"{BASE}.npz") as ref:
        original = torch.from_numpy(ref["actions"]).long()
    for t, a in enumerate(original.unbind(1)):
        rec = {}
        for label, model in models.items():
            raw = model.decoder(td, caches[label])[0]
            if label == BASE:
                cpu, _, _ = assign(td, raw, "U4", record=rec)
                torch.testing.assert_close(cpu, a)
            history[label].append(proposal_stats(td, raw, rec, a, picked, t))
        picked = update_picked(picked, a, first)
        td = env.step(td.set("action", a))["next"]
    if not td["success"].all():
        raise ValueError("baseline replay failed")
    for label in models:
        save_choices(out / "common" / label, history[label])
    with (
        np.load(out / "common" / f"{BASE}.npz") as ref,
        np.load(out / "choices" / f"{BASE}_GF_0.npz") as got,
    ):
        for k in ref.files:
            np.testing.assert_array_equal(ref[k], got[k])


def decode(args):
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=False)
    for folder in ("actions", "cases", "choices", "common"):
        (args.out / folder).mkdir()
    data = generate(100, 60, 10, seed=2026)
    audit = {
        "data_sha256": digest(data),
        "test_seed": 2026,
        "cases": len(data),
        "device": "cpu",
        "parco_src": str(args.src.resolve()),
        "torch": torch.__version__,
        "workers": args.workers,
        "threads_per_worker": 1,
        "model_seeds": SEEDS,
        "sample_seeds": DRAWS,
        "permutation_seeds": [s + 10000 for s in DRAWS],
        "weights_sha256": {
            k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in grid().items()
        },
    }
    print("CPU", audit, flush=True)
    # Import PARCO once before forking; each worker decodes one 100-instance batch at a time.
    load_model(BASE)
    with mp.get_context("fork").Pool(args.workers) as pool:
        audit["runs"] = pool.map(run_one, [(args.out, *j) for j in jobs()], chunksize=1)
    audit["rollouts_wall_s"] = time.monotonic() - start
    common(args.out, data)
    audit["total_wall_s"] = time.monotonic() - start
    (args.out / "audit.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False) + "\n"
    )
    print("DECODE_COMPLETE", audit["total_wall_s"], flush=True)


def decision_means(z, b, common_state=False):
    """One mean per case and stratum, never weighted by rollout length."""
    has_task = z["n_task"] > 0
    at_task = (z["node"] >= 4) & z["home_legal"] & has_task
    groups = {
        "choice": np.ones_like(at_task),
        "launch": (z["node"] == HOME) & has_task,
        "returnable": at_task,
        "after_one": at_task & (z["picked"] == 1),
    }
    if common_state:
        # Some own trajectories have no second pickup at all.
        groups["after_more"] = at_task & (z["picked"] > 1)
    values = {
        k: z[k]
        for k in (
            "n_task",
            "entropy",
            "p_top",
            "p_gap",
            "p_task",
            "p_home",
            "p_wait",
            "p_public",
            "p_best_task",
        )
    }
    values["argmax_home"] = z["argmax"] == HOME
    values["home_minus_best_task"] = z["p_home"] - z["p_best_task"]
    if not common_state:
        values["proposed_home"] = z["proposed"] == HOME
        values["actual_home"] = z["action"] == HOME
    else:
        # proposed and action belong to the reference trajectory, NOT this model.
        values["agree_reference"] = z["argmax"] == z["proposed"]
    result = {}
    for scope, take in groups.items():
        ids = z["case"][take]
        count = np.bincount(ids, minlength=b)
        if not count.all():
            raise ValueError(f"empty case in {scope}; do not impute zero propensity")
        result[scope + "_n"] = count
        for key, x in values.items():
            result[scope + "_" + key] = (
                np.bincount(ids, weights=x[take], minlength=b) / count
            )
    return result


def read_cases(out, data):
    rows = {}
    orders = {}
    for label, mode, draw in jobs():
        name = f"{label}_{mode}_{draw}.npz"
        with np.load(out / "cases" / name) as f:
            row = dict(f)
        with np.load(out / "choices" / name) as f:
            choices = dict(f)
        with np.load(out / "actions" / name) as f:
            if mode[0] == "G":
                np.testing.assert_array_equal(choices["argmax"], choices["proposed"])
            cur = f["orders"]
            key = (mode[1], draw)
            prev = orders.setdefault(key, cur)
            n = min(len(prev), len(cur))
            np.testing.assert_array_equal(prev[:n], cur[:n])
            if len(cur) > len(prev):
                orders[key] = cur
        row.update(decision_means(choices, len(data)))
        rows.setdefault((label, mode), []).append(row)
    for label in grid():
        with np.load(out / "common" / f"{label}.npz") as f:
            choices = dict(f)
        if label == BASE:
            anchor = choices
        for key in (
            "case",
            "uav",
            "event",
            "node",
            "picked",
            "n_legal",
            "n_task",
            "home_legal",
            "action",
            "proposed",
        ):
            np.testing.assert_array_equal(choices[key], anchor[key])
        rows[label, "common"] = [decision_means(choices, len(data), True)]
        # Preserve canonical greedy effects independently of any CPU action drift.
        with np.load(REFERENCE / f"{label}.npz") as f:
            saved = dict(f)
        rows[label, "reference"] = [account(data, saved.pop("actions"), saved)]
    for (_, mode), runs in rows.items():
        if mode != "common":
            for row in runs:
                row["all_singleton"] = (row["sorties"] == row["tasks"]).astype(float)
    return rows


def groups():
    yield "U4", [BASE]
    for step in (100, 500):
        for arm in ARMS:
            yield f"{arm}{step}", [f"{arm}_{seed}_{step}" for seed in SEEDS]


def contrasts():
    """Left minus right, preserving both model-seed and rollout-draw pairing."""
    names = list(dict(groups()))
    for mode in (*MODES, "reference", "common"):
        for name in names[1:]:
            yield (name, mode), ("U4", mode)
        for arm in ARMS:
            yield (arm + "500", mode), (arm + "100", mode)
        for step in ("100", "500"):
            yield ("ME" + step, mode), ("M" + step, mode)
    for name in names:
        for left, right in (
            ("GP", "GF"),
            ("SF", "GF"),
            ("SP", "GP"),
            ("SP", "SF"),
            ("SP", "GF"),
        ):
            yield (name, left), (name, right)


TT_RATES = ("TT_mean_km", "direct_TT_mean_km")


def tt_rates(a, b):
    """When TT disappears, assign its full change to count, not length."""
    if not np.array_equal(np.isnan(a["TT_mean_km"]), a["TT_count"] == 0):
        raise ValueError("inconsistent TT length")
    return {
        **a,
        **{k: np.where(np.isnan(a[k]), np.nan_to_num(b[k]), a[k]) for k in TT_RATES},
    }


def deltas(x, y):
    if "tasks" in x:
        effects = bd.difference(tt_rates(x, y), tt_rates(y, x))
        return {k: v for k, v in effects.items() if k not in TT_RATES}
    return {k: x[k] - y[k] for k in x}


def matched(left, right):
    """Difference before averaging, repeating only a deterministic singleton."""
    if len(left) != len(right) and min(len(left), len(right)) != 1:
        raise ValueError("inconsistent replicate counts")
    for i in range(max(len(left), len(right))):
        yield left[i % len(left)], right[i % len(right)]


def pairs(rows, left, right):
    names = dict(groups())
    for x, y in matched(names[left[0]], names[right[0]]):
        yield bd.average(
            [deltas(a, b) for a, b in matched(rows[x, left[1]], rows[y, right[1]])]
        )


def report(rows, out, n):
    draws = np.random.default_rng(42).integers(0, n, (10000, n))
    weights = np.array([np.bincount(r, minlength=n) for r in draws]) / n
    for mode_set, target in (
        (MODES, "trajectory"),
        (("common",), "common"),
        (("reference",), "reference"),
    ):
        results = []
        for mode in mode_set:
            for name, labels in groups():
                members = {label: bd.average(rows[label, mode]) for label in labels}
                members["mean"] = bd.average(list(members.values()))
                for label, row in members.items():
                    if label == BASE:
                        continue  # one baseline, already represented by mean
                    stats = {k: v.mean() for k, v in row.items() if k not in TT_RATES}
                    if "TT_count" in row:
                        count = stats["TT_count"]
                        stats["TT_pooled_mean_km"] = (
                            stats["TT_km"] / count if count else None
                        )
                    results.append(dict(group=name, label=label, mode=mode, **stats))
        bd.write_rows(out / f"{target}.csv", results)
    paired = []
    for left, right in contrasts():
        for stat in bd.paired(list(pairs(rows, left, right)), weights):
            paired.append(
                dict(
                    left=left[0],
                    left_mode=left[1],
                    right=right[0],
                    right_mode=right[1],
                    **stat,
                )
            )
    # 2x2 interaction: how much does permuting change the sampling penalty?
    for name, _ in groups():
        a = pairs(rows, (name, "SP"), (name, "GP"))
        b = pairs(rows, (name, "SF"), (name, "GF"))
        xy = [{k: x[k] - y[k] for k in x} for x, y in zip(a, b, strict=True)]
        for stat in bd.paired(xy, weights):
            paired.append(
                dict(
                    left=name, left_mode="SP-GP", right=name, right_mode="SF-GF", **stat
                )
            )
    bd.write_rows(out / "paired.csv", paired)


def summarize(out):
    start = time.monotonic()
    data = generate(100, 60, 10, seed=2026)
    audit = json.loads((out / "audit.json").read_text())
    if audit["data_sha256"] != digest(data) or len(audit["runs"]) != len(list(jobs())):
        raise ValueError("incompatible experiment")
    rows = read_cases(out, data)
    report(rows, out, len(data))
    info = {
        "summary_wall_s": time.monotonic() - start,
        "modes": "GF/GP/SF/SP: greedy/sample, fixed/permuted",
        "common": "U4 greedy fixed states and proposal prefixes. Proposed/action are U4, not the scored model.",
        "reference": "Replayed original saved greedy routes. trajectory.csv uses CPU reruns instead.",
        "choices": "READY with >=2 conditional proposals; entropy nats, gap top minus second probability",
        "returnable": "At task with HOME and at least one task in conditional mask; split by # picked since HOME.",
        "estimator": "Mean within case, then all draws, then seeds. No selection. _n is mean count per case.",
        "pairing": "Left-right per case/draw/seed, deterministic GF/U4 reused. 95% percentile bootstrap, "
        "10000 case resamples RNG 42 conditional on fixed model and rollout seeds.",
        "breakdown": "uav_breakdown.account and difference; H home, T task, P station. critical_=last finisher.",
        "all_singleton": "Pure H-T-H: breakdown.replay plus radial geometry. Pool TT_km/TT_count for means. "
        "When TT disappears, hold its paired leg length fixed (all effect in count, none in length).",
        "seeds": "Action Gumbels by event/rank/case/node; separate permutation generator, shared order per event.",
    }
    (out / "definitions.json").write_text(json.dumps(info, indent=2) + "\n")
    print("SUMMARY_COMPLETE", info["summary_wall_s"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("decode", "summarize"))
    p.add_argument("src", type=Path, help="PARCO src directory")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 6))
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(args.src.resolve()))
    if args.stage == "decode":
        decode(args)
    else:
        summarize(args.out)


if __name__ == "__main__":
    main()
