"""Zero-training paired diagnostic. python -I experiments/uav_fixed.py run_fixed_01

Use saved assignments, not model checkpoints. Minimize seconds/1200 + Wh/650
for both home-only, immediate-dispatch interventions. 'split' fixes pickup order;
'order' frees it. Inputs have at most 11 pickups per UAV. Fail closed on any
unroutable case, owner change, replay failure or audit discrepancy: no dropping.
"""

import argparse
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
import uav_search as u5
from audit_home import audit as home_audit

SEEDS = (101, 202, 303)
MODES = ('split', 'order')
CONTROL = 'U5_equal'
KEYS = ('seconds', 'wh', 'metres', 'objective')


def compile_solver(folder):
    exe = Path(folder).resolve() / 'fixed'
    source = Path(__file__).resolve().with_suffix('.cpp')
    subprocess.run(['g++', '-O3', '-std=c++17', '-fopenmp', source, '-o', exe], check=True)
    return exe


def extract(actions):
    out = []
    for i, row in enumerate(np.asarray(actions)):
        if row.shape[1] != 10 or sorted(row[row >= 4].tolist()) != list(range(4, 64)):
            raise ValueError(f'expected each of 60 pickups exactly once in row {i}')
        out.append([r[r >= 4].tolist() for r in row.T])
    return out


def verify(original, plans, ordered):
    if len(original) != len(plans):
        raise ValueError('batch size changed')
    for i, (before, after) in enumerate(zip(original, plans)):
        if len(before) != len(after):
            raise ValueError('fleet size changed')
        for j, (a, route) in enumerate(zip(before, after)):
            if any(x != 1 and not 4 <= x < 64 for x in route):
                raise ValueError('expected only home and pickup nodes')
            b = [x for x in route if x != 1]
            if sorted(a) != sorted(b) or (ordered and a != b):
                raise ValueError(f'pickup mismatch row={i} UAV={j}')


def solve(binary, data, owners, threads):
    if not 1 <= threads <= 8:
        raise ValueError('use 1-8 CPU threads')
    batch = len(data)
    if (data['demand'].shape != (batch, 60) or data['speed'].shape != (batch, 10)
            or not (data['plugs'][:, 0] == 10).all() or len(owners) != batch):
        raise ValueError('expected paired 60/10 with dedicated home plugs')
    arrays = [u5.UAVEDCSEnv().reset(data)['distances'],
              torch.stack([data['demand'], data['service']], -1),
              torch.stack([data[k] for k in ('speed', 'empty', 'payload_max', 'battery_max', 'reserve')], -1),
              data['watts'][:, :1]]
    buf = io.StringIO()
    print(batch, threads, file=buf)
    for row, routes in zip(torch.cat([x.flatten(1) for x in arrays], 1).numpy(), owners):
        if len(routes) != 10 or sorted(sum(routes, [])) != list(range(4, 64)):
            raise ValueError('invalid ownership')
        if max(map(len, routes)) > 11:
            raise ValueError('at most 11 pickups per UAV')
        np.savetxt(buf, row[None], fmt='%.12g')
        for r in routes:
            print(len(r), *r, file=buf)
    start = time.perf_counter()
    result = subprocess.run([binary], input=buf.getvalue(), text=True, stdout=subprocess.PIPE, check=True)
    wall = time.perf_counter() - start
    lines = iter(result.stdout.splitlines())
    plans = [[None] * batch for _ in MODES]
    pred = np.empty((2, batch, 5))
    failures = []
    for _ in range(2 * batch):
        i, k, ok = map(int, next(lines).split())
        if not ok:
            failures.append((i, MODES[k]))
            continue
        pred[k, i] = list(map(float, next(lines).split()))
        plans[k][i] = [list(map(int, next(lines).split())) for _ in range(10)]
    if failures:
        raise ValueError(f'no home-only plan: {failures}')
    for k, batch_plans in enumerate(plans):
        verify(owners, batch_plans, k == 0)
    return plans, pred, wall


def inputs(name, sha):
    if name == CONTROL:
        path = ROOT / 'run_uav_search_01/U5_equal_0_p1'
        meta = json.loads(path.with_suffix('.json').read_text())
        actions = torch.load(path.with_suffix('.pt'), weights_only=True, map_location='cpu')
        expected, checksum = meta['instances'], meta['data_sha256']
    else:
        path = (ROOT / 'run_scale_01/U4_60_10_b1_p1.npz' if name == 'U4' else
                ROOT / 'run_objectives_01' / f'{name}.npz')
        with np.load(path) as z:
            actions = torch.from_numpy(z['actions'].astype(np.int64))
            expected = {k: z[k] for k in ('seconds', 'flight_wh', 'service_wh', 'metres', 'charge_count')}
            checksum = str(z['sha'])
    if checksum != sha:
        raise ValueError(f'{path}: data digest mismatch')
    return actions, expected


def replay(data, actions):
    # U5 replay checks the real event dynamics, then independently reconstructs
    # ownership, distance, mass and both energy components in NumPy.
    rows = {k: np.asarray(v) for k, v in u5.replay(data, actions).items()}
    rows.pop('forced')  # not observable from a replay
    rows['objective'] = 0.5 * rows['equal_score']
    return rows


def validate(data, owners, plans, pred, ordered):
    actions = u5.dispatch(data, plans)
    verify(owners, extract(actions), ordered)
    rows = replay(data, actions)
    home_audit(data, actions.numpy(), rows)  # independent charge count, reserve and clock
    for i, key in enumerate(('seconds', 'wh')):
        np.testing.assert_allclose(rows[key], pred[:, i], rtol=0, atol=.002)
    rows['labels'], rows['nodes'], rows['terminal_extra_s'] = pred[:, 2:].T
    rows['terminal_critical'] = rows['terminal_extra_s'] > 0
    rows['terminal_charges'] = rows['charge_count'] - (actions.numpy() == 1).sum((1, 2)) + np.array(
        [sum(bool(r) for r in plan) for plan in plans])
    return actions, rows


def paired(x, y, draw):
    delta = x - y
    low, high = np.percentile(delta[draw].mean(1), [2.5, 97.5])
    win, loss = int((delta < -1e-6).sum()), int((delta > 1e-6).sum())
    return dict(delta=delta.mean(), ci_low=low, ci_high=high,
                pct=100 * (x.mean() / y.mean() - 1), win=win, tie=len(delta)-win-loss, loss=loss)


def report(folder, results, meta):
    # The same 100 instances recur for all seeds. Average seeds per instance
    # first, then paired bootstrap over instances, never over 300 independent rows.
    for arm in ('ME', 'M'):
        for mode in ('raw', *MODES):
            runs = [results[f'{arm}_{s}.{mode}'] for s in SEEDS]
            results[f'{arm}.{mode}'] = {k: np.mean([r[k] for r in runs], axis=0) for k in runs[0]}
    means = {name: {k: float(v.mean()) for k, v in rows.items()} for name, rows in results.items()}
    meta.update(means=means, objective='0.5*(seconds/1200 + wh/650)', bootstrap='10000 paired draws over 100 instances after averaging seeds, RNG 42; absolute 95% percentile CI')
    (folder / 'summary.json').write_text(json.dumps(meta, allow_nan=False, indent=2))
    draw = np.random.default_rng(42).integers(0, 100, (10000, 100))
    with (folder / 'pairs.csv').open('x') as out:
        writer = csv.writer(out)
        writer.writerow(['arm', 'ref', 'metric', 'delta', 'ci_low', 'ci_high', 'pct', 'win', 'tie', 'loss'])
        for label, rows in results.items():
            name, mode = label.split('.')
            refs = [f'{CONTROL}.raw', f'{CONTROL}.{mode}']
            if mode != 'raw':
                refs.append(f'{name}.raw')
            if mode == 'order':
                refs.append(f'{name}.split')
            if name == 'ME':
                refs.extend([f'M.{mode}', f'U4.{mode}'])
            for ref in dict.fromkeys(refs):
                if ref != label:
                    for key in KEYS:
                        stats = paired(rows[key], results[ref][key], draw)
                        writer.writerow([label, ref, key, *stats.values()])
            print(label, {k: round(means[label][k], 6) for k in KEYS})


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--threads', type=int, default=6, choices=range(1, 9))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.run.mkdir(exist_ok=False)
    start = time.perf_counter()
    data = u5.generate(**u5.DATA)
    sha = u5.digest(data)
    print('FIXED', u5.DATA, sha, args.threads, flush=True)
    meta = dict(data=u5.DATA, sha=sha, threads=args.threads, solver_s={}, checked_sets=0, failures={})
    results = {}
    names = [f'{a}_{s}' for a in ('ME', 'M') for s in SEEDS] + ['U4', CONTROL]
    with tempfile.TemporaryDirectory(dir=args.run.resolve()) as tmp:
        binary = compile_solver(tmp)
        for name in names:
            actions, expected = inputs(name, sha)
            owners = extract(actions)
            raw = replay(data, actions)
            for key in ('seconds', 'flight_wh', 'service_wh', 'metres', 'charge_count'):
                np.testing.assert_allclose(raw[key], expected[key], atol=.002, rtol=2e-6)
            if name == CONTROL:
                home_audit(data, actions.numpy(), raw)
            results[f'{name}.raw'] = raw
            plans, predictions, wall = solve(binary, data, owners, args.threads)
            meta['solver_s'][name] = wall
            for k, mode in enumerate(MODES):
                label = f'{name}.{mode}'
                acts, rows = validate(data, owners, plans[k], predictions[k], k == 0)
                meta['checked_sets'] += len(data) * 10
                if k == 1 and (rows['objective'] > results[f'{name}.split']['objective'] + 1e-6).any():
                    raise ValueError('free-order search lost to a fixed-order feasible plan')
                results[label] = rows
                np.savez_compressed(args.run / f'{label}.npz', sha=sha, actions=acts.short().numpy(), **rows)
                print('VALIDATED', label, 'seconds', rows['seconds'].mean(), 'Wh', rows['wh'].mean(), flush=True)
    meta['failures'] = {label: int((~r['success']).sum()) for label, r in results.items()}
    meta['wall_before_report_s'] = time.perf_counter() - start
    report(args.run, results, meta)
    print('FIXED_COMPLETE', time.perf_counter() - start, 'solver_s', sum(meta['solver_s'].values()))


if __name__ == '__main__':
    main()
