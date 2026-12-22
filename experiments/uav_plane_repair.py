"""Paired FIFO repairs of frozen planar Escape and U5-CS ME routes.

python -I experiments/uav_plane_repair.py run_plane_repair_01
Use --preflight for route, clock and capacity validation without C++ search.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uav_breakdown as ledger
from uav_planar import compile_planar, digest, generate_plane, search, validate_planar
from uav_budget_eval import SEEDS, TESTS

# F2 is the equal-effort alternative to X. X2 starts from F2, not from X.
# The C++ driver adds 10000 per restart and the row number (0..99).
STAGES = [('S', 'I', 1210), ('F', 'S', 2210), ('X', 'F', 3210),
          ('F2', 'F', 3210), ('X2', 'F2', 4210)]
METRICS = ('delivery_s', 'system_s', 'tail_s', 'queue_s', 'public_charges', 'wh', 'me', 'metres')


def source(year, seed):
    if seed == 0:
        path = Path('run_planar_01') / str(year)
        record = json.loads(path.with_suffix('.json').read_text())
        with np.load(path.with_suffix('.npz')) as z:
            return record['data_sha256'], z['ME_one_one'], record['results']['ME_one_one']
    path = Path('run_plane_escape_01') / f'{year}_{seed}_2000_escape_71.npz'
    with np.load(path) as z:
        return str(z['sha']), z['actions'], {k: z[k] for k in METRICS if k in z}


def tours(actions):
    return [[r[r != 0].tolist() for r in a.T] for a in actions]


def validate_changes(before, after, first, mode):
    for old, new in zip(before, after, strict=True):
        def tasks(r):
            return sorted(x for x in r if x >= first)
        if sorted(x for r in new for x in tasks(r)) != list(range(first, first + 60)):
            raise ValueError('incomplete or duplicate tasks')
        if len(new) != 10 or any(x < 1 or x >= first + 60 for r in new for x in r):
            raise ValueError('invalid stop or aircraft count')
        for a, b in zip(old, new, strict=True):
            if mode == 'S' and [x for x in a if x == 1 or x >= first] != [x for x in b if x == 1 or x >= first]:
                raise ValueError('station move changed pickup order or home boundaries')
            if mode in ('S', 'F') and tasks(a) != tasks(b):
                raise ValueError('changed task owner')


def critical(data, actions):
    td, u = ledger.replay(data, actions)
    at = np.arange(len(data)), u['last_unload_s'].argmax(1)
    delivery = td['delivery_s'][:, 0].numpy()
    ledger.check(u['last_unload_s'][at], delivery)
    parts = {k: u[k][at] for k in ledger.TIME}
    parts['home_charge_s'] -= u['terminal_charge_s'][at]
    ledger.check(sum(parts.values()), delivery)
    out = {'critical_' + k: x for k, x in parts.items()}
    # With private home plugs, no active wait and unchanged stops, each UAV's
    # last delivery advances by its own FIFO time. The fleet maximum may switch.
    without_fifo = u['last_unload_s'] - u['queue_s']
    out['switch'] = (without_fifo.max(1) - without_fifo[at] > .003).astype(float)
    out['free_pred_s'] = without_fifo.max(1)
    out['active_wait_s'] = u['active_wait_s'].sum(1)
    out['mean_unload_s'] = u['last_unload_s'].mean(1)
    out['imbalance_s'] = delivery - out['mean_unload_s']
    return out


def geometry(data, plans):
    first = data['plugs'].size(1) + 1
    xy = data['locs'].double().numpy()
    result = []
    for loc, plan in zip(xy, plans, strict=True):
        direct = count = single = 0
        owner = np.empty(60, dtype=int)
        for j, route in enumerate(plan):
            path = [1] + [x for x in route if x == 1 or x >= first]
            direct += np.linalg.norm(np.diff(loc[path], axis=0), axis=1).sum()
            lengths = np.diff(np.flatnonzero(np.array(path) == 1)) - 1
            if (lengths <= 0).any():
                raise ValueError('empty sortie')
            count += len(lengths)
            single += (lengths == 1).sum()
            for x in path:
                if x >= first:
                    owner[x - first] = j
        points = loc[first:]
        d = np.linalg.norm(points[:, None] - points[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        near = d.argsort(axis=1, kind='stable')[:, :5]
        result.append((direct, count, single, np.bincount(owner).max(), 100*(owner[near] == owner[:, None]).mean()))
    return dict(zip(('direct_m', 'sorties', 'singletons', 'max_tasks', 'knn5'), np.array(result).T))


def measure(data, plans, pred=None):
    a, one = validate_planar(data, plans, pred)
    assert tours(a) == plans
    free = data.clone()
    free['plugs'][:, 1:] = 10
    b, ten = validate_planar(free, plans)
    assert tours(b) == plans
    for k in ('flight_wh', 'service_wh', 'metres', 'public_charges'):
        np.testing.assert_array_equal(one[k], ten[k])
    rows = {k: one[k] for k in METRICS}
    rows.update(critical(data, a))
    rows.update(geometry(data, plans))
    rows['detour_m'] = rows['metres'] - rows['direct_m']
    rows['free_s'] = ten['delivery_s']
    ledger.check(rows.pop('free_pred_s'), rows['free_s'], atol=.003)
    rows['fifo_s'] = one['delivery_s'] - ten['delivery_s']
    assert not rows['active_wait_s'].any() and rows['fifo_s'].min() >= -.003
    return a, b, rows


def run_case(folder, binary, year, seed, args):
    full = generate_plane(100, seed=year)
    sha, acts, original = source(year, seed)
    assert digest(full) == sha
    data = full[:args.n].clone()
    acts = acts[:args.n]
    first = data['plugs'].size(1) + 1
    initial = tours(acts)
    validate_changes(initial, initial, first, 'S')
    ledger0 = critical(data, acts)
    ledger.check(ledger0['mean_unload_s'] + ledger0['imbalance_s'], np.array(original['delivery_s'])[:args.n])
    outputs = {}
    for stage, parent, rng in [('I', None, 0)] + ([] if args.preflight else STAGES):
        dest = folder / f'{year}_{seed}_{stage}.npz'
        if dest.exists() and args.resume:
            with np.load(dest) as z:
                assert str(z['sha']) == sha
                outputs[stage] = tours(z['actions']), {k: z[k] for k in z['fields']}
            continue
        pred = None
        valid = np.zeros(len(data))
        elapsed = 0.
        if stage == 'I':
            plans = initial
        else:
            start, previous = outputs[parent]
            proposals, scores, elapsed = search(binary, data, [start], args.starts, args.steps,
                                                args.threads, seed=rng, planar='ME', repair=stage[0])
            plans = proposals[1]
            pred, valid = scores[1][:, :7], scores[1][:, 7]
            validate_changes(start, plans, first, stage[0])
        a, b, rows = measure(data, plans, pred)
        if stage == 'I':
            for k in ('metres', 'wh'):
                np.testing.assert_allclose(rows[k], np.array(original[k])[:args.n], atol=.001, rtol=0)
            if not ledger0['active_wait_s'].any():
                for k in METRICS:
                    if k in original:
                        np.testing.assert_allclose(rows[k], np.array(original[k])[:args.n], atol=.001, rtol=0)
        elif np.any(rows['me'] > previous['me'] + 5e-6):
            raise ValueError(f'ME incumbent lost: {year} {seed} {stage}')
        rows['raw_s'] = np.array(original['delivery_s'])[:args.n]
        rows['raw_wait_s'] = ledger0['active_wait_s']
        rows['valid'] = valid
        with dest.open('xb') as f:
            np.savez_compressed(f, actions=a, free_actions=b, fields=list(rows), **rows,
                                sha=sha, elapsed=elapsed, search_seed=rng)
        outputs[stage] = plans, rows
        print(year, seed, stage, 'wall', round(elapsed, 2), 'valid', round(valid.mean()),
              {k: round(float(rows[k].mean()), 3) for k in ('delivery_s','fifo_s','wh','me','queue_s','sorties')}, flush=True)


def write(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def paired_parts(gap, draw):
    base = gap['raw']
    parts = dict(retiming=base-gap['I'], station=gap['I']-gap['S'], within=gap['S']-gap['F'],
                 cross=gap['F']-gap['X'], residual=gap['X'])
    ledger.check(sum(parts.values()), base)
    parts.update(extra_fixed=gap['F']-gap['F2'], matched_cross=gap['F2']-gap['X'],
                 cross_after_extra=gap['F2']-gap['X2'], residual_after_extra=gap['X2'])
    denominator = base[draw].mean(1)
    for key, values in parts.items():
        sample = values[draw].mean(1)
        lo, hi = np.percentile(sample, [2.5, 97.5])
        pl, ph = np.percentile(100*sample/denominator, [2.5, 97.5])
        yield dict(effect=key, delta=values.mean(), lo=lo, hi=hi, share=100*values.mean()/base.mean(),
                   pct_lo=pl, pct_hi=ph, wins=int((values > 1e-6).sum()))


def report(folder, n):
    draw = np.random.default_rng(42).integers(n, size=(10000, n))
    means, effects, gaps = [], [], []
    for year in TESTS:
        data = {}
        for stage in ['I'] + [s for s, _, _ in STAGES]:
            for seed in (0, *SEEDS):
                with np.load(folder / f'{year}_{seed}_{stage}.npz') as z:
                    rows = {k: z[k].astype(float) for k in z['fields']}
                    data[stage, seed] = rows
            data[stage, 'avg'] = {k: np.mean([data[stage,s][k] for s in SEEDS], 0) for k in rows}
            for s in (0, *SEEDS, 'avg'):
                means.append(dict(year=year, seed=s, stage=stage, **{k: v.mean() for k,v in data[stage,s].items()}))
            for key in rows:
                delta = data[stage,'avg'][key] - data[stage,0][key]
                lo, hi = np.percentile(delta[draw].mean(1), [2.5, 97.5])
                pct = pl = ph = ''
                if key in ('delivery_s', 'free_s', 'fifo_s'):
                    base = data['I','avg']['raw_s'] - data['I',0]['raw_s']
                    pct = 100 * delta.mean() / base.mean()
                    pl, ph = np.percentile(100 * delta[draw].mean(1) / base[draw].mean(1), [2.5, 97.5])
                gaps.append(dict(year=year, stage=stage, metric=key, delta=delta.mean(), lo=lo, hi=hi,
                                 raw_share=pct, pct_lo=pl, pct_hi=ph))
        for s in (*SEEDS, 'avg'):
            for metric in ('delivery_s', 'me', 'wh'):
                gap = {k: data[k,s][metric] - data[k,0][metric] for k,j in data if j == s}
                before = data['I',s]['raw_s'] - data['I',0]['raw_s']
                after = data['I',s]['delivery_s'] - data['I',0]['delivery_s']
                scale = {'delivery_s': 1., 'me': 1./2400, 'wh': 0.}[metric]
                gap['raw'] = gap['I'] + scale * (before - after)
                for item in paired_parts(gap, draw):
                    effects.append(dict(year=year, seed=s, metric=metric, **item))
                    if metric == 'delivery_s' and s == 'avg':
                        print(year, item['effect'], *(round(float(item[k]), 2) for k in ('delta','share','pct_lo','pct_hi')))
    write(folder / 'means.csv', means)
    write(folder / 'effects.csv', effects)
    write(folder / 'gaps.csv', gaps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--n', type=int, default=100, choices=range(1,101))
    parser.add_argument('--starts', type=int, default=9)
    parser.add_argument('--steps', type=int, default=120000)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder = args.out
    folder.mkdir(exist_ok=args.resume)
    config = {k:v for k,v in vars(args).items() if k not in ('out','resume')}
    config['sources'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                         [Path(__file__), Path(__file__).with_name('uav_stations.cpp'), Path(__file__).with_name('uav_stations.py')]}
    manifest = folder / 'config.json'
    if args.resume:
        assert json.loads(manifest.read_text()) == config
    else:
        manifest.write_text(json.dumps(config, indent=2))
    with tempfile.TemporaryDirectory(dir=folder.resolve()) as tmp:
        solver = None if args.preflight else compile_planar(tmp)
        for year in TESTS:
            for seed in (0, *SEEDS):
                run_case(folder, solver, year, seed, args)
    if not args.preflight:
        report(folder, args.n)
    print('PLANAR_REPAIR_COMPLETE', args.out)


if __name__ == '__main__':
    main()
