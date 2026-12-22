"""Paired U5 charger-access experiment. Run with python -I experiments/uav_stations.py OUT."""

import argparse
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uav_search import DATA, NAMES, UAVEDCSEnv, digest, dispatch, generate, replay


def direct_margin(data):
    """Best usable Wh remaining on a dedicated home-task-home trip, by task."""
    v = data['speed'].double()[:, :, None]
    mass = data['empty'].double()[:, :, None]
    load = data['demand'].double()[:, None]
    xy = data['locs'].double()
    first = data['plugs'].size(1) + 1
    d = (xy[:, first:] - xy[:, 1:2]).norm(dim=-1)[:, None]
    hover = 80 + 28 * mass**1.5
    flight = hover + 80 + 28 * (mass + load)**1.5 + .08 * v**3
    wh = (flight * d / v + hover * data['service'][:, None]) / 3600
    usable = (data['battery_max'].double() - data['reserve'].double())[:, :, None]
    return (usable - wh).masked_fill(load > data['payload_max'][:, :, None], -torch.inf).amax(1)


def seeds(folder, data):
    out = []
    for name in NAMES:
        path = folder / f'{name}_0_p1'
        record = json.loads(path.with_suffix('.json').read_text())
        assert digest(data) == record['data_sha256']
        a = torch.load(path.with_suffix('.pt'), weights_only=True, map_location='cpu')
        assert not ((a == 2) | (a == 3)).any()
        out.append([[x[x != 0].tolist() for x in row.T] for row in a])
    return out


def _check_initial(initial, batch):
    if not isinstance(initial, (list, tuple)) or len(initial) != 1:
        raise ValueError('repair requires initial=[plans]')
    plans = initial[0]
    if not isinstance(plans, (list, tuple)) or len(plans) != batch:
        raise ValueError('repair requires one fleet per case')
    for i, fleet in enumerate(plans):
        if not isinstance(fleet, (list, tuple)) or len(fleet) != 10:
            raise ValueError(f'invalid seed for case {i}: expected 10 UAVs')
        # Check the wire format here; the solver checks coverage and physical
        # feasibility before starting any workers.
        for j, tour in enumerate(fleet):
            if (not isinstance(tour, (list, tuple)) or len(tour) > 4 * 60 or
                    any(not isinstance(x, (int, np.integer)) or isinstance(x, bool) or
                        not 1 <= x < 66 for x in tour)):
                raise ValueError(f'invalid seed for case {i}, UAV {j}: expected node ids 1-65')


def search(binary, data, initial, starts, steps, threads, seed=2026, ban_outbound=False,
           *, planar=None, include_base=False, repair=None):
    """Repair one planar ME fleet per case (initial=[plans], implicit initial home).

    S changes public stops, F also routes within fixed pickup sets, X also
    transfers pickups. Only key 1 is returned; prediction column 7 counts
    feasible non-identity trials evaluated across starts, excluding seeds.
    """
    if data['demand'].shape[1] != 60 or data['speed'].shape[1] != 10:
        raise ValueError('U5 requires 60 tasks, 10 UAVs')
    if repair is not None:
        if repair not in ('S', 'F', 'X') or planar != 'ME' or include_base or ban_outbound:
            raise ValueError('repair requires S, F or X, planar=ME and unrestricted CS only')
        _check_initial(initial, len(data))
        mode = {'S': 2, 'F': 3, 'X': 4}[repair]
    else:
        mode = int(not initial)  # paired seeds (0) or constructor (1)
    if (any(not isinstance(v, (int, np.integer)) or isinstance(v, bool)
            for v in (starts, steps, threads, seed)) or starts < 1 or
            steps < (0 if repair else 1) or not 1 <= threads <= 8):
        raise ValueError('positive budget (zero steps allowed for repair), 1-8 threads required')
    if data['plugs'].size(1) != (5 if planar else 3) or not ((data['plugs'] >= 1) & (data['plugs'] <= 10)).all():
        raise ValueError('unexpected station count or plug capacity')
    buf = io.StringIO()
    print(len(data), starts, steps, threads, mode, seed, file=buf)
    if planar:
        if planar not in ('M', 'ME') or not mode or ban_outbound:
            raise ValueError('planar mode requires M or ME and an unrestricted constructor or repair')
        direct = [False] * len(data) if repair else (direct_margin(data) >= 0).all(1).tolist()
        print(int(planar == 'ME'), int(include_base), file=buf)
    distances = UAVEDCSEnv().reset(data)['distances']
    tasks = torch.stack([data['demand'], data['service']], -1)
    fleet = torch.stack([data[k] for k in ('speed', 'empty', 'payload_max', 'battery_max', 'reserve')], -1)
    sites = torch.stack([data['plugs'], data['watts']], -1)
    features = torch.cat([distances.flatten(1), tasks.flatten(1), fleet.flatten(1),
                          data['watts'][:, :1], sites.flatten(1)], 1)
    for i, row in enumerate(features):
        flags = [int(ban_outbound)]
        if planar:
            flags.append(int(direct[i]))
        print(*flags, *(format(x, '.12g') for x in row.tolist()), file=buf)
        for candidate in initial:
            for tour in candidate[i]:
                print(len(tour), *tour, file=buf)
    start = time.perf_counter()
    output = subprocess.run([binary], input=buf.getvalue(), text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE if repair else None)
    elapsed = time.perf_counter() - start
    if repair and output.returncode == 2:
        raise ValueError(output.stderr.strip())
    output.check_returncode()
    lines = iter(output.stdout.splitlines())
    base = direct if planar and include_base else [not mode] * len(data)
    proposals = {k: [None] * len(data) for k in range(int(not any(base)), 2)}
    columns = 8 if repair else 7 if planar else 5
    predicted = {k: np.full((len(data), columns), np.nan) for k in proposals}
    for _ in range(len(data) + sum(base)):
        i, k = map(int, next(lines).split())
        assert proposals[k][i] is None and (k == 1 or base[i])
        predicted[k][i] = list(map(float, next(lines).split()))
        proposals[k][i] = [list(map(int, next(lines).split())) for _ in range(10)]
    assert next(lines, None) is None
    return proposals, predicted, elapsed


def paired(delta):
    draw = np.random.default_rng(42).integers(0, len(delta), (10000, len(delta)))
    return dict(mean=delta.mean().item(), ci=np.percentile(delta[draw].mean(1), [2.5, 97.5]).tolist(),
                wins=int((delta < -.001).sum()), losses=int((delta > .001).sum()))


def validate(data, plans, pred, cs):
    a = dispatch(data, plans)
    rows = replay(data, a)
    count = np.asarray(rows['public_charges'])
    if not cs:
        assert not count.any()
    # Check both physical clocks and queue totals, not just task coverage.
    for col, metric in [(0, 'seconds'), (1, 'wh'), (2, 'queue_s'), (4, 'public_charges')]:
        np.testing.assert_allclose(rows[metric], pred[:, col], atol=.003, rtol=0, err_msg=metric)
    rows['public_queue_pred_s'] = pred[:, 3].tolist()
    return a, rows


def scenario(binary, args, base, initial, half_width, home):
    data = base[:args.batch].clone()
    data['locs'][:, 4:, 0] *= half_width / 2000
    data['plugs'][:, 0] = home
    margin = direct_margin(data)
    unreachable = margin < 0
    assert margin.abs().min() > 1e-4
    extended = half_width != 2000
    if extended:
        assert unreachable.any(1).all()
    else:
        assert not unreachable.any()
    label = f'x{half_width}_h{home}'
    print(label, 'unreachable', int(unreachable.sum()), 'instances', int(unreachable.any(1).sum()), flush=True)
    budget = dict(starts=args.starts, steps=args.steps, threads=args.threads, seed=args.search_seed,
                  ban_outbound=args.ban_outbound)
    plans, pred, wall = search(binary, data, [] if extended else initial, **budget)
    record = dict(data_sha256=digest(data), search_s=wall, budget=budget, half_width=half_width,
                  home=home, direct_margin_wh=margin.tolist(), results={})
    path = args.run / label
    arrays = {}
    for k, proposals in plans.items():
        name = 'CS' if k else 'Base'
        a, rows = validate(data, proposals, pred[k], k)
        arrays[name] = a.numpy().astype(np.uint8)
        record['results'][name] = rows
        print(label, name, {key: round(float(np.mean(rows[key])), 4) for key in
              ('seconds', 'wh', 'metres', 'queue_s', 'public_queue_pred_s', 'public_charges')},
              'using CS', int(np.count_nonzero(rows['public_charges'])), 'search_s', round(wall, 2), flush=True)
    if not extended:
        delta = pred[1][:, 0] - pred[0][:, 0]
        record['paired_s'] = paired(delta)
        print('CS-Base', record['paired_s'], flush=True)
    else:
        assert (pred[1][:, 4] > 0).all()
        # Same routes and immediate dispatch, remove public congestion only.
        unlimited = data.clone()
        unlimited['plugs'][:, 1:] = 10
        a = dispatch(unlimited, plans[1])
        rows = replay(unlimited, a)
        arrays['unlimited'] = a.numpy().astype(np.uint8)
        record['results']['unlimited'] = rows
        assert not np.any(rows['queue_s'])
        np.testing.assert_allclose(rows['wh'], record['results']['CS']['wh'], atol=.001)
        record['congestion_s'] = paired(pred[1][:, 0] - rows['seconds'])
        print('public congestion', record['congestion_s'], flush=True)
    np.savez_compressed(path.with_suffix('.npz'), **arrays)
    path.with_suffix('.json').write_text(json.dumps(record, allow_nan=False))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--source', type=Path, default=Path('run_uav_search_01'))
    parser.add_argument('--batch', type=int, default=100)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--search-seed', type=int, default=2026)
    parser.add_argument('--starts', type=int, default=9)
    parser.add_argument('--steps', type=int, default=120000)
    parser.add_argument('--home', nargs='+', type=int, default=[2, 3, 10])
    parser.add_argument('--skip-extended', action='store_true')
    parser.add_argument('--ban-outbound', action='store_true', help='exclude direct home-to-public legs')
    args = parser.parse_args()
    if args.ban_outbound and not args.skip_extended:
        parser.error('the extended-map constructor requires outbound station access; use --skip-extended')
    assert 0 < args.batch <= 100 and 0 < args.threads <= 8 and args.starts >= 2 and args.steps > 0
    assert all(0 < n <= 10 for n in args.home)
    torch.set_num_threads(1)
    args.run.mkdir(exist_ok=False)
    base = generate(**DATA)
    initial = seeds(args.source, base)
    with tempfile.TemporaryDirectory(dir=args.run.resolve()) as tmp:
        binary = Path(tmp) / 'solver'
        subprocess.run(['g++', '-std=c++17', '-O3', '-fopenmp', Path(__file__).with_suffix('.cpp'),
                        '-o', binary], check=True)
        for home in args.home:
            scenario(binary, args, base, initial, 2000, home)
        if not args.skip_extended:
            scenario(binary, args, base, initial, 3600, 10)
    print('STATIONS_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
