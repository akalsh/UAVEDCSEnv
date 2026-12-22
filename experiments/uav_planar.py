"""2D U5-CS and Base: python -I experiments/uav_planar.py run_planar_01.

Arm names encode objective, search capacity and replay capacity. Base entries
are null (action padding all zero) on analytically infeasible instances only.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_stations import simulate
from uav_congestion import planar_summary
from uav_search import READY, UAVEDCSEnv, audit_routes, check_step, dispatch, metrics
from uav_stations import digest, direct_margin, search
from uavedcs import generate_plane

CLOCKS = ('delivery_s', 'system_s', 'last_charge_s', 'tail_s')
PREDICTED = ('system_s', 'wh', 'queue_s', 'public_queue_s', 'public_charges', 'delivery_s', 'last_charge_s')


def compile_planar(folder):
    binary = Path(folder).resolve() / 'solver'
    subprocess.run(['g++', '-std=c++17', '-O3', '-fopenmp', '-DUAV_PLANAR',
                    Path(__file__).with_name('uav_stations.cpp'), '-o', binary], check=True)
    return binary


def station_witness(data):
    """Maximize minimum reserve slack over UAV and optional outbound/inbound stops.

    Site id 1 means the corresponding public stop is omitted. At least one
    public visit is required here; direct margins are computed separately.
    """
    h = data['plugs'].size(1)
    loc = data['locs'].double()
    sites = loc[:, 1:h+1]
    home = (sites - sites[:, :1]).norm(dim=-1)[:, None]
    d = torch.cdist(loc[:, h+1:], sites, compute_mode='donot_use_mm_for_euclid_dist')[:, None]
    v, mass, usable = (data[k].double()[:, :, None] for k in ('speed', 'empty', 'battery_max'))
    usable = usable - data['reserve'].double()[:, :, None]
    load = data['demand'].double()[:, None]
    hover = 80 + 28 * mass**1.5
    empty = (hover + .04 * v**3) / (3600 * v)
    full = (80 + 28 * (mass + load)**1.5 + .04 * v**3) / (3600 * v)
    service = hover * data['service'][:, None] / 3600
    best = torch.full_like(full, torch.inf)
    code = torch.zeros_like(best, dtype=torch.long)
    for out in range(h):
        for back in range(h):
            if out == back == 0:
                continue
            middle = empty * d[..., out] + service + full * d[..., back]
            peak = torch.maximum(middle, torch.maximum(empty * home[..., out:out+1], full * home[..., back:back+1]))
            code = torch.where(peak < best, out * h + back, code)
            best = torch.minimum(best, peak)
    slack = (usable - best).masked_fill(load > data['payload_max'][:, :, None], -torch.inf)
    margin, owner = slack.max(1)
    choice = code.gather(1, owner[:, None]).squeeze(1)
    return margin, torch.stack((owner, 1 + choice // h, 1 + choice % h), -1)


def witness_routes(witness):
    plans = []
    for row in witness.tolist():
        routes = [[] for _ in range(10)]
        for node, (owner, out, back) in enumerate(row, 6):
            if out != 1:
                routes[owner].append(out)
            routes[owner].append(node)
            if back != 1:
                routes[owner].append(back)
            routes[owner].append(1)
        plans.append(routes)
    return plans


def replay_planar(data, actions):
    """Replay actual event actions, audit physical paths, then run an independent heap."""
    env = UAVEDCSEnv()
    td = env.reset(data)
    rounds = torch.zeros_like(td['events'][:, 0])
    for action in actions.unbind(1):
        rounds += ((td['state'] == READY) & ~td['done']).any(1).long()
        td = check_step(env, td, action)
    if not (td['success'].all() and td['completed'].all() and (td['pickups'] == 60).all()):
        raise ValueError('incomplete route')
    torch.testing.assert_close(td['delivered'].sum(1), data['demand'].sum(1))
    torch.testing.assert_close(td['system_s'], td['clock'])
    torch.testing.assert_close(td['system_s'], torch.maximum(td['delivery_s'], td['last_charge_s']))
    torch.testing.assert_close(td['tail_s'], td['system_s'] - td['delivery_s'])
    td['rounds'], td['forced'] = rounds, torch.zeros_like(rounds)
    rows = {k: v.numpy() for k, v in metrics(td).items()}
    rows.update({key: td[key][:, 0].numpy() for key in CLOCKS})
    rows['wh'] = rows['flight_wh'].astype(float) + rows['service_wh']
    rows['me'] = .5 * (rows['delivery_s'] / 1200 + rows['wh'] / 650)
    audit_routes(data, actions.numpy(), rows)
    heap = []
    inputs = {key: v.double().numpy() for key, v in data.items()}
    for i, act in enumerate(actions.numpy()):
        routes = [r[r != 0].tolist() for r in act.T]
        assert all(not (1 < x < 6 and 1 < y < 6) for r in routes for x, y in zip(r, r[1:]))
        stats = simulate({key: v[i] for key, v in inputs.items()}, routes)
        if stats is None:
            raise ValueError(f'heap reserve violation: {i}')
        heap.append(stats)
    for key in heap[0].keys() & rows.keys():
        # A single-UAV witness can exceed 40,000 s. Leg times and Wh are
        # float32 before accumulation, unlike the independent float64 heap.
        rtol = 2e-6 if key == 'wh' else 1e-7 if key.endswith('_s') or key == 'seconds' else 0.
        np.testing.assert_allclose(rows[key], [s[key] for s in heap], atol=.003, rtol=rtol, err_msg=key)
    rows['public_queue_s'] = np.array([s['public_queue_pred_s'] for s in heap])
    rows['terminal_charges'] = np.array([s['terminal'] for s in heap])
    # Home has M slots; queues must be entirely public.
    np.testing.assert_allclose(rows['public_queue_s'], rows['queue_s'], atol=.003, rtol=0)
    if (data['plugs'] == 10).all():
        assert not rows['queue_s'].any()
    return rows


def validate_planar(data, plans, pred=None):
    actions = dispatch(data, plans)
    rows = replay_planar(data, actions)
    if pred is not None:
        for col, key in enumerate(PREDICTED):
            np.testing.assert_allclose(rows[key], pred[:, col], atol=.003, rtol=0, err_msg=key)
    return actions.numpy().astype(np.uint8), rows


def base_rows(data, direct, plans, pred, fields):
    # Preserve the original row ids, including certified infeasible cases.
    indices = np.flatnonzero(direct)
    rows = {key: [None] * len(data) for key in fields}
    if not len(indices):
        return np.zeros((len(data), 0, 10), np.uint8), rows
    a, cols = validate_planar(data[indices], [plans[0][i] for i in indices], pred[0][indices])
    assert not cols['public_charges'].any()
    for key, values in cols.items():
        for i, v in zip(indices, values.tolist()):
            rows[key][i] = v
    padded = np.zeros((len(data), *a.shape[1:]), np.uint8)
    padded[indices] = a
    return padded, rows


def scenario(binary, root, seed, batch, budget):
    start = time.perf_counter()
    params = dict(batch=batch, n=60, m=10, seed=seed, plugs=1)
    data = generate_plane(**params)
    free = data.clone()
    free['plugs'][:, 1:] = 10
    margin = direct_margin(data)
    slack, witness = station_witness(data)
    if margin.abs().min() <= 1e-4 or slack.min() <= 1e-4:
        raise ValueError('ambiguous direct margin or missing station witness')
    direct = (margin >= 0).all(1).numpy()
    print(seed, 'direct feasible', direct.sum(), '/', batch, 'unreachable tasks', int((margin < 0).sum()),
          'minimum station margin Wh', float(slack.min()), flush=True)
    arrays, results = {}, {}
    arrays['witness'], _ = validate_planar(data, witness_routes(witness))
    record = dict(data=params, data_sha256=digest(data), ten_sha256=digest(free), budget=budget,
                  direct_margin_wh=margin.tolist(), direct_feasible=direct.tolist(),
                  station_margin_wh=slack.tolist(), station_witness=witness.tolist(),
                  witness_fields=['uav_zero_based', 'out_node_or_home', 'back_node_or_home'],
                  results=results, search_s={})
    for objective in ('M', 'ME'):
        for trained, inputs, alternate, other in [('one', data, 'ten', free), ('ten', free, 'one', data)]:
            arm = f'{objective}_{trained}'
            plans, pred, wall = search(binary, inputs, [], planar=objective, include_base=trained == 'one', **budget)
            record['search_s'][arm] = wall
            print(seed, arm, 'search_s', round(wall, 2), flush=True)
            original = None
            for tested, dataset in [(trained, inputs), (alternate, other)]:
                name = arm + '_' + tested
                arrays[name], rows = validate_planar(dataset, plans[1], pred[1] if tested == trained else None)
                if original is None:
                    original = rows
                else:
                    for key in ('flight_wh', 'service_wh', 'wh', 'metres', 'public_charges'):
                        np.testing.assert_array_equal(rows[key], original[key], err_msg=key)
                assert (rows['public_charges'][~direct] > 0).all()
                results[name] = {k: v.tolist() for k, v in rows.items()}
                print(seed, name, {k: round(rows[k].mean(), 5) for k in (*CLOCKS, 'wh', 'me', 'queue_s', 'public_charges')}, flush=True)
            if trained == 'one':
                name = objective + '_Base'
                arrays[name], results[name] = base_rows(data, direct, plans, pred, original)
    record['summary'] = planar_summary(results, direct)
    record['elapsed_s'] = time.perf_counter() - start
    np.savez_compressed(root / f'{seed}.npz', **arrays)
    (root / f'{seed}.json').write_text(json.dumps(record, allow_nan=False))
    for objective, field in [('M', 'delivery_s'), ('ME', 'me')]:
        key = f'{objective}_ten_one-{objective}_one_one'
        print(seed, key, field, record['summary']['pairs'][key][field], flush=True)


def audit_saved(root, seed):
    """Verify persisted traces independently of proposal generation and serialization."""
    record = json.loads((root / f'{seed}.json').read_text())
    data = generate_plane(**record['data'])
    free = data.clone()
    free['plugs'][:, 1:] = 10
    assert digest(data) == record['data_sha256'] and digest(free) == record['ten_sha256']
    margin = direct_margin(data)
    direct = (margin >= 0).all(1).numpy()
    np.testing.assert_array_equal(margin, record['direct_margin_wh'])
    np.testing.assert_array_equal(direct, record['direct_feasible'])
    slack, witness = station_witness(data)
    np.testing.assert_array_equal(slack, record['station_margin_wh'])
    np.testing.assert_array_equal(witness, record['station_witness'])
    assert slack.min() > 1e-4
    with np.load(root / f'{seed}.npz') as arrays:
        np.testing.assert_array_equal(arrays['witness'], dispatch(data, witness_routes(witness)))
        replay_planar(data, torch.from_numpy(arrays['witness']).long())
        for name, saved in record['results'].items():
            valid = direct if name.endswith('_Base') else np.ones(len(data), dtype=bool)
            actions = arrays[name]
            assert not actions[~valid].any()
            assert all(x is None for values in saved.values() for x in np.asarray(values)[~valid])
            if not valid.any():
                continue
            inputs = free if name.endswith('_ten') else data
            rows = replay_planar(inputs[np.flatnonzero(valid)], torch.from_numpy(actions[valid]).long())
            assert rows.keys() == saved.keys()
            for key, values in rows.items():
                np.testing.assert_array_equal(values, np.asarray(saved[key])[valid], err_msg=f'{name} {key}')
            if name.endswith('_one'):
                # WAIT positions may differ but the station and customer orders cannot.
                for a, b in zip(actions, arrays[name[:-3] + 'ten']):
                    for r, s in zip(a.T, b.T):
                        np.testing.assert_array_equal(r[r != 0], s[s != 0])
    assert record['summary'] == planar_summary(record['results'], direct)
    print('PLANAR_AUDIT_COMPLETE', seed, len(data), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--seeds', nargs='+', type=int, default=[2025, 2026, 2028])
    parser.add_argument('--batch', type=int, default=100)
    parser.add_argument('--starts', type=int, default=9)
    parser.add_argument('--steps', type=int, default=120000)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--search-seed', type=int, default=2026)
    parser.add_argument('--audit', action='store_true', help='replay saved actions without running search')
    args = parser.parse_args()
    if not 1 <= args.threads <= 8 or min(args.starts, args.steps, args.batch) <= 0:
        parser.error('positive budget and 1-8 threads required')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.audit:
        for seed in args.seeds:
            audit_saved(args.run, seed)
        return
    args.run.mkdir(exist_ok=False)
    budget = dict(starts=args.starts, steps=args.steps, threads=args.threads, seed=args.search_seed)
    with tempfile.TemporaryDirectory(dir=args.run.resolve()) as tmp:
        binary = compile_planar(tmp)
        for seed in args.seeds:
            scenario(binary, args.run, seed, args.batch, budget)
    print('PLANAR_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
