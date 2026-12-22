"""CPU accounting on saved 60/10 actions only. Run with python -I experiments/uav_breakdown.py.

H=home, T=task, P=public; a sortie runs from departure through next H, not next P.
All comparisons are descriptive accounting, not counterfactual dispatch simulations.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
from uav_pilot import UAVEDCSEnv, generate, digest
from uavedcs.envs.events import READY, FLYING, SERVICING, UNLOADING, CHARGING, QUEUING, HOME

SEEDS = (101, 202, 303)
CORE = ('HT', 'TT', 'TH')
PUBLIC = ('HP', 'TP', 'PP', 'PT', 'PH')
TIME = ('flight_s', 'service_s', 'unload_s', 'home_charge_s', 'public_charge_s',
        'queue_s', 'active_wait_s')


def check(x, y, atol=1e-8, rtol=0, name=''):
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('nonfinite ' + name)
    np.testing.assert_allclose(x, y, atol=atol, rtol=rtol, err_msg=name)


def sources(root):
    for label in [f'{arm}_{s}' for arm in ('ME', 'M') for s in SEEDS] + ['U4']:
        path = (root / 'run_scale_01/U4_60_10_b1_p1.npz' if label == 'U4'
                else root / 'run_objectives_01' / f'{label}.npz')
        with np.load(path, allow_pickle=False) as f:
            rows = dict(f)
        yield label, [path], str(rows['sha']), rows.pop('actions'), rows
    for label in ('U5', 'U5_equal'):
        path = root / 'run_uav_search_01' / f'{label}_0_p1.pt'
        record = json.loads(path.with_suffix('.json').read_text())
        actions = torch.load(path, weights_only=True, map_location='cpu').numpy()
        yield label, [path, path.with_suffix('.json')], record['data_sha256'], actions, record['instances']


@torch.inference_mode()
def replay(data, actions, rows=None):
    """Integrate pre-event states. A READY action starts flight or WAIT immediately."""
    env = UAVEDCSEnv()
    td = env.reset(data)
    b, m = data['speed'].shape
    first = 1 + data['plugs'].shape[1]
    if actions.shape[::2] != (b, m) or actions.dtype.kind not in 'iu':
        raise ValueError('bad action matrix')
    u = {k: np.zeros((b, m)) for k in (*TIME, 'post_finish_s', 'finish_s', 'last_unload_s')}
    last_dispatch = np.where(actions != 0, np.arange(actions.shape[1])[None, :, None], -1).max(1)
    last_claim = np.zeros((b, 1))
    for t, act in enumerate(torch.as_tensor(actions, dtype=torch.long).unbind(1)):
        state, home = td['state'].numpy(), td['current_node'].numpy() == HOME
        clock = td['clock'].numpy()
        ready = (state == READY) & ~td['done'].numpy()
        a = act.numpy()
        if ((a != 0) & ~ready).any():
            raise ValueError(f'non-WAIT on busy or padded row at {t}')
        if rows is not None and 'clock' in rows:
            check(clock[:, 0], rows['clock'][:, t], 0.002, name='clock')
            np.testing.assert_array_equal(ready, rows['ready'][:, t])
        last_claim = np.where((a >= first).any(1, keepdims=True), clock, last_claim)
        td = env.step(td.set('action', act))['next']
        if td['failure'].any():
            raise ValueError(f'invalid trace at event {t}')
        end = td['clock'].numpy()
        dt = end - clock
        waiting = ready & (a == 0)
        masks = ((state == FLYING) | (a != 0), state == SERVICING, state == UNLOADING,
                 (state == CHARGING) & home, (state == CHARGING) & ~home, state == QUEUING,
                 waiting & (last_dispatch > t), waiting & (last_dispatch < t))
        for key, mask in zip((*TIME, 'post_finish_s'), masks, strict=True):
            u[key] += dt * mask
        # Last physical event, including any non-preemptible recharge after unloading.
        u['finish_s'] = np.where((dt > 0) & ~waiting, end, u['finish_s'])
        u['last_unload_s'] = np.where(state == UNLOADING, end, u['last_unload_s'])
    if not td['success'].all() or not td['completed'].all():
        raise ValueError('incomplete trajectory')
    finish = u['finish_s']
    check(sum(u[k] for k in TIME), finish, name='time budget')
    check(finish + u['post_finish_s'], np.broadcast_to(td['clock'].numpy(), finish.shape))
    check(finish.max(1), td['clock'].numpy()[:, 0])
    check(u['post_finish_s'] + u['active_wait_s'], td['idle_s'].numpy())
    check(u['queue_s'], td['queue_s'].numpy())
    check(u['home_charge_s'] + u['public_charge_s'], td['charge_s'].numpy())
    # An unload tied with the last dispatch is processed BEFORE that dispatch.
    u['terminal_charge_s'] = finish - u['last_unload_s']
    u['terminal_charge'] = (u['terminal_charge_s'] > 0).astype(int)
    np.testing.assert_array_equal(u['terminal_charge'], (finish > 0) & (u['last_unload_s'] <= last_claim))
    u['intermediate_home_s'] = u['home_charge_s'] - u['terminal_charge_s']
    if (u['intermediate_home_s'] < -1e-8).any():
        raise ValueError('terminal charge exceeds home charge')
    return td, u


def since_reset(amount, reset):
    """Inclusive sum since previous reset, on flattened, route-ordered legs."""
    total = np.r_[0., np.cumsum(amount, dtype=float)]
    start = np.maximum.accumulate(np.where(reset, np.arange(1, len(reset) + 1), 0))
    return total[1:] - total[np.r_[0, start[:-1]]]


def routes(data, actions, td, u):
    """Independent float64 geometry/energy ledger. Every non-WAIT is one directed leg."""
    b, n = data['demand'].shape
    m = data['speed'].shape[1]
    first = 1 + data['plugs'].shape[1]
    xy = data['locs'].numpy().astype(float)
    a = actions.transpose(0, 2, 1)
    i, j, t = a.nonzero()  # instance, aircraft, chronological dispatch
    dst = a[i, j, t].astype(int)
    h, task = dst == HOME, dst >= first
    p = ~(h | task)
    last = np.r_[(np.diff(i*m+j) != 0), True]
    if not h[last].all():
        raise ValueError('open sortie')
    src = np.r_[HOME, dst[:-1]]  # every used aircraft ends at H
    c = (dst - first).clip(min=0)
    trip = h.cumsum() - h
    sizes = np.bincount(trip, weights=task)
    if (sizes == 0).any():
        raise ValueError('empty sortie outside the fixed-task decomposition')
    q = np.zeros((b, n), dtype=int)
    np.add.at(q, (i[task], c[task]), 1)
    check(q, 1, name='exactly one visit')

    def by_plane(x):
        return np.bincount(i*m+j, weights=x, minlength=b*m).reshape(b, m)

    def by_case(x):
        return np.bincount(i, weights=x, minlength=b)

    demand = data['demand'].numpy()[i, c] * task
    post = since_reset(demand, h)
    if (post > data['payload_max'].numpy()[i, j] + 1e-5).any():
        raise ValueError('overload')
    load = post - demand
    speed = data['speed'].numpy()[i, j].astype(float)
    empty = data['empty'].numpy()[i, j].astype(float)
    km = np.linalg.norm(xy[i, dst] - xy[i, src], axis=1) / 1000
    flight = km * 1000 / speed
    service = data['service'].numpy()[i, c] * task
    hover = 80 + 28 * (empty + load)**1.5
    fw = (hover + 0.04 * speed**3) * flight / 3600
    sw = hover * service / 3600
    extra = (hover - 80 - 28 * empty**1.5) * flight / 3600
    used = since_reset(fw + sw, h | p)
    if (used > (data['battery_max'] - data['reserve']).numpy()[i, j] + 1e-4).any():
        raise ValueError('reserve violation')
    seconds = used * 3600 / (0.9 * data['watts'].numpy()[i, (dst-1).clip(max=first-2)].astype(float))
    terminal = last & (u['terminal_charge'][i, j] == 1)
    charge = h & (~last | terminal)
    for key, mask in [('terminal_charge_s', terminal), ('home_charge_s', charge), ('public_charge_s', p)]:
        check(u[key], by_plane(seconds * mask), 0.001, name=key)
    check(u['flight_s'], by_plane(flight), 0.001)
    check(u['service_s'], by_plane(service))
    check(u['unload_s'], by_plane(15*h))
    for key, val in [('distance', km*1000), ('flight_wh', fw), ('service_wh', sw),
                     ('delivered', demand), ('charges', charge | p), ('public_charges', p)]:
        check(by_plane(val), td[key].numpy(), 1e-5, 2e-6, key)
    u.update(km=by_plane(km), tasks=by_plane(task), sorties=by_plane(h),
             flight_wh=by_plane(fw), service_wh=by_plane(sw), public_charges=by_plane(p),
             home_charges=by_plane(charge), delivered_kg=by_plane(demand))
    u['wh'] = u['flight_wh'] + u['service_wh']
    r = {k: v.sum(1) for k, v in u.items() if k not in ('finish_s', 'last_unload_s')}
    r['tasks_per_sortie'] = n / r['sorties']
    r['singletons'] = by_case(h & (sizes[trip] == 1))
    r['singleton_fraction'] = r['singletons'] / r['sorties']
    r['kg_per_sortie'] = r['delivered_kg'] / r['sorties']
    r['payload_flight_wh'] = by_case(extra)
    r['empty_flight_wh'] = r['flight_wh'] - r['payload_flight_wh']
    r['flight_wh_per_km'] = r['flight_wh'] / r['km']
    r['legs'] = by_case(np.ones(len(i)))
    r['km_per_leg'] = r['km'] / r['legs']
    r['km_per_sortie'] = r['km'] / r['sorties']

    def kind(nodes):
        return np.where(nodes == HOME, 'H', np.where(nodes >= first, 'T', 'P'))

    code = np.char.add(kind(src), kind(dst))
    for key in (*CORE, *PUBLIC):
        mask = code == key
        r[key + '_count'] = by_case(mask)
        r[key + '_km'] = by_case(km * mask)
        r[key + '_wh'] = by_case(fw * mask)
        if key in CORE:
            if not r[key + '_count'].min():
                raise ValueError('undefined mean length for ' + key)
            r[key + '_mean_km'] = r[key + '_km'] / r[key + '_count']
    for suffix, key in [('_count', 'legs'), ('_km', 'km'), ('_wh', 'flight_wh')]:
        r['public_legs' + suffix] = sum(r[x + suffix] for x in PUBLIC)
        check(sum(r[x + suffix] for x in CORE) + r['public_legs' + suffix], r[key], name=key)
    check(r['legs'], n + r['sorties'] + r['public_charges'])

    # Shortcut P stops geometrically (not a battery-feasible rescheduling claim).
    # This restores HT=TH=S, TT=N-S even on trips containing several P stops.
    direct_dst = dst[~p]
    direct_src = np.r_[HOME, direct_dst[:-1]]
    direct = np.char.add(kind(direct_src), kind(direct_dst))
    d = np.linalg.norm(xy[i[~p], direct_dst] - xy[i[~p], direct_src], axis=1) / 1000
    for key in CORE:
        mask = direct == key
        counts = r['sorties'] if key != 'TT' else n - r['sorties']
        check(np.bincount(i[~p], weights=mask), counts)
        r['direct_' + key + '_mean_km'] = np.bincount(i[~p], weights=d * mask) / counts
    r['public_detour_km'] = r['km'] - np.bincount(i[~p], weights=d)
    if (r['public_detour_km'] < -1e-8).any():
        raise ValueError('negative detour')
    r['TT_cross_half'] = by_case((code == 'TT') & (xy[i, dst, 0] * xy[i, src, 0] < 0))
    coords = xy[:, first:]
    dist = np.linalg.norm(coords[:, :, None] - coords[:, None, :], axis=3)
    dist[:, np.arange(n), np.arange(n)] = np.inf
    nn = dist.argsort(axis=2, kind='stable')[:, :, :5]
    for key, ids in [('uav', j), ('sortie', trip)]:
        owner = np.empty((b, n), dtype=int)
        owner[i[task], c[task]] = ids[task]
        same = owner[np.arange(b)[:, None, None], nn] == owner[:, :, None]
        for k in (1, 5):
            r[f'nn{k}_same_{key}_pct'] = 100 * same[:, :, :k].mean((1, 2))
        # Expected agreement for random placement with exactly these group sizes.
        base = (owner[:, :, None] == owner[:, None, :]).sum((1, 2)) - n
        r[f'nn5_excess_{key}_pp'] = r[f'nn5_same_{key}_pct'] - 100*base/(n*(n-1))
    return r


def account(data, actions, rows=None):
    td, u = replay(data, actions, rows)
    r = routes(data, actions, td, u)
    finish = u['finish_s']
    critical = finish.argmax(1)  # smallest ID for exact ties
    u['critical'] = (np.arange(finish.shape[1]) == critical[:, None]).astype(int)
    r['makespan_s'] = finish.max(1)
    r['mean_finish_s'] = finish.mean(1)
    r['imbalance_s'] = r['makespan_s'] - r['mean_finish_s']
    r['last_delivery_s'] = u['last_unload_s'].max(1)
    r['terminal_extension_s'] = r['makespan_s'] - r['last_delivery_s']
    r['terminal_extends'] = (r['terminal_extension_s'] > 0).astype(int)
    r['queue_incidence'] = (r['queue_s'] > 0).astype(int)
    r['critical_queued'] = (u['queue_s'][np.arange(len(critical)), critical] > 0).astype(int)
    r['mean_work_no_wait_s'] = sum(u[k].mean(1) for k in TIME if k not in ('queue_s', 'active_wait_s'))
    for k in (*TIME, 'terminal_charge_s', 'intermediate_home_s', 'terminal_charge',
              'tasks', 'sorties', 'km', 'wh'):
        r['mean_' + k] = u[k].mean(1)
        r['critical_' + k] = u[k][np.arange(len(critical)), critical]
    check(sum(r['critical_' + k] for k in TIME), r['makespan_s'])
    check(sum(r['mean_' + k] for k in TIME) + r['imbalance_s'], r['makespan_s'])
    check(r['post_finish_s'] / finish.shape[1], r['imbalance_s'])
    r['objective'] = 0.5 * (r['makespan_s']/1200 + r['wh']/650)
    if rows is not None:
        expected = dict(seconds=r['makespan_s'], metres=r['km']*1000,
                        charge_s=r['home_charge_s'] + r['public_charge_s'],
                        idle_s=r['active_wait_s'] + r['post_finish_s'],
                        charge_count=r['home_charges'] + r['public_charges'], assigned=r['tasks'])
        for k in ('flight_wh', 'service_wh', 'public_charges', 'queue_s', 'delivered_kg'):
            expected[k] = r[k]
        for k in ('events', 'success', 'failure', 'decisions', 'waits'):
            expected[k] = td[k].sum(1).numpy()
        for k, value in expected.items():
            if k in ('metres', 'flight_wh', 'service_wh', 'delivered_kg'):
                check(value, rows[k], 1e-5, 2e-6, k)
            else:
                check(value, rows[k], 0.002, name=k)
        for k in ('seconds', 'metres', 'charge_s', 'idle_s', 'flight_wh', 'service_wh', 'queue_s'):
            r['error_' + k] = np.abs(expected[k] - rows[k])
    return r, u


def difference(x, y):
    """Per matched seed AND case, before averaging: Δ(ab) = Δa mid(b) + mid(a) Δb."""
    delta = {k: x[k] - y[k] for k in x if not k.startswith('error_')}

    def mid(k):
        return (x[k] + y[k]) / 2

    check(delta['tasks'], 0)
    count, length = 0., 0.
    for k in CORE:
        rate = 'direct_' + k + '_mean_km'
        effect = 'length_' + k + '_km'
        sign = -1 if k == 'TT' else 1
        number = mid('tasks') - mid('sorties') if k == 'TT' else mid('sorties')
        count += sign * delta['sorties'] * mid(rate)
        delta[effect] = number * delta[rate]
        length += delta[effect]
        # Physical categories in parallel; all P-adjacent legs stay in a separate bucket.
        delta['physical_count_' + k + '_km'] = delta[k + '_count'] * mid(k + '_mean_km')
        delta['physical_length_' + k + '_km'] = mid(k + '_count') * delta[k + '_mean_km']
        check(delta['physical_count_' + k + '_km'] + delta['physical_length_' + k + '_km'],
              delta[k + '_km'])
    delta['sortie_count_km'] = count
    delta['length_km'] = length
    check(count + length + delta['public_detour_km'], delta['km'])
    check(sum(delta[k + '_km'] for k in CORE) + delta['public_legs_km'], delta['km'])
    delta['distance_wh'] = delta['km'] * mid('flight_wh_per_km')
    delta['intensity_wh'] = mid('km') * delta['flight_wh_per_km']
    check(delta['distance_wh'] + delta['intensity_wh'] + delta['service_wh'], delta['wh'])
    check(delta['mean_finish_s'] + delta['imbalance_s'], delta['makespan_s'])
    check(sum(delta['critical_' + k] for k in TIME), delta['makespan_s'])
    return delta


def average(rows):
    return {k: np.mean([row[k] for row in rows], axis=0) for k in rows[0]}


def comparisons(results):
    """A fixed baseline has one trace per test case, not three independent replicas."""
    groups = {arm: [results[f'{arm}_{s}'] for s in SEEDS] for arm in ('M', 'ME')}
    groups.update({arm: [results[arm]] for arm in ('U4', 'U5', 'U5_equal')})
    labels = ('ME', 'M', 'U4', 'U5', 'U5_equal')
    for j, left in enumerate(labels):
        for right in labels[j+1:]:
            x, y = groups[left], groups[right]
            pairs = [difference(v, y[k % len(y)]) for k, v in enumerate(x)]
            yield left, right, pairs


def paired(pairs, weights):
    delta = average(pairs)
    means = np.column_stack(list(delta.values()))
    if not np.isfinite(means).all():
        raise ValueError('nonfinite contrast')
    lower, upper = np.percentile(weights @ means, [2.5, 97.5], axis=0)
    for j, (key, val) in enumerate(delta.items()):
        row = dict(metric=key, delta=val.mean(), low=lower[j], high=upper[j])
        for k, seed in enumerate(SEEDS):
            row[f'delta_{seed}'] = pairs[k][key].mean() if len(pairs) > 1 else ''
        yield row


def write_rows(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, first.keys())
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def details(ledgers):
    for label, data in ledgers.items():
        for index in np.ndindex(next(iter(data.values())).shape):
            row = dict(label=label, case=index[0])
            if len(index) == 2:
                row['uav'] = index[1]
            row.update({k: v[index] for k, v in data.items()})
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', nargs='?', type=Path, default=ROOT/'run_breakdown_01')
    out = parser.parse_args().out
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = generate(100, 60, 10, seed=2026)
    sha = digest(data)
    results, aircraft = {}, {}
    audit = dict(data_sha256=sha, test_seed=2026, model_seeds=SEEDS, instances=len(data),
                 bootstrap='10000 paired case resamples after seed averaging, percentile 95%, RNG 42',
                 definitions=dict(legs='H home, T task, P public; public_legs sums HP,TP,PP,PT,PH',
                    km='HT + TT + TH + public_legs; or paired sortie_count + length + public_detour',
                    direct='shortcut P geometrically, not necessarily feasible; length effects at midpoint counts',
                    wh='flight + service; paired distance + intensity + service; excludes grid losses',
                    time='unprefixed fleet sums; mean_ per UAV; critical_ last finisher (min ID tie)',
                    active_wait_s='READY WAIT with later dispatch; post_finish excluded from finish',
                    terminal='subset of home_charge after last unload; extension = max finish - max unload',
                    nn='directed task neighbours; excess pp above random assignment at fixed group sizes',
                    intervals='delta = left minus right; descriptive, conditional on saved seeds'), runs={})
    for label, files, actual, actions, rows in sources(ROOT):
        if sha != actual:
            raise ValueError(f'input mismatch: {label}')
        r, u = account(data, actions, rows)
        results[label], aircraft[label] = r, u
        audit['runs'][label] = dict(
            files={str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
            verified_cases=len(actions), verified_planes=u['finish_s'].size,
            max_abs={k[6:]: float(v.max()) for k, v in r.items() if k.startswith('error_')})
        print(label, 'verified', len(actions), 'km/Wh/s', *(round(r[k].mean(), 3)
              for k in ('km', 'wh', 'makespan_s')), flush=True)
    draws = np.random.default_rng(42).integers(0, len(data), (10000, len(data)))
    weights = np.array([np.bincount(row, minlength=len(data)) for row in draws]) / len(data)
    contrasts, effects = [], {}
    for left, right, pairs in comparisons(results):
        for row in paired(pairs, weights):
            contrasts.append(dict(left=left, right=right, **row))
        for idx, pair in enumerate(pairs):
            key = f'{left}-{right}' + (f'_{SEEDS[idx]}' if len(pairs) > 1 else '')
            effects[key] = {k: v for k, v in pair.items() if k not in results['U4'] or k in
                            ('km', 'wh', 'service_wh', 'public_detour_km', 'mean_finish_s',
                             'imbalance_s', 'makespan_s', 'sorties', 'tasks_per_sortie')}
    summary = dict(results)
    for arm in ('ME', 'M'):
        summary[arm] = average([results[f'{arm}_{s}'] for s in SEEDS])
    out.mkdir()
    write_rows(out/'cases.csv', details(results))
    write_rows(out/'aircraft.csv', details(aircraft))
    write_rows(out/'effects.csv', details(effects))
    write_rows(out/'paired.csv', contrasts)
    write_rows(out/'summary.csv', (dict(label=k, **{key: val.mean() for key, val in r.items()})
                                   for k, r in summary.items()))
    # Sparse station categories: do not replace an undefined distance per leg with zero.
    legs = []
    for label, r in summary.items():
        for code in (*CORE, *PUBLIC):
            count, km, wh = (r[code + suffix].mean() for suffix in ('_count', '_km', '_wh'))
            legs.append(dict(label=label, leg=code, count=count, km=km, flight_wh=wh,
                             pooled_km_per_leg=km/count if count else ''))
    write_rows(out/'legs.csv', legs)
    (out/'audit.json').write_text(json.dumps(audit, allow_nan=False, indent=2) + '\n')
    print('BREAKDOWN_COMPLETE', out)


if __name__ == '__main__':
    main()
