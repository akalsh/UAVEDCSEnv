"""Independent chronological FIFO audit of immediate dispatch and deletion counterfactuals."""

import heapq
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uav_stations import DATA, digest, direct_margin, generate, paired


def simulate(data, routes):
    # Service/unload completion and public arrival are phase 0; all dispatches
    # are phase 1. Thus a simultaneous final claim does not suppress a recharge.
    m = len(routes)
    schedule = [(0., 1, i, 0) for i in range(m)]
    plugs = [[0.] * int(n) for n in data['plugs']]
    load, spent = np.zeros(m), np.zeros(m)
    claimed = set()
    first = len(plugs) + 1
    queue = np.zeros(len(plugs))
    charges = np.zeros(len(plugs), dtype=int)
    energy = charge_s = delivery = last_charge = 0.
    terminal = 0
    while schedule:
        t, phase, i, j = heapq.heappop(schedule)
        route = routes[i]
        node = route[j - 1] if j else 1
        if phase == 0:
            if node >= first:
                load[i] += data['demand'][node - first]
                assert load[i] <= data['payload_max'][i] + 1e-5
            elif node == 1:
                if load[i] > 0:
                    delivery = max(delivery, t)
                load[i] = 0
            if node < first and (node != 1 or len(claimed) < len(data['demand'])):
                terminal += int(node == 1 and j == len(route))
                site = node - 1
                available = heapq.heappop(plugs[site])
                wait = max(0., available - t)
                duration = spent[i] * 3600 / (.9 * data['watts'][site])
                t += wait + duration
                last_charge = max(last_charge, t)
                heapq.heappush(plugs[site], t)
                queue[site] += wait
                charges[site] += 1
                charge_s += duration
                spent[i] = 0
            heapq.heappush(schedule, (t, 1, i, j))
        elif j < len(route):
            x = route[j]
            assert node != x
            speed = data['speed'][i]
            flight = math.dist(data['locs'][node], data['locs'][x]) / speed
            service = 0.
            if x >= first:
                assert x not in claimed
                claimed.add(x)
                service = data['service'][x - first]
            power = 80 + 28 * (data['empty'][i] + load[i])**1.5
            wh = ((power + .04 * speed**3) * flight + power * service) / 3600
            energy += wh
            spent[i] += wh
            if spent[i] > data['battery_max'][i] - data['reserve'][i] + 1e-4:
                return None
            heapq.heappush(schedule, (t + flight + service + 15 * (x == 1), 0, i, j + 1))
        else:
            assert node == 1 and not load[i]
    assert len(claimed) == len(data['demand'])
    stats = dict(seconds=t, delivery=delivery, terminal=terminal, tail=t-delivery,
                 wh=energy, queue_s=queue.sum(), public_queue_pred_s=queue[1:].sum(),
                 charge_count=charges.sum(), public_charges=charges[1:].sum(), charge_s=charge_s)
    if first == 6:
        stats.update(delivery_s=delivery, last_charge_s=last_charge, system_s=t, tail_s=t-delivery)
    return stats


def audit(path):
    record = json.loads(path.read_text())
    data = generate(**DATA)[:len(record['direct_margin_wh'])].clone()
    data['locs'][:, 4:, 0] *= record['half_width'] / 2000
    data['plugs'][:, 0] = record['home']
    assert digest(data) == record['data_sha256']
    np.testing.assert_array_equal(direct_margin(data), record['direct_margin_wh'])
    rm = []
    with np.load(path.with_suffix('.npz')) as traces:
        for arm, rows in record['results'].items():
            inputs = {k: x.double().numpy() for k, x in data.items()}
            if arm == 'unlimited':
                inputs['plugs'][:, 1:] = 10
            actual, outbound = [], []
            for i, actions in enumerate(traces[arm]):
                item = {k: x[i] for k, x in inputs.items()}
                routes = [r[r != 0].tolist() for r in actions.T]
                # These legal outbound stops are excluded by the pilot's candidate_mask.
                outbound.append(sum(u == 1 and v in (2, 3) for r in routes for u, v in zip([1]+r, r)))
                stats = simulate(item, routes)
                assert stats is not None
                actual.append(stats)
                if arm == 'CS' and stats['public_charges']:
                    direct = [[x for x in r if x not in (2, 3)] for r in routes]
                    no_stops = simulate(item, direct)
                    rm.append(np.nan if no_stops is None else no_stops['seconds'] - stats['seconds'])
            for key in actual[0]:
                if key in rows:
                    np.testing.assert_allclose([x[key] for x in actual], rows[key], atol=.003, rtol=0,
                                               err_msg=f'{path.stem} {arm} {key}')
            print(path.stem, arm, 'verified', len(actual), 'queue incidence',
                  sum(x['queue_s'] > 0 for x in actual), 'public queue incidence',
                  sum(x['public_queue_pred_s'] > 0 for x in actual), 'home-to-public cases',
                  np.count_nonzero(outbound), 'moves', sum(outbound))
    finite = np.array(rm)[np.isfinite(rm)]
    print('deletion infeasible', len(rm) - len(finite), '/', len(rm), 'others delta s',
          paired(finite) if finite.size else None)
    if 'Base' in record['results']:
        cs, base = (record['results'][k] for k in ('CS', 'Base'))
        d = np.subtract(cs['seconds'], base['seconds'])
        mask = np.array(cs['public_charges']) > 0
        print('all', paired(d), 'mean contributions (users, nonusers)',
              (d * mask).mean(), (d * ~mask).mean(), 'mean energy change',
              np.mean(np.subtract(cs['wh'], base['wh'])))


if __name__ == '__main__':
    torch.set_num_threads(1)
    paths = sorted(Path(sys.argv[1]).glob('x*_h*.json'))
    assert paths
    for path in paths:
        audit(path)
    print('STATION_AUDIT_COMPLETE', len(paths))
