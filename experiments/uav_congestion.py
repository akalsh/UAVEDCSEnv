"""Separate route retiming, terminal charging and reoptimization on the long map."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_stations import simulate
from uav_stations import DATA, digest, dispatch, generate, paired, replay, search, validate


def incidence(mask):
    """Wilson 95% interval for an instance-level incidence, in fractions."""
    n, k, z = len(mask), int(np.count_nonzero(mask)), 1.95996398454
    p = k / n
    centre = (k + z**2 / 2) / (n + z**2)
    half = z * np.sqrt(k * (1 - p) + z**2 / 4) / (n + z**2)
    return dict(n=n, count=k, fraction=p, ci=[max(0., centre - half), min(1., centre + half)])


def planar_pair(left, right, draw):
    """Paired L-R and 100*(mean(L)/mean(R)-1); do not divide by zero queue means."""
    out = {}
    for key in ('delivery_s', 'system_s', 'tail_s', 'queue_s', 'wh', 'me'):
        a, b = (np.asarray(rows[key]) for rows in (left, right))
        delta = a - b
        sampled = delta[draw].mean(1)
        tol = 1e-6 if key == 'me' else .001
        result = dict(mean=delta.mean(), ci=np.percentile(sampled, [2.5, 97.5]).tolist(),
                      wins=int((delta < -tol).sum()), losses=int((delta > tol).sum()),
                      ties=int((np.abs(delta) <= tol).sum()))
        if key not in ('tail_s', 'queue_s'):
            change = 100 * delta.mean() / b.mean()
            result.update(pct=change, pct_ci=np.percentile(100 * sampled / b[draw].mean(1), [2.5, 97.5]).tolist(),
                          loss_ge_5pct=bool(change >= 5), incidence_ge_5pct=incidence(a >= 1.05 * b))
        out[key] = result
    return out


def planar_summary(results, direct):
    """Aggregate all cases except the explicitly conditional Base comparison."""
    summary = dict(n=len(direct), direct=incidence(direct), arms={}, pairs={},
                   ci='95% percentile, 10000 paired case resamples, RNG 42; Wilson for incidence',
                   primary='M_ten_one - M_one_one, delivery_s, loss >=5% of mean one_one')
    draw = np.random.default_rng(42).integers(0, len(direct), (10000, len(direct)))
    for name, rows in results.items():
        valid = direct if name.endswith('_Base') else np.ones(len(direct), dtype=bool)
        if not valid.any():
            continue
        x = {k: np.asarray(v, float)[valid] for k, v in rows.items()}
        summary['arms'][name] = dict(means={k: v.mean() for k, v in x.items()},
                                     queue=incidence(x['queue_s'] > .001),
                                     public=incidence(x['public_charges'] > 0),
                                     terminal_tail=incidence(x['tail_s'] > .001))
    for objective in ('M', 'ME'):
        for lhs, rhs in [('ten_one', 'one_one'), ('ten_one', 'ten_ten'), ('one_one', 'one_ten'),
                         ('one_one', 'ten_ten'), ('one_ten', 'ten_ten')]:
            a, b = objective + '_' + lhs, objective + '_' + rhs
            summary['pairs'][a + '-' + b] = planar_pair(results[a], results[b], draw)
        if direct.any():
            a, b = objective + '_one_one', objective + '_Base'
            x, y = ({k: np.asarray(v, float)[direct] for k, v in results[arm].items()} for arm in (a, b))
            n = int(direct.sum())
            summary['pairs'][a + '-' + b] = planar_pair(x, y, np.random.default_rng(42).integers(0, n, (10000, n)))
    return summary


def measure(data, plans, rows):
    stats = []
    for item, routes in zip(data, plans):
        stats.append(simulate({k: x.double().numpy() for k, x in item.items()}, routes))
    columns = {k: np.array([s[k] for s in stats]) for k in stats[0]}
    for k in columns.keys() & rows.keys():
        np.testing.assert_allclose(columns[k], rows[k], atol=.003, rtol=0)
    print({k: round(x.mean(), 4) for k, x in columns.items()}, 'terminal critical',
          int((columns['tail'] > .001).sum()))
    return columns


@torch.inference_mode()
def main(path, out):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=False)
    record = json.loads(path.with_suffix('.json').read_text())
    data = generate(**DATA)
    data['locs'][:, 4:, 0] *= record['half_width'] / 2000
    assert digest(data) == record['data_sha256'] and record['home'] == 10
    with np.load(path.with_suffix('.npz')) as old:
        limited = [[r[r != 0].tolist() for r in actions.T] for actions in old['CS']]
    free = data.clone()
    free['plugs'][:, 1:] = 10
    with tempfile.TemporaryDirectory(dir=out.resolve()) as tmp:
        binary = Path(tmp) / 'solver'
        subprocess.run(['g++', '-std=c++17', '-O3', '-fopenmp', Path(__file__).with_name('uav_stations.cpp'),
                        '-o', binary], check=True)
        proposals, pred, wall = search(binary, free, [], **record['budget'])
    cols = {}
    arrays = {}
    for name, inputs, plan in [('one_one', data, limited), ('one_ten', free, limited),
                               ('ten_ten', free, proposals[1]), ('ten_one', data, proposals[1])]:
        print(name, end=' ')
        if name == 'ten_ten':
            a, rows = validate(inputs, plan, pred[1], True)
        else:
            a = dispatch(inputs, plan)
            rows = replay(inputs, a)
        if name.startswith('one_'):
            key = 'CS' if name == 'one_one' else 'unlimited'
            np.testing.assert_array_equal(rows['seconds'], record['results'][key]['seconds'])
        cols[name] = measure(inputs, plan, rows)
        arrays[name] = a.numpy().astype(np.uint8)
        arrays.update({name + '_' + k: x for k, x in cols[name].items()})
    for left, right in [('one_ten', 'one_one'), ('ten_ten', 'one_one'), ('ten_one', 'one_one')]:
        print(left, '-', right)
        for key in ('seconds', 'delivery', 'tail', 'queue_s'):
            print(key, paired(cols[left][key] - cols[right][key]))
    np.savez_compressed(out / 'retiming.npz', **arrays)
    print('CONGESTION_COMPLETE', wall)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
