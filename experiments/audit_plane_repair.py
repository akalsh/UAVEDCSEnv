"""Revalidate stored paired repairs under the current masks, without new search."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uav_plane_repair import (SEEDS, STAGES, TESTS, digest, generate_plane, source, tours,
                              validate_changes, write)
from uav_planar import replay_planar


def check(job):
    folder, year, seed = job
    torch.set_num_threads(1)
    data = generate_plane(100, seed=year)
    sha, original, _ = source(year, seed)
    assert sha == digest(data)
    plans = {'raw': tours(original)}
    delivery = {}
    for stage, parent, _ in [('I', 'raw', None), *STAGES]:
        with np.load(folder / f'{year}_{seed}_{stage}.npz') as z:
            assert str(z['sha']) == sha
            plan = tours(z['actions'])
            if stage == 'I':
                assert plans['raw'] == plan and not z['raw_wait_s'].any()
            else:
                validate_changes(plans[parent], plan, 6, stage[0])
            plans[stage] = plan
            for capacity, key, clock in [(1,'actions','delivery_s'), (10,'free_actions','free_s')]:
                d = data.clone()
                d['plugs'][:, 1:] = capacity
                assert tours(z[key]) == plan
                rows = replay_planar(d, torch.tensor(z[key], dtype=torch.long))
                for k in ('wh','metres','public_charges'):
                    np.testing.assert_array_equal(z[k], rows[k])
                np.testing.assert_array_equal(z[clock], rows['delivery_s'])
                if capacity == 1:
                    np.testing.assert_array_equal(z['queue_s'], rows['queue_s'])
                    np.testing.assert_array_equal(z['system_s'], rows['system_s'])
            delivery[stage] = z['delivery_s']
    return (year,seed), delivery


def audit(folder):
    jobs = [(folder,y,s) for y in TESTS for s in (0,*SEEDS)]
    with ProcessPoolExecutor(4) as pool:
        values = dict(pool.map(check,jobs))
    table = []
    for y in TESTS:
        # Rebuild the primary contrasts independently from per-side time savings.
        def delta(a, b):
            def gain(s):
                x = values[y,s]
                return x[a] - x[b] if b else x[a]
            return sum(gain(s) for s in SEEDS)/len(SEEDS) - gain(0)
        effects = dict(gap=delta('I',None), station=delta('I','S'), within=delta('S','F'),
                       cross=delta('F','X'), residual=delta('X',None))
        np.testing.assert_allclose(sum(list(effects.values())[1:]), effects['gap'], atol=1e-8, rtol=0)
        print(y, {k: float(v.mean()) for k,v in effects.items()})
        table.extend(dict(year=y, case=i, **{k:v[i] for k,v in effects.items()}) for i in range(100))
    print('REPAIR_AUDIT_COMPLETE', len(jobs) * 100 * (1 + len(STAGES)) * 2)
    return table


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    write(folder / 'paired_cases.csv', audit(folder))
