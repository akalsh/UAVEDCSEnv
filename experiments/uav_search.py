"""U5 CPU search. Run with python -I experiments/uav_search.py run_uav_search_01.

One search produces both U5 (makespan, then Wh) and U5_equal (seconds/1200
+ Wh/650). Each start builds ordered task lists, then anneals their assignments
and order, re-optimizing where to return home after each change. No public stops
or deliberate delays are considered. Only simulator-replayed results are saved.
"""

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
from uav_pilot import READY, UAVEDCSEnv, digest, generate, metrics
from audit_pilot import routes as audit_routes


DATA = dict(batch=100, n=60, m=10, seed=2026, plugs=1, battery_scale=1.0)
NAMES = ('U5', 'U5_equal')


def compile_solver(folder):
    binary = Path(folder).resolve() / 'uav_search'
    source = Path(__file__).resolve().with_suffix('.cpp')
    subprocess.run(
        ['g++', '-std=c++17', '-O3', '-fopenmp', source, '-o', binary], check=True
    )
    return binary


def search(binary, data, starts, steps, threads):
    """Serialize inputs once. Workers return plans in arbitrary instance order."""
    batch, n = data['demand'].shape
    if n != 60 or data['speed'].shape != (batch, 10) or not (data['plugs'][:, 0] == 10).all():
        raise ValueError('U5 requires 60 tasks, 10 UAVs and dedicated home plugs')
    if min(starts, steps, threads) <= 0 or threads > 8:
        raise ValueError('positive starts, steps and 1-8 CPU threads required')
    distances = UAVEDCSEnv().reset(data)['distances']
    fleet = torch.stack([data[k] for k in ('speed', 'empty', 'payload_max', 'battery_max', 'reserve')], -1)
    tasks = torch.stack([data['demand'], data['service']], -1)
    buf = io.StringIO()
    print(batch, starts, steps, threads, file=buf)
    arrays = [distances.flatten(1), tasks.flatten(1), fleet.flatten(1), data['watts'][:, :1]]
    np.savetxt(buf, torch.cat(arrays, 1).numpy(), fmt='%.12g')
    begin = time.perf_counter()
    result = subprocess.run([binary], input=buf.getvalue(), stdout=subprocess.PIPE, text=True, check=True)
    lines = iter(result.stdout.splitlines())
    proposals = [[None] * batch for _ in NAMES]
    predictions = torch.empty(2, batch, 2, dtype=torch.float64)
    initial, accepted = [0.] * batch, [0] * batch
    for _ in range(batch):
        key, seconds, count = next(lines).split()
        i = int(key)
        initial[i], accepted[i] = float(seconds), int(count)
        for k in range(2):
            predictions[k, i] = torch.tensor(list(map(float, next(lines).split())), dtype=torch.float64)
            proposals[k][i] = [list(map(int, next(lines).split())) for _ in range(10)]
    stats = dict(search_s=time.perf_counter() - begin, best_constructive_seconds=initial, accepted=accepted)
    return proposals, predictions, stats


def check_step(env, td, action):
    live = ~td['done'][:, 0]
    if action[~live].any():
        raise ValueError('non-WAIT padding')
    stalled = live & (action == 0).all(1) & ~td['due'].isfinite().any(1)
    if stalled.any():
        raise ValueError('all WAIT with no pending event')
    td = env.step(td.set('action', action))['next']
    if td['failure'].any():
        bad = td['failure'][:, 0].nonzero().flatten()
        raise ValueError(f'infeasible dispatch for rows {bad.tolist()}: {td["failure"][bad].tolist()}')
    return td


def dispatch(data, proposals):
    """Only advance the corresponding route cursor on a real READY dispatch."""
    length = max(len(r) for plan in proposals for r in plan)
    seq = torch.zeros(len(proposals), 10, length + 1, dtype=torch.long)
    for i, plan in enumerate(proposals):
        for j, r in enumerate(plan):
            seq[i, j, :len(r)] = torch.tensor(r, dtype=torch.long)
    env = UAVEDCSEnv()
    td = env.reset(data)
    cursor = torch.zeros_like(td['state'])
    actions = []
    while not td['done'].all():
        ready = (td['state'] == READY) & ~td['done']
        action = seq.gather(2, cursor.unsqueeze(2)).squeeze(2).masked_fill(~ready, 0)
        td = check_step(env, td, action)
        cursor += (action != 0).long()
        actions.append(action)
    if not torch.equal(cursor, (seq != 0).sum(2)):
        raise ValueError('unused route suffix')
    return torch.stack(actions, 1)


def replay(data, actions):
    env = UAVEDCSEnv()
    td = env.reset(data)
    rounds = torch.zeros_like(td['events'][:, 0])
    for action in actions.unbind(1):
        rounds += ((td['state'] == READY) & ~td['done']).any(1).long()
        td = check_step(env, td, action)
    if not (td['success'].all() and td['completed'].all() and (td['pickups'] == 60).all()):
        raise ValueError('incomplete route')
    torch.testing.assert_close(td['delivered'].sum(1), data['demand'].sum(1))
    td['rounds'], td['forced'] = rounds, torch.zeros_like(rounds)
    rows = {k: v.tolist() for k, v in metrics(td).items()}
    audit_routes(data, actions.numpy(), rows)
    rows['wh'] = [a + b for a, b in zip(rows['flight_wh'], rows['service_wh'])]
    rows['equal_score'] = [s/1200 + wh/650 for s, wh in zip(rows['seconds'], rows['wh'])]
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--starts', type=int, default=24)
    parser.add_argument('--steps', type=int, default=350000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.run.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory(dir=args.run.resolve()) as tmp:
        binary = compile_solver(tmp)
        data = generate(**DATA)
        sha = digest(data)
        budget = dict(starts=args.starts, steps=args.steps, threads=args.threads)
        print('U5_SEARCH', DATA, sha, budget, flush=True)
        start = time.perf_counter()
        proposals, predictions, stats = search(binary, data, **budget)
    print('U5_VALIDATE', stats['search_s'], flush=True)
    outputs = []
    for name, candidates, predicted in zip(NAMES, proposals, predictions):
        actions = dispatch(data, candidates)
        rows = replay(data, actions)
        # Reject model/simulator disagreements, including unexpected final recharges.
        actual = torch.tensor([rows['seconds'], rows['wh']], dtype=torch.float64).T
        torch.testing.assert_close(actual, predicted, rtol=0, atol=0.002)
        outputs.append((name, actions, rows))
    elapsed = time.perf_counter() - start
    for name, actions, rows in outputs:
        summary = {k: round(sum(v)/len(v), 6) for k, v in rows.items()}
        record = dict(arm=name, step=0, plugs=1, data_sha256=sha, batch_forwards=0,
                      wall_s=elapsed, means=summary, instances=rows, data=DATA,
                      budget=budget, search=stats)
        path = args.run / f'{name}_0_p1'
        torch.save(actions, path.with_suffix('.pt'))
        with path.with_suffix('.json').open('x') as out:
            json.dump(record, out, allow_nan=False)
        print(name, list(actions.shape), summary, flush=True)
    print('U5_COMPLETE', elapsed, flush=True)


if __name__ == '__main__':
    main()
