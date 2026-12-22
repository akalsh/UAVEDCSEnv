"""Matched training contrast, raw greedy control, and four draws (not best-of).

Run with CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -I experiments/uav_escape_eval.py
ROOT run_escape_train_02 run_escape_eval_02 --control run_guard_control_01.
Use --watch to evaluate as weights arrive. The default control is the historical run.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uav_budget_eval as ev
from uav_breakdown import replay

OLD = Path('run_plane_train_01')
METRICS = ('time', 'me', 'wh', 'queue_s', 'metres', 'public_charges', 'knn5',
           'sorties', 'singletons', 'active_wait_s', 'critical_wait_s', 'forced')


def start(root):
    sys.path.insert(0, str(root / 'src'))
    torch.set_num_threads(1)


def jobs():
    for train in ('old', 'escape'):
        for seed in ev.SEEDS:
            for step in (500, 2000):
                for cohort in ev.TESTS:
                    for decode in ('raw', 'escape', 'sample'):
                        if step == 500 and decode == 'sample':
                            continue
                        for draw in (range(71,75) if decode == 'sample' else [0]):
                            yield train, seed, step, cohort, decode, draw


def checkpoint(args, key):
    train, seed, step, cohort, _, _ = key
    return ev.weights(args.control if train == 'old' else args.run, (cohort, 'main', 'ME', seed, step))


def evaluate(params):
    key, path, folder = params
    train, seed, step, cohort, decode, draw = key
    data = ev.generate_plane(100, seed=cohort)
    dest = folder / ('_'.join(map(str, key)) + '.npz')
    if not dest.exists():
        ev.evaluate(data, ev.build().eval(), True, path, dest,
                    escape=decode != 'raw', sample_seed=draw or None)
    with np.load(dest) as z:
        assert z['success'].all() and str(z['sha']) == ev.digest(data)
        assert str(z['model_sha']) == hashlib.sha256(path.read_bytes()).hexdigest()
        actions = z['actions']
        rows = {k: z[k].astype(float) for k in METRICS if k in z}
    if train == 'old' and path.parent.parent.resolve() == OLD.resolve() and not draw:
        ref = (Path('run_plane_escape_01') / f'{cohort}_{seed}_{step}_escape_71.npz'
               if decode == 'escape' else Path('run_eval_plane_01') / f'{cohort}_main_ME_{seed}_{step}.npz')
        with np.load(ref) as z:
            np.testing.assert_array_equal(actions, z['actions'])
            np.testing.assert_array_equal(rows['time'], z['delivery_s'])
    _, u = replay(data, actions)
    np.testing.assert_allclose(rows['time'], u['last_unload_s'].max(1), rtol=0, atol=1e-8)
    rows['active_wait_s'] = u['active_wait_s'].sum(1)
    rows['critical_wait_s'] = u['active_wait_s'][np.arange(len(data)), u['last_unload_s'].argmax(1)]
    rows['sorties'] = (actions == 1).sum((1,2))
    first = data['plugs'].size(1) + 1
    tasks = (actions >= first).cumsum(1)
    last_home = np.maximum.accumulate(tasks * (actions == 1), axis=1)
    rows['singletons'] = (np.diff(last_home, axis=1, prepend=0) == 1).sum((1,2))
    return key, rows


def audit(run, control):
    for p in (control, run):
        ev.audit_log(p, True)
    for seed in ev.SEEDS:
        name = f'ME_{seed}'
        old, new = [[json.loads(x) for x in (p / 'main' / f'{name}.jsonl').read_text().splitlines()]
                    for p in (control, run)]
        for a, b in zip(old, new, strict=True):
            assert all(a[k] == b[k] for k in ('label','draw','step','data_sha256','lr'))
            assert not a.get('escape', False) and b['escape']
        for p in (control, run):
            for step in range(100, 2001, 100):
                state = ev.load(p / 'states' / f'{name}_{step}.pt')
                assert state.get('escape', False) == (p == run)
                assert state['scenario'] == 'plane' and state['seed'] == seed
                assert state['step'] == step and state['scheduler']['last_epoch'] == min(500, step)
                assert all(torch.isfinite(t).all() for t in state['model'].values())
                for v in state['optimizer']['state'].values():
                    assert int(v['step']) == step and all(torch.isfinite(v[k]).all() for k in ('exp_avg','exp_avg_sq'))
        for arm, logs in [('old', old), ('escape', new)]:
            print('TRAIN_LAST100', seed, arm, {k: np.mean([x[k] for x in logs[-100:]]).item()
                                                for k in ('delivery_s','energy','queue_s')})


def report(folder, records):
    means, paired = [], []
    draw = np.random.default_rng(42).integers(100, size=(10000,100))
    grouped = {}
    for (train, seed, step, cohort, decode, _), rows in records.items():
        grouped.setdefault((cohort, step, decode, train, seed), []).append(rows)
    for cohort, step, decode in sorted({k[:3] for k in grouped}):
        for metric in METRICS:
            y, x = [np.stack([np.mean([r[metric] for r in grouped[cohort,step,decode,t,s]], 0)
                              for s in ev.SEEDS]) for t in ('old','escape')]
            meta = dict(cohort=cohort, step=step, decode=decode, metric=metric)
            for s, a, b in zip(ev.SEEDS, x, y):
                means.append(dict(**meta, seed=s, old=b.mean(), new=a.mean(), delta=(a-b).mean()))
            a,b = x.mean(0), y.mean(0)
            diff = a-b
            lo,hi = np.percentile(diff[draw].mean(1), [2.5,97.5])
            pct = 100*diff.mean()/b.mean() if b.mean() > 1e-8 else None
            paired.append(dict(**meta, old=b.mean(), new=a.mean(), delta=diff.mean(), lo=lo, hi=hi,
                               pct=pct, wins=int((diff < -1e-6).sum()), losses=int((diff > 1e-6).sum())))
            if metric in ('time','me','wh'):
                print(cohort, step, decode, metric, *(round(v,4) for v in [b.mean(),a.mean(),pct,lo,hi]))
    ev.write_table(folder / 'per_seed.csv', means)
    ev.write_table(folder / 'paired.csv', paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'run', 'out'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--control', type=Path, default=OLD)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=args.resume)
    torch.set_num_threads(1)
    records = {}
    pending = list(jobs())
    with ProcessPoolExecutor(6, initializer=start, initargs=(args.root,), mp_context=mp.get_context('spawn')) as pool:
        while pending:
            ready = [k for k in pending if checkpoint(args, k).is_file()]
            if not ready:
                for k in pending:
                    path = checkpoint(args, k)
                    if not args.watch or path.parent.parent.with_suffix('.exit').exists():
                        raise FileNotFoundError(path)
                time.sleep(10)
                continue
            for key, rows in pool.map(evaluate, [(k,checkpoint(args,k),args.out) for k in ready]):
                records[key] = rows
                pending.remove(key)
    audit(args.run, args.control)
    report(args.out, records)
    print('ESCAPE_EVAL_COMPLETE', len(records)*100)


if __name__ == '__main__':
    main()
