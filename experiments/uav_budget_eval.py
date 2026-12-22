"""CPU audit and greedy evaluation of newly closed budget checkpoints, including holdout."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_pilot import routes
from uav_pilot import build, digest, generate, simulate, metrics, UAVEDCSEnv
from uavedcs import generate_plane
from uavedcs.envs.events import CHARGING, UNLOADING
from uav_budget import load, PILOT, MODELS, STATES, BATCH, draw_seed

SEEDS = (101, 202, 303)
TESTS = (2026, 2028)


def jobs(plane):
    for cohort in TESTS:
        yield cohort, 'main', 'U4', 0, 0
        arms = ('ME',) if plane else ('M', 'ME')
        for arm in arms:
            for seed in SEEDS:
                for branch in (('main',) if plane else ('main', 'low')):
                    for step in MODELS:
                        if branch == 'low' and step > 100:
                            continue
                        if (plane or cohort == 2028) and step not in STATES:
                            continue
                        yield cohort, branch, arm, seed, step


def filename(key):
    cohort, branch, arm, seed, step = key
    return f'{cohort}_{branch}_{arm}_{seed}_{step}.npz'


def weights(run, key):
    _, branch, arm, seed, step = key
    return PILOT if not step else run / branch / f'{arm}_{seed}_{step}.pt'


def check_clocks(env, data, actions, expected):
    # Replay physical actions without policy state: a reservation is not a claim.
    td = env.reset(data)
    last = torch.zeros_like(td['clock'])
    charged = torch.zeros_like(last)
    for a in actions.unbind(1):
        before = td
        td = env.step(td.set('action', a))['next']
        event = (before['due'] == td['clock']) & ~before['done']
        drop = event & (before['state'] == UNLOADING) & (before['load'] > 0)
        done = event & (before['state'] == CHARGING)
        last = torch.where(drop.any(1, keepdim=True), td['clock'], last)
        charged = torch.where(done.any(1, keepdim=True), td['clock'], charged)
    for field in ('clock', 'failure', 'success', 'completed', 'queue_s', 'battery', 'delivered'):
        torch.testing.assert_close(td[field], expected[field])
    torch.testing.assert_close(last, expected['delivery_s'])
    torch.testing.assert_close(charged, expected['last_charge_s'])
    torch.testing.assert_close(expected['system_s'], td['clock'])
    return td


@torch.inference_mode()
def evaluate(data, model, plane, checkpoint, dest, *, escape=False, sample_seed=None):
    model.load_state_dict(load(checkpoint), strict=True)
    env = UAVEDCSEnv(outbound=plane, objective='delivery_s' if plane else 'system_s')
    acts = []
    if sample_seed is not None:
        torch.manual_seed(sample_seed)
    end, _, _ = simulate(env, data, 'U4', model=model, trace=acts,
                         training=sample_seed is not None, escape=escape)
    actions = torch.stack(acts, 1)
    td = check_clocks(UAVEDCSEnv(), data, actions, end)
    record = {k: v.numpy() for k, v in metrics(end).items()}
    for k in ('delivery_s', 'last_charge_s', 'system_s', 'tail_s'):
        record[k] = end[k][:, 0].numpy()
    record['wh'] = record['flight_wh'] + record['service_wh']
    record['time'] = record['delivery_s'] if plane else record['system_s']
    record['me'] = .5 * (record['time'] / 1200 + record['wh'] / 650)
    success = td['success'].flatten()
    if success.all():
        assert (td['pickups'] == 60).all() and td['completed'].all()
        if plane:
            assert not end['commitment'].any()
        torch.testing.assert_close(td['delivered'].sum(1), data['demand'].sum(1))
        record['knn5'] = routes(data, actions.numpy(), record)
    with dest.open('xb') as f:
        np.savez_compressed(f, **record, actions=actions.numpy().astype(np.uint8), sha=digest(data),
                            model_sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    print(time.strftime('%T'), dest.stem, int(success.sum()),
          *[round(float(record[k].mean()), 4) for k in ('time', 'wh', 'me')], flush=True)
    if not success.all():
        raise RuntimeError(f'Unsatisfied tasks: {dest} {td["failure"].flatten().bincount()}')


def reference(plane, cohort, arm, data, station_run):
    if plane:
        path = station_run / f'{cohort}.json'
        record = json.loads(path.read_text())
        x = record['results'][f'{arm}_one_one']
        t = np.array(x['delivery_s'])
    else:
        root = Path('run_uav_search_01' if cohort == 2026 else 'run_search_2028')
        label = 'U5' if arm == 'M' else 'U5_equal'
        record = json.loads((root / f'{label}_0_p1.json').read_text())
        x = record['instances']
        t = np.array(x['seconds'])
    assert record['data_sha256'] == digest(data)
    wh = np.array(x['wh'])
    return dict(time=t, wh=wh, me=.5 * (t / 1200 + wh / 650))


def compare(x, y, draw):
    d = x - y
    lo, hi = np.percentile(d[draw].mean(1), [2.5, 97.5])
    return dict(mean=x.mean(), ref=y.mean(), delta=d.mean(), ci_lo=lo, ci_hi=hi,
                pct=100 * d.mean() / y.mean(), wins=int((d < 0).sum()))


def write_table(file, rows):
    with file.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(out, plane, datasets, station_run):
    draw = np.random.default_rng(42).integers(100, size=(10000, 100))
    fields = ('time', 'wh', 'me', 'delivery_s', 'system_s', 'tail_s', 'knn5', 'metres',
              'public_charges', 'charge_count', 'queue_s')
    rows, grouped, paired = [], {}, []
    for key in jobs(plane):
        cohort, branch, arm, seed, step = key
        with np.load(out / filename(key)) as x:
            assert x['success'].all() and x['sha'] == digest(datasets[cohort])
            row = dict(cohort=cohort, branch=branch, arm=arm, seed=seed, step=step)
            row.update({k: x[k].mean() for k in fields})
            grouped.setdefault((cohort, branch, arm, step), []).append({k: x[k] for k in fields})
            rows.append(row)
    write_table(out / 'per_seed.csv', rows)
    means = {}
    for k, group in grouped.items():
        assert len(group) == (1 if k[2] == 'U4' else 3)
        means[k] = {metric: np.mean([r[metric] for r in group], axis=0) for metric in fields}
    write_table(out / 'means.csv', [dict(cohort=c, branch=b, arm=a, step=s,
                **{k: v.mean() for k, v in r.items()}) for (c,b,a,s), r in means.items()])
    for (c, branch, arm, step), x in means.items():
        if arm == 'U4':
            continue
        refs = {'U4': means[c, 'main', 'U4', 0]}
        if branch == 'low':
            refs['main'] = means[c, 'main', arm, step]
        if step >= 500:
            refs['U5'] = reference(plane, c, arm, datasets[c], station_run)
        if step > 500:
            refs['500'] = means[c, 'main', arm, 500]
        for name, y in refs.items():
            for k in ('time', 'wh', 'me'):
                r = dict(cohort=c, branch=branch, arm=arm, step=step, metric=k, comparator=name)
                r.update(compare(x[k], y[k], draw))
                r['closed_pct'] = ''
                if name == 'U5' and step > 500:
                    gap = (refs['500'][k] - y[k]).mean()
                    if gap > 0:
                        r['closed_pct'] = 100 * (1 - r['delta'] / gap)
                paired.append(r)
    write_table(out / 'paired.csv', paired)


def audit_log(run, plane):
    gen = generate_plane if plane else generate
    checks, peak_err = 0, 0.
    for seed in SEEDS:
        draws = [digest(gen(BATCH, 60, 10, seed=draw_seed(seed, i))) for i in range(1, 2001)]
        for arm in (['ME'] if plane else ['M', 'ME']):
            name = f'{arm}_{seed}'
            for branch in (['main'] if plane else ['main', 'low']):
                files = [run / branch / f'{name}.jsonl']
                if not plane and branch == 'main':
                    files.append(run / branch / f'{name}_continue.jsonl')
                logs = [json.loads(line) for f in files for line in f.read_text().splitlines()]
                count = 2000 if branch == 'main' else 100
                assert len(logs) == count
                for i, row in enumerate(logs, 1):
                    assert row['step'] == i and row['data_sha256'] == draws[i-1]
                    assert row['replay_err'] < .001 and np.isfinite([row[k] for k in ('loss', 'grad', 'seconds', 'energy')]).all()
                    assert i <= 500 or row['lr'] == 1e-5
                    peak_err = max(peak_err, row['replay_err'])
                    checks += 1
            for step in STATES:
                state = load(run / 'states' / f'{name}_{step}.pt')
                assert state['step'] == step and state['seed'] == seed and state['arm'] == arm
                assert all(int(v['step']) == step for v in state['optimizer']['state'].values())
                model = load(run / 'main' / f'{name}_{step}.pt')
                assert all(torch.equal(v, state['model'][k]) and torch.isfinite(v).all() for k,v in model.items())
    print('LOG_AUDIT', checks, 'peak replay error', peak_err)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--plane', action='store_true')
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--stations', type=Path, default=Path('run_planar_01'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    sys.path.insert(0, str(args.root / 'src'))
    args.out.mkdir(exist_ok=False)
    model = build().eval()
    gen = generate_plane if args.plane else generate
    datasets = {seed: gen(100, 60, 10, seed) for seed in TESTS}
    pending = list(jobs(args.plane))
    while pending:
        for key in pending.copy():
            path = weights(args.run, key)
            if path.exists():
                evaluate(datasets[key[0]], model, args.plane, path, args.out / filename(key))
                pending.remove(key)
        if pending:
            flag = args.run.with_suffix('.exit')
            if not args.watch or flag.exists():
                # Training may have finished during this pass.
                if not all(weights(args.run, k).exists() for k in pending):
                    raise RuntimeError(f'Missing checkpoints: {pending}')
            time.sleep(10)
    if args.watch:
        while not args.run.with_suffix('.exit').exists():
            time.sleep(5)
        assert args.run.with_suffix('.exit').read_text().strip() == '0'
    audit_log(args.run, args.plane)
    summarize(args.out, args.plane, datasets, args.stations)
    print('BUDGET_EVAL_COMPLETE', args.run)


if __name__ == '__main__':
    main()
