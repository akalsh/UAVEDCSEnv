"""Read-only checks of the frozen UAV runs. Default: NumPy only."""
import argparse
from contextlib import chdir
import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'results/uav'
REPAIR = DATA / 'run_plane_repair_01'
EVAL = DATA / 'run_escape_eval_02'
RUNS = {'old': 'run_guard_control_01', 'escape': 'run_escape_train_02'}
SEEDS = (101, 202, 303)
YEARS = (2026, 2028)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def integrity():
    manifest = (DATA / 'SHA256SUMS').read_text().splitlines()
    for line in manifest:
        digest, name = line.split('  ', 1)
        assert sha(DATA / name) == digest, name
    for seed in SEEDS:
        logs = [(DATA / run / 'main' / f'ME_{seed}.jsonl').read_text().splitlines()
                for run in RUNS.values()]
        assert all(len(log) == 2000 for log in logs)
        for step, pair in enumerate(zip(*logs, strict=True), 1):
            a, b = map(json.loads, pair)
            assert a['step'] == b['step'] == step and not a['escape'] and b['escape']
            assert all(a[k] == b[k] for k in ('label', 'draw', 'data_sha256', 'lr'))
            assert max(a['replay_err'], b['replay_err']) < .001
    print(f'{len(manifest)} files verified; 6000 matched training steps')


def repairs(year):
    times = {}
    for stage in ('I', 'S', 'F', 'X'):
        t = []
        for seed in (0, *SEEDS):
            with np.load(REPAIR / f'{year}_{seed}_{stage}.npz') as z:
                t.append(z['delivery_s'])
                np.testing.assert_allclose(z['free_s'] + z['fifo_s'], t[-1])
                if stage == 'I':
                    np.testing.assert_array_equal(t[-1], z['raw_s'])
        times[stage] = np.mean(t[1:], axis=0) - t[0]
    parts = dict(gap=times['I'], station=times['I'] - times['S'], within=times['S'] - times['F'],
                 cross=times['F'] - times['X'], residual=times['X'])
    cases = [r for r in rows(REPAIR / 'paired_cases.csv') if int(r['year']) == year]
    for k, x in parts.items():
        np.testing.assert_allclose(x, [float(r[k]) for r in cases], rtol=0, atol=1e-8)
    effects = {r['effect']: r for r in rows(REPAIR / 'effects.csv')
               if int(r['year']) == year and r['seed'] == 'avg' and r['metric'] == 'delivery_s'}
    for k in ('station', 'within', 'cross', 'residual'):
        np.testing.assert_allclose(100 * parts[k].mean() / parts['gap'].mean(), float(effects[k]['share']))
    print(year, 'delivery gap (s)', {k: round(float(v.mean()), 2) for k, v in parts.items()})


def contrast(year):
    paired = {r['metric']: r for r in rows(EVAL / 'paired.csv')
              if int(r['cohort']) == year and r['step'] == '2000' and r['decode'] == 'escape'}
    draw = np.random.default_rng(42).integers(100, size=(10000, 100))
    for metric in ('time', 'wh', 'me'):
        means = []
        for label, run in RUNS.items():
            values = []
            for seed in SEEDS:
                with np.load(EVAL / f'{label}_{seed}_2000_{year}_escape_0.npz') as z:
                    assert z['success'].all() and str(z['model_sha']) == sha(DATA / run / 'main' / f'ME_{seed}_2000.pt')
                    values.append(z[metric].astype(float))
            means.append(np.mean(values, axis=0))
        diff = means[1] - means[0]
        lo, hi = np.percentile(diff[draw].mean(1), [2.5, 97.5])
        expected = [float(paired[metric][k]) for k in ('delta', 'lo', 'hi')]
        np.testing.assert_allclose([diff.mean(), lo, hi], expected, atol=1e-9, rtol=0)
        print(year, 'Escape training minus control', metric, f'{diff.mean():.5f} [{lo:.5f}, {hi:.5f}]')


def replay():
    from audit_plane_repair import audit
    with chdir(DATA):
        actual = audit(REPAIR)
    for a, b in zip(actual, rows(REPAIR / 'paired_cases.csv'), strict=True):
        np.testing.assert_allclose(list(a.values()), [float(b[k]) for k in a], atol=1e-8, rtol=0)


def decode(root):
    import torch
    from uav_budget_eval import build, evaluate, generate_plane
    sys.path.insert(0, str(root / 'src'))
    torch.set_num_threads(1)
    model = build().eval()
    with TemporaryDirectory() as tmp:
        for year in YEARS:
            data = generate_plane(100, seed=year)
            for label, run in {'historical': 'run_plane_train_01', **RUNS}.items():
                for seed in SEEDS:
                    model_path = DATA / run / 'main' / f'ME_{seed}_2000.pt'
                    path = Path(tmp) / f'{label}_{seed}_2000_{year}_escape_0.npz'
                    evaluate(data, model, True, model_path, path, escape=True)
                    ref = (DATA / 'run_plane_escape_01' / f'{year}_{seed}_2000_escape_71.npz'
                           if label == 'historical' else EVAL / path.name)
                    with np.load(path) as a, np.load(ref) as b:
                        for k in ('sha', 'actions', 'delivery_s'):
                            np.testing.assert_array_equal(a[k], b[k], err_msg=str(ref))
    print('1800 Escape greedy trajectories reproduced')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routes', action='store_true', help='replay both capacities (requires PyTorch)')
    parser.add_argument('--root', type=Path, help='also decode policies on CPU using ROOT/src/parco')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O: checks require assertions')
    integrity()
    for year in YEARS:
        repairs(year)
        contrast(year)
    sys.path.insert(0, str(ROOT / 'experiments'))
    if args.routes:
        replay()
    if args.root:
        decode(args.root.resolve())
