"""Check if longer within-owner search can explain the X branch's advantage.

From exactly the same F incumbent as X, give F three times the iterations
per restart. Report actual solver seconds rather than assuming matched time.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uav_plane_repair import (SEEDS, TESTS, compile_planar, digest, generate_plane, measure,
                              search, tours, validate_changes, write)


def run(binary, folder, out, year, seed, budget):
    data = generate_plane(100, seed=year)
    sha = digest(data)
    inputs = {}
    for mode in ('I', 'F', 'X'):
        with np.load(folder / f'{year}_{seed}_{mode}.npz') as z:
            assert sha == str(z['sha'])
            inputs[mode] = dict(z)
    start = tours(inputs['F']['actions'])
    plans, scores, seconds = search(binary, data, [start], starts=budget['starts'],
                                    steps=3*budget['steps'], threads=budget['threads'],
                                    seed=int(inputs['X']['search_seed']), planar='ME', repair='F')
    validate_changes(start, plans[1], 6, 'F')
    a, b, rows = measure(data, plans[1], scores[1][:,:7])
    assert (rows['me'] <= inputs['F']['me'] + 5e-6).all()
    wall = float(inputs['X']['elapsed'])
    print(year, seed, 'F3/X seconds', round(seconds, 3), round(wall, 3),
          'delivery', rows['delivery_s'].mean(), 'ME', rows['me'].mean(), flush=True)
    with (out / f'{year}_{seed}_F3.npz').open('xb') as f:
        np.savez_compressed(f, actions=a, free_actions=b, **rows, sha=sha, valid=scores[1][:,7],
                            elapsed=seconds, x_elapsed=wall, attempts=3*budget['starts']*budget['steps'])
    return np.stack([v['delivery_s'] for v in (inputs['I'], inputs['F'], rows, inputs['X'])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    torch.set_num_threads(1)
    budget = json.loads((args.folder/'config.json').read_text())
    draw = np.random.default_rng(42).integers(100, size=(10000,100))
    report = []
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        binary = compile_planar(tmp)
        for year in TESTS:
            t = [run(binary,args.folder,args.out,year,s,budget) for s in (0,*SEEDS)]
            base, fixed, longer, cross = np.mean(t[1:],axis=0) - t[0]
            for label, diff in [('extra_fixed',fixed-longer), ('cross_vs_longer',longer-cross)]:
                sampled = diff[draw].mean(1)
                lo,hi = np.percentile(sampled,[2.5,97.5])
                pl,ph = np.percentile(100*sampled/base[draw].mean(1),[2.5,97.5])
                report.append(dict(year=year, effect=label, delta=diff.mean(), lo=lo, hi=hi,
                                   share=100*diff.mean()/base.mean(), pct_lo=pl,pct_hi=ph, wins=int((diff>0).sum())))
    write(args.out/'contrast.csv', report)
    print('REPAIR_BUDGET_COMPLETE')


if __name__ == '__main__':
    main()
