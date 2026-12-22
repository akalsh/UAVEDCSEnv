"""Frozen planar ME controls. Do not train or select the best of sampled draws."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uav_budget_eval import SEEDS, TESTS, compare, filename, weights, load, digest, build, generate_plane, UAVEDCSEnv
from audit_pilot import routes
from uavedcs import policy


def start(root):
    sys.path.insert(0, str(root / 'src'))
    torch.set_num_threads(1)


@torch.inference_mode()
def probe(args):
    folder, data_seed, seed, step, mode, draw = args
    key = (data_seed, 'main', 'ME', seed, step)
    data = generate_plane(100, seed=data_seed)
    model = build().eval()
    model.load_state_dict(load(weights(Path('run_plane_train_01'), key)), strict=True)
    env = UAVEDCSEnv(outbound=True, objective='delivery_s')
    td = env.reset(data)
    hidden, _ = model.encoder(td)
    _, _, cache = model.decoder.pre_decoder_hook(td, env, hidden)
    choose = policy.choose

    def gated(scores, allowed, sample):
        # Conditional mask already excludes tasks taken earlier in this round.
        # Busy UAVs and those with no legal moves keep their private no-op.
        if mode == 'no_wait':
            allowed = allowed.clone()
            allowed[:, 0] &= ~allowed[:, 1:].any(1)
        return choose(scores, allowed, sample)

    torch.manual_seed(draw)
    rng = torch.Generator().manual_seed(draw + 1000)
    actions = []
    with patch.object(policy, 'choose', gated):
        while not td['done'].all():
            raw, _ = model.decoder(td, cache)
            perm = torch.randperm(10, generator=rng) if mode in ('random_order', 'sample') else None
            obs = td
            if mode == 'escape':
                # No home or pickup physically reachable. Leave the physical
                # state and network inputs intact; constrain only this decision.
                first = td['plugs'].size(1) + 1
                mask = td['action_mask'].clone()
                stuck = (td['load'] > 0) & (td['current_node'] >= first) & mask[..., 2:first].any(2)
                mask[..., 0] &= ~(stuck & ~mask[..., 1] & ~mask[..., first:].any(2))
                obs = td.clone(False).set('action_mask', mask)
            a, _, _ = policy.assign(obs, raw, 'U4', sample=mode == 'sample', permutation=perm)
            actions.append(a)
            td = env.step(td.set('action', a))['next']
    actions = torch.stack(actions, 1).numpy()
    assert td['success'].all() and not td['commitment'].any()
    rows = {k: td[k].sum(1).numpy() for k in ('delivery_s', 'system_s', 'flight_wh', 'service_wh', 'queue_s')}
    rows.update(metres=td['distance'].sum(1).numpy(), sorties=(actions == 1).sum((1,2)))
    rows['wh'] = rows['flight_wh'] + rows['service_wh']
    rows['me'] = .5 * (rows['delivery_s'] / 1200 + rows['wh'] / 650)
    rows['knn5'] = routes(data, actions, rows)
    name = f'{data_seed}_{seed}_{step}_{mode}_{draw}'
    np.savez_compressed(folder / f'{name}.npz', **rows, actions=actions.astype('uint8'), sha=digest(data))
    return data_seed, seed, step, mode, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--escape-only', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    modes = ['escape'] if args.escape_only else ['no_wait', 'random_order', 'sample']
    jobs = [(args.out,c,s,t,m,d) for t in (2000,500) for c in TESTS for m in modes for s in SEEDS
            for d in ([71,72,73,74] if m == 'sample' else [71])]
    results = {}
    with ProcessPoolExecutor(8, initializer=start, initargs=(args.root,)) as pool:
        for c,s,t,m,rows in pool.map(probe,jobs):
            results.setdefault((c,s,t,m), []).append(rows)
    draw = np.random.default_rng(42).integers(100, size=(10000,100))
    table = {}
    for c in TESTS:
        for t in (500,2000):
            for s in SEEDS:
                with np.load(Path('run_eval_plane_01') / filename((c,'main','ME',s,t))) as x:
                    results[c,s,t,'base'] = [dict(delivery_s=x['delivery_s'], wh=x['wh'], me=x['me'],
                         queue_s=x['queue_s'], sorties=(x['actions']==1).sum((1,2)), metres=x['metres'])]
            for m in modes:
                name = f'{c}_{t}_{m}'
                table[name] = {}
                for k in ('delivery_s','wh','me','queue_s','sorties','metres'):
                    x,y = [np.stack([np.mean([r[k].astype(float) for r in results[c,s,t,mode]],0)
                                     for s in SEEDS]) for mode in (m, 'base')]
                    stats = compare(x.mean(0), y.mean(0), draw)
                    stats['by_seed'] = x.mean(1).tolist()
                    table[name][k] = stats
                print(name, {k:round(v['mean'],3) for k,v in table[name].items()}, flush=True)
    (args.out / 'summary.json').write_text(json.dumps(table, indent=2, allow_nan=False))
    print('PLANE_PROBE_COMPLETE',len(jobs)*100)


if __name__ == '__main__':
    main()
