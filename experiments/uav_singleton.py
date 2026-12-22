"""Frozen intervention: replace an avoidable single-pickup home action, nothing else."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_pilot import routes
from uav_budget_eval import compare, check_clocks
from uav_pilot import generate, UAVEDCSEnv, digest, build, assign, metrics, READY
from uavedcs.policy import HOME, neural_scores


def intervene(td, raw, a, picked):
    # Never steal a task selected by a different UAV in this round. No change to
    # safety masks or logits. Break ties between simultaneous returners by ID.
    first = td['plugs'].size(1) + 1
    candidates = (a == HOME) & (picked == 1)
    if not candidates.any():
        return a
    taken = torch.zeros_like(td['action_mask'][:, 0]).scatter_(1, a, True)
    scores = neural_scores(td, raw)
    moves = a.clone()
    for j in range(a.shape[1]):
        ok = td['action_mask'][:, j, first:] & ~taken[:, first:]
        task = scores[:, j, first:].masked_fill(~ok, -torch.inf).argmax(1) + first
        moves[:, j] = torch.where(candidates[:, j] & ok.any(1), task, a[:, j])
        taken.scatter_(1, moves[:, j:j+1], True)
    return moves


@torch.inference_mode()
def run(data, model, label, out):
    env = UAVEDCSEnv()
    td = env.reset(data)
    hidden, _ = model.encoder(td)
    _, _, cache = model.decoder.pre_decoder_hook(td, env, hidden)
    n = torch.zeros_like(td['state'])
    single = torch.zeros(len(td), dtype=torch.long)
    edits = torch.zeros_like(single)
    trace = []
    td['forced'] = torch.zeros_like(single)
    td['rounds'] = torch.zeros_like(single)
    while not td['done'].all():
        raw, _ = model.decoder(td, cache)
        a, _, fix = assign(td, raw, 'U4')
        moves = intervene(td, raw, a, n)
        edits += (moves != a).sum(1)
        single += ((moves == HOME) & (n == 1)).sum(1)
        n = (n + (moves >= 4)).masked_fill(moves == HOME, 0)
        trace.append(moves)
        td['forced'] += fix
        td['rounds'] += ((td['state'] == READY) & ~td['done']).any(1)
        td = env.step(td.set('action', moves))['next']
    assert td['success'].all()
    actions = torch.stack(trace, 1)
    check_clocks(env, data, actions, td)
    rows = {k: v.numpy() for k,v in metrics(td).items()}
    rows['knn5'] = routes(data, actions.numpy(), rows)
    rows['wh'] = rows['flight_wh'] + rows['service_wh']
    rows['single'] = single.numpy()
    rows['edits'] = edits.numpy()
    np.savez_compressed(out / f'{label}.npz', **rows, sha=digest(data), actions=actions.numpy())
    print(label, {k: float(rows[k].mean()) for k in ('seconds','wh','metres','single','edits')}, flush=True)
    return rows


def main(root, out):
    sys.path.insert(0, str(root / 'src'))
    torch.set_num_threads(1)
    out.mkdir(exist_ok=False)
    model = build().eval()
    data = generate(100, 60, 10, seed=2026)
    draw = np.random.default_rng(42).integers(100, size=(10000,100))
    results = {}
    for step in [0, 100, 500]:
        for arm in (['U4'] if not step else ['M', 'ME']):
            actual, frozen = [], []
            for seed in ([0] if not step else [101,202,303]):
                label = f'{arm}_{seed}_{step}' if step else 'U4_100'
                path = Path('run_objectives_01' if step else 'run_uav_01') / f'{label}.pt'
                model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'), strict=True)
                actual.append(run(data, model, label, out))
                with np.load(f'run_curve_01/curve/{label}.npz') as ref:
                    assert ref['sha'] == digest(data) and ref['success'].all()
                    frozen.append(dict(seconds=ref['seconds'], metres=ref['metres'],
                                       wh=ref['flight_wh'] + ref['service_wh']))
            means = lambda g,k: np.stack([x[k].astype(float) for x in g]).mean(0)
            results[f'{arm}_{step}'] = {k: compare(means(actual,k), means(frozen,k), draw)
                                        for k in ('seconds','wh','metres')}
            print(arm, step, results[f'{arm}_{step}'], flush=True)
    (out / 'summary.json').write_text(json.dumps(results, indent=2, allow_nan=False))
    print('SINGLETON_COMPLETE')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
