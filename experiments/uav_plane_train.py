"""ME fine-tuning on the plane with a delivery clock, no network changes."""

import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uav_budget as budget
from uavedcs import generate_plane, UAVEDCSEnv
from uav_objective import Sampler, build


def train(folder, model, sampler, seed, smoke, resume=None):
    label = f'ME_{seed}'
    model.load_state_dict(budget.load(budget.PILOT), strict=True)
    opt, cosine = budget.optimizer(model)
    start = 1
    if resume:
        if resume['arm'] != 'ME' or resume['seed'] != seed or resume.get('scenario') != 'plane':
            raise ValueError('Not a matching planar ME state')
        if resume.get('escape', False) != sampler.escape:
            raise ValueError('Escape mode does not match checkpoint')
        budget.restore(model, opt, cosine, resume)
        start = resume['step'] + 1
    stop = 3 if smoke else 2000
    if start > stop:
        raise ValueError('No remaining updates')
    begin = time.monotonic()
    hashes = {}
    with (folder / 'main' / f'{label}.jsonl').open('x') as log:
        for step in range(start, stop + 1):
            row = budget.update(model, sampler, opt, 'ME', seed, step, hashes,
                                generator=generate_plane, time_key='delivery_s',
                                failure_path=folder / 'failed_batch.pt')
            if step <= 500:
                cosine.step()
            end = sampler.td
            if end['commitment'].any() or not (end['pickups'] == 60).all():
                raise RuntimeError('Incomplete assignment in a successful training batch')
            row.update(escape=sampler.escape, delivery_s=row['seconds'], system_s=end['system_s'].mean().item(),
                       tail_s=end['tail_s'].mean().item(), queue_s=end['queue_s'].sum(1).mean().item(),
                       public=end['public_charges'].sum(1).float().mean().item(),
                       elapsed=round(time.monotonic() - begin, 3))
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if step in (1, 3, 10, stop) or not step % 25:
                print(time.strftime('%F %T'), row, flush=True)
            if step in budget.MODELS or step == stop:
                budget.save(folder / 'main' / f'{label}_{step}.pt', model.state_dict())
            if step % 100 == 0 or (smoke and step == 2):
                snapshot = budget.snapshot(model, opt, cosine, 'ME', seed, step)
                snapshot.update(scenario='plane', escape=sampler.escape)
                file = folder / 'states' / f'{label}_{step}.pt'
                budget.save(file, snapshot)
                if smoke:
                    opt, cosine = budget.optimizer(model)
                    budget.restore(model, opt, cosine, budget.load(file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('--escape', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--resume', type=Path)
    args = parser.parse_args()
    args.run.mkdir(exist_ok=False)
    for name in ('main', 'states'):
        (args.run / name).mkdir()
    sys.path.insert(0, str(args.root / 'src'))
    torch.set_num_threads(1)
    model = build().cuda().train()
    model.load_state_dict(budget.load(budget.PILOT), strict=True)
    env = UAVEDCSEnv(outbound=True, objective='delivery_s')
    sampler = Sampler(model, generate_plane(4 * budget.BATCH).cuda(), env=env, escape=args.escape)
    state = budget.load(args.resume) if args.resume else None
    seeds = [state['seed']] if state else [101] if args.smoke else [101, 202, 303]
    for seed in seeds:
        train(args.run, model, sampler, seed, args.smoke, state)
    print(time.strftime('%F %T'), 'PLANE_SMOKE_COMPLETE' if args.smoke else 'PLANE_TRAIN_COMPLETE')


if __name__ == '__main__':
    main()
