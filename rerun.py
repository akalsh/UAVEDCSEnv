"""CPU replication. python -I rerun.py ROOT RUN_DIR E3 101 [--eval-only] [--test-seed 2026]."""

import argparse
import hashlib
import io
import json
import pickletools
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.optimize import linear_sum_assignment

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("run", type=Path)
parser.add_argument("arm", choices=["E0", "E1", "E3"])
parser.add_argument("seed", type=int)
parser.add_argument("--test-seed", type=int, default=2026)
parser.add_argument("--seed-before-env", action="store_true")
parser.add_argument("--legal-only", action="store_true")
parser.add_argument("--eval-only", action="store_true")
parser.add_argument("--train-only", action="store_true")
args = parser.parse_args()
sys.path.append(str(args.root / "src"))
from parco.models.policy import PARCOPolicy
from parco.envs import HCVRPEnv

torch.set_num_threads(1)
args.run.mkdir(exist_ok=True, parents=True)
name = f"{args.arm}_{args.seed}"
file = args.run / (name + ".pt")


def model():
    ckpt = args.root / "hcvrp/p.ckpt"
    assert (
        hashlib.sha256(ckpt.read_bytes()).hexdigest()
        == "820ec654d63886ec6e7ad7a39f470eb49bb155596ed9b6dfa6a580bfc9a1844c"
    )
    # Retain the tensor state only; never unpickle the Lightning environment.
    buf = io.BytesIO()
    with zipfile.ZipFile(ckpt) as src, zipfile.ZipFile(buf, "w") as dst:
        for key in src.namelist():
            data = src.read(key)
            if key.endswith("/data.pkl"):
                end = next(p for op, a, p in pickletools.genops(data) if a == "loops")
                data = data[:end] + b"u."
            dst.writestr(key, data)
    buf.seek(0)
    sd = torch.load(buf, weights_only=True, map_location="cpu")["state_dict"]
    cfg = yaml.safe_load((args.root / "src/configs/experiment/hcvrp.yaml").read_text())[
        "model"
    ]["policy"]
    cfg.pop("_target_")
    cfg["env_name"] = "hcvrp"
    pol = PARCOPolicy(**cfg)
    print(
        name,
        pol.load_state_dict(
            {k[7:]: v for k, v in sd.items() if k.startswith("policy.")}, strict=True
        ),
        flush=True,
    )
    return pol


def rollout(pol, env, data, mode, training=False):
    td = env.reset(data)
    b, m = td["current_node"].shape
    idx = torch.arange(m)
    hidden, _ = pol.encoder(td)
    td, env, cache = pol.decoder.pre_decoder_hook(td, env, hidden, 0)
    ll = 0
    steps = 0
    lengths = torch.zeros(b, dtype=torch.long)
    masked = torch.zeros_like(lengths)
    foreign = torch.zeros_like(lengths)
    illegal_customer = torch.zeros_like(lengths)
    visits = torch.zeros(b, td["locs"].shape[1], dtype=torch.long)
    capbad = torch.zeros_like(lengths)
    while not td["done"].all():
        active = ~td["done"].reshape(b)
        lengths += active
        steps += 1
        assert steps <= 3 * visits.shape[1]
        logits, mask = pol.decoder(td, cache, num_starts=0)
        cur = td["current_node"]
        if mode != "orig":
            mask = mask.clone()
            mask[:, idx, idx] &= ~((cur < m) & mask[:, :, m:].any(-1))
        if mode in ("A", "B"):
            taken = torch.zeros_like(mask[:, 0])
            acts, scores = [None] * m, [None] * m
            order = torch.randperm(m).tolist() if mode == "A" else range(m)
            for j in order:
                ok = mask[:, j] & ~taken
                ok[:, j] |= ~ok.any(-1)
                x = logits[:, j].masked_fill(~ok, -1e9)
                if training:
                    lp = x.log_softmax(-1)
                    a = torch.distributions.Categorical(logits=lp).sample()
                    scores[j] = lp.gather(1, a[:, None]).squeeze(1)
                else:
                    a = x.argmax(-1)
                taken.scatter_(1, a[:, None], (a >= m)[:, None])
                acts[j] = a
            actions = torch.stack(acts, 1)
            if training:
                ll = ll + torch.stack(scores, 1)
        else:
            lp = logits.masked_fill(~mask, -1e9).log_softmax(-1)
            if mode in ("C", "legal"):
                cost = -lp.masked_fill(~mask, -1e9).numpy()
                if mode == "legal":
                    # Keep customer and foreign-depot bans hard. Only permit own-depot
                    # fallback for a vehicle already there, with a prohibitive penalty.
                    cost[~mask.numpy()] = np.inf
                    idle = ((cur < m) & ~mask[:, idx, idx]).numpy()
                    ib, im = np.nonzero(idle)
                    cost[ib, im, im] = 1e9
                actions = torch.from_numpy(
                    np.stack([linear_sum_assignment(c)[1] for c in cost])
                )
            else:
                init = (
                    torch.distributions.Categorical(logits=lp).sample()
                    if training
                    else lp.argmax(-1)
                )
                actions, _, _ = pol.agent_handler(init.clone(), cur, td, probs=lp.exp())
                if training:
                    ll = ll + lp.gather(-1, init.unsqueeze(-1)).squeeze(-1)
        if not training:
            allowed = mask.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            new = (actions >= m) & (actions != cur)
            visits.scatter_add_(1, actions, new.long())
            masked += (~allowed).sum(1) * active
            foreign += ((actions < m) & (actions != idx)).sum(1) * active
            illegal_customer += (~allowed & new).sum(1) * active
        td = env.step(td.set("action", actions))["next"]
        if not training:
            capbad += (td["used_capacity"] > td["agents_capacity"]).sum(1)
    reward = env.get_reward(td, None)
    if training:
        return reward, ll, steps
    return dict(
        ms=(-reward).tolist(),
        steps=steps,
        lengths=lengths.tolist(),
        masked=masked.tolist(),
        foreign_depot=foreign.tolist(),
        bad_customer=illegal_customer.tolist(),
        overload=capbad.tolist(),
        bad_visits=(visits[:, m:] != 1).sum(1).tolist(),
    )


def train(pol):
    assert not file.exists()
    env = HCVRPEnv(generator_params=dict(num_loc=60, num_agents=7))
    pol.train()
    opt = torch.optim.Adam(pol.parameters(), lr=1.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200, eta_min=2e-5)
    digest = hashlib.sha256()
    start = time.monotonic()
    with (args.run / (name + ".jsonl")).open("x") as log:
        for step in range(1, 201):
            # Pair the data stream across arms without coupling it to rollout length.
            torch.manual_seed(args.seed * 10000 + step)
            data = env.generator([8])
            for k in sorted(data.keys()):
                digest.update(data[k].numpy().tobytes())
            data = data[torch.arange(8).repeat_interleave(4)]
            opt.zero_grad(set_to_none=True)
            r, ll, steps = rollout(pol, env, data, "A" if args.arm == "E3" else "D", True)
            r = r.reshape(8, 4)
            adv = (r - r.mean(1, keepdim=True)).detach()
            loss = -(adv[..., None] * ll.reshape(8, 4, 7)).mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                pol.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            sched.step()
            row = dict(
                step=step,
                ms=-r.mean().item(),
                steps=steps,
                loss=loss.item(),
                norm=norm.item(),
                data_sha256=digest.hexdigest(),
                seconds=time.monotonic() - start,
            )
            print(json.dumps(row), file=log, flush=True)
            if step == 1 or step % 50 == 0:
                print(name, row, flush=True)
    torch.save(pol.state_dict(), file)


@torch.inference_mode()
def evaluate(pol):
    pol.eval()
    suffix = "_before" if args.seed_before_env else ""
    if args.legal_only:
        suffix += "_legal"
    with (args.run / f"{name}_eval{args.test_seed}{suffix}.jsonl").open("x") as log:
        for n, m, b in [
            (60, 7, 32),
            (1000, 80, 4),
            (60, 3, 32),
            (60, 5, 32),
            (100, 7, 16),
            (100, 25, 16),
            (500, 40, 4),
        ]:
            if args.seed_before_env:
                torch.manual_seed(args.test_seed)
            env = HCVRPEnv(generator_params=dict(num_loc=n, num_agents=m))
            if not args.seed_before_env:
                torch.manual_seed(args.test_seed)
            data = env.generator([b])
            modes = (["orig"] if args.arm == "E0" else []) + list("BCDA")
            for mode in ["legal"] if args.legal_only else modes:
                rows = []
                for trial in range(3 if mode == "A" else 1):
                    torch.manual_seed(9100 + trial)
                    start = time.monotonic()
                    res = rollout(pol, env, data.clone(), mode)
                    res.update(
                        n=n, m=m, mode=mode, trial=trial, seconds=time.monotonic() - start
                    )
                    print(json.dumps(res), file=log, flush=True)
                    rows.append(res)
                print(
                    name,
                    n,
                    m,
                    mode,
                    round(np.mean([x["ms"] for x in rows]), 4),
                    np.mean([x["steps"] for x in rows]),
                    "bad customer / overload / visits / foreign depot",
                    [
                        sum(sum(x[k]) for x in rows)
                        for k in ["bad_customer", "overload", "bad_visits", "foreign_depot"]
                    ],
                    flush=True,
                )


p = model()
if args.arm != "E0":
    if args.eval_only:
        p.load_state_dict(torch.load(file, weights_only=True), strict=True)
    else:
        train(p)
if not args.train_only:
    evaluate(p)
