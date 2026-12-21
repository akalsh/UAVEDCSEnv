"""Shared GPU rollout. Calling scripts supply ROOT and RUN_DIR as arguments 1 and 2."""

__all__ = [
    "args",
    "model",
    "rollout",
    "HCVRPEnv",
    "torch",
    "json",
    "np",
    "time",
    "linear_sum_assignment",
]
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

from types import SimpleNamespace

args = SimpleNamespace(root=Path(sys.argv[1]), run=Path(sys.argv[2]))
name = "official"
sys.path.append(str(args.root / "src"))
from parco.models.policy import PARCOPolicy
from parco.envs import HCVRPEnv

torch.set_num_threads(1)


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


def rollout(pol, env, data, mode, training=False, trace=None, distance_weight=0.0):
    td = env.reset(data)
    b, m = td["current_node"].shape
    idx = torch.arange(m, device=td.device)
    hidden, _ = pol.encoder(td)
    td, env, cache = pol.decoder.pre_decoder_hook(td, env, hidden, 0)
    ll = 0
    steps = 0
    lengths = torch.zeros(b, dtype=torch.long, device=td.device)
    masked = torch.zeros_like(lengths)
    foreign = torch.zeros_like(lengths)
    illegal_customer = torch.zeros_like(lengths)
    visits = torch.zeros(b, td["locs"].shape[1], dtype=torch.long, device=td.device)
    capbad = torch.zeros_like(lengths)
    hub = torch.zeros_like(td["current_length"])
    trips = torch.zeros_like(td["current_node"])
    memory = getattr(pol, "territory", None)
    if memory is not None:
        memory.reset(td)
    while not td["done"].all():
        active = ~td["done"].reshape(b)
        lengths += active
        steps += 1
        assert steps <= 3 * visits.shape[1]
        logits, mask = pol.decoder(td, cache, num_starts=0)
        if memory is not None:
            logits = memory.adjust(td, logits)
        cur = td["current_node"]
        if mode not in ("orig", "relax"):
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
                    a = (lp.detach() - torch.empty_like(lp).exponential_().log()).argmax(-1)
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
            if mode in ("C", "legal", "relax"):
                if distance_weight:
                    now = td["locs"].gather(1, cur.unsqueeze(-1).expand(-1, -1, 2))
                    d = torch.cdist(now, td["locs"])
                    lp = lp - distance_weight * d
                cost = -lp.masked_fill(~mask, -1e9).cpu().numpy()
                if mode in ("legal", "relax"):
                    # Keep customer and foreign-depot bans hard. Only permit own-depot
                    # fallback for a vehicle already there, with a prohibitive penalty.
                    cost[~mask.cpu().numpy()] = np.inf
                    idle = ((cur < m) & ~mask[:, idx, idx]).cpu().numpy()
                    ib, im = np.nonzero(idle)
                    cost[ib, im, im] = 1e9
                actions = torch.from_numpy(
                    np.stack([linear_sum_assignment(c)[1] for c in cost])
                ).to(td.device)
            else:
                init = (
                    (lp.detach() - torch.empty_like(lp).exponential_().log()).argmax(-1)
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
        if memory is not None:
            memory.update(td, actions)
        if trace is not None:
            trace.append(actions.clone())
        before = td["current_length"]
        td = env.step(td.set("action", actions))["next"]
        if not training:
            hub += (td["current_length"] - before) * ((cur < m) | (actions < m))
            trips += ((cur < m) & (actions >= m)).long()
            capbad += (td["used_capacity"] > td["agents_capacity"]).sum(1)
    reward = env.get_reward(td, None)
    if training:
        return reward, ll, steps
    rows = torch.arange(b, device=td.device)[:, None]
    back = (td["locs"][rows, td["current_node"]] - td["locs"][rows, td["depot_node"]]).norm(
        dim=-1
    )
    dist = td["current_length"] + back
    speed = td["agents_speed"]
    torch.testing.assert_close((dist / speed).amax(1), -reward)
    total = dist.sum(1)
    depot = (hub + back).sum(1)
    work = total / speed.sum(1)
    return dict(
        ms=(-reward).tolist(),
        steps=steps,
        lengths=lengths.tolist(),
        masked=masked.tolist(),
        foreign_depot=foreign.tolist(),
        bad_customer=illegal_customer.tolist(),
        overload=capbad.tolist(),
        bad_visits=(visits[:, m:] != 1).sum(1).tolist(),
        dist=total.tolist(),
        hub=depot.tolist(),
        between=(total - depot).tolist(),
        work=work.tolist(),
        imbalance=(-reward - work).tolist(),
        trips=trips.sum(1).tolist(),
        hub_work=(depot / speed.sum(1)).tolist(),
    )
