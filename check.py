"""Trace the upstream policy: python -I check.py ROOT hcvrp:60:7:16:42:base"""

import hashlib
import sys
import torch
import io
import zipfile
import pickletools
import yaml
from pathlib import Path

root = Path(sys.argv[1])
sys.path.append(str(root / "src"))
from parco.models.policy import PARCOPolicy
from parco.envs import HCVRPEnv, OMDCPDPEnv

torch.set_num_threads(2)


def weights(t):
    expected = {
        "hcvrp": "820ec654d63886ec6e7ad7a39f470eb49bb155596ed9b6dfa6a580bfc9a1844c",
        "omdcpdp": "9e5b847281f97d13d41d21ed7f3c051423bbf3cddc423e0471623746291891a1",
    }
    ckpt = root / t / "p.ckpt"
    if hashlib.sha256(ckpt.read_bytes()).hexdigest() != expected[t]:
        raise ValueError(f"Unexpected checkpoint: {ckpt}")
    buf = io.BytesIO()
    with zipfile.ZipFile(ckpt) as src, zipfile.ZipFile(buf, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name.endswith("/data.pkl"):
                end = next(p for op, a, p in pickletools.genops(data) if a == "loops")
                data = data[:end] + b"u."
            dst.writestr(name, data)
    buf.seek(0)
    return torch.load(buf, weights_only=True, map_location="cpu")["state_dict"]


@torch.inference_mode()
def run(t, n, m, b, seed, mode):
    cfg = yaml.safe_load((root / "src/configs/experiment" / f"{t}.yaml").read_text())["model"][
        "policy"
    ]
    cfg.pop("_target_")
    cfg["env_name"] = t
    cfg["use_final_norm"] = cfg["context_embedding_kwargs"]["use_final_norm"] = True
    pol = PARCOPolicy(**cfg).eval()
    sd = weights(t)
    print(
        t,
        n,
        m,
        seed,
        mode,
        pol.load_state_dict(
            {k[7:]: v for k, v in sd.items() if k.startswith("policy.")}, strict=True
        ),
        flush=True,
    )
    env = (HCVRPEnv if t == "hcvrp" else OMDCPDPEnv)(
        generator_params=dict(num_loc=n, num_agents=m)
    )
    torch.manual_seed(seed)
    td = env.reset(env.generator([b]))
    orig = pol.agent_handler
    hist = []

    def trace(a, r, s, **kw):
        if mode.startswith("hung"):
            from scipy.optimize import linear_sum_assignment

            for i, cost in enumerate(-kw["probs"].numpy()):
                try:
                    a[i] = torch.tensor(linear_sum_assignment(cost)[1])
                except ValueError:
                    print(
                        "infeasible",
                        len(hist),
                        i,
                        "remaining",
                        int((~s["visited"][i, m:]).sum()),
                        "forced",
                        int((~s["action_mask"][i, :, :m].any(-1)).sum()),
                    )
                    raise
        pre = a.clone()
        out = orig(a, r, s, **kw)
        act, halt, _ = out
        cur = s["current_node"]
        hist.append(
            torch.stack(
                [(act >= m) & (act != cur), halt, (pre < m) & (cur < m), (act < m) & (cur >= m)]
            )
        )
        return out

    pol.agent_handler = trace
    if mode.endswith("anti"):
        mask = env.get_action_mask

        def anti(s):
            x = mask(s)
            x[..., :m] &= ~((s["current_node"] < m) & x[..., m:].any(-1))[..., None]
            return x

        env.get_action_mask = anti
    out = pol(td, env, decode_type="greedy")
    h = torch.stack(hist)
    vis = h[:, 0].sum(-1)
    assert (vis.sum(0) == n).all()
    length = (vis.cumsum(0) < n).sum(0) + 1
    valid = torch.arange(len(h))[:, None] < length
    cnt = (h * valid[:, None, :, None]).sum((0, 2, 3))
    assert cnt.sum() == length.sum() * m
    print(
        "steps",
        length.tolist(),
        "avg",
        length.float().mean().item(),
        "batch",
        len(h),
        "new/halt/self/return %",
        cnt * 100 / (length.sum() * m),
        "obj",
        -out["reward"].mean().item(),
        "zero",
        (h[:, 0].sum(0) == 0).sum().item(),
        "first",
        vis[0].tolist(),
        flush=True,
    )


for arg in sys.argv[2:]:
    t, n, m, b, seed, mode = arg.split(":")
    run(t, int(n), int(m), int(b), int(seed), mode)
