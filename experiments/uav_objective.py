"""60/10 paired fine-tuning. CUDA event capture, then on-policy batched log-prob replay."""

import argparse
import json
from pathlib import Path
import sys
import time

import torch
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uav_scale import evaluate, build, generate, digest, UAVEDCSEnv, assign
from uavedcs.policy import neural_scores

# Every dynamic decoder input, plus the true masks used for conditional sampling.
DYNAMIC = (
    "current_node",
    "state",
    "target",
    "load",
    "battery",
    "clock",
    "claimed",
    "legs",
    "action_mask",
)
STATIC = ("speed", "empty", "payload_max", "battery_max", "plugs")


class Sampler:
    def __init__(self, model, data, env=None, *, escape=False):
        self.escape = escape
        self.env = UAVEDCSEnv() if env is None else env
        self.model = model
        model.decoder.pointer.check_nan = False  # no host assertion inside a captured step
        self.td = self.env.reset(data).clone()
        self.keys = tuple(self.td.keys())
        self.hidden = torch.zeros(len(data), data["locs"].size(1), 64, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(4):
                self.one()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.sample = self.one()
        torch.cuda.current_stream().wait_stream(stream)

    def one(self):
        td = self.td
        _, _, cache = self.model.decoder.pre_decoder_hook(td, self.env, self.hidden)
        raw, _ = self.model.decoder(td, cache)
        order = torch.rand(td["state"].size(1), device=td.device).argsort()
        obs = {key: td[key].clone() for key in DYNAMIC}
        a, ll, _ = assign(td, raw, "U4", True, permutation=order, record=obs, escape=self.escape)
        obs["sample_ll"] = ll
        nxt = self.env.step(td.clone(False).set("action", a))["next"]
        for key in self.keys:
            if nxt[key] is not td[key]:
                td[key].copy_(nxt[key])
        return obs

    @torch.no_grad()
    def sample_batch(self, initial, hidden):
        for key in self.keys:
            self.td[key].copy_(initial[key])
        self.hidden.copy_(hidden)
        history = {k: [] for k in self.sample}
        # Check for completion only once every 8 steps. Finished rows have only
        # the private noop with log-prob zero and do not advance in the simulator.
        while True:
            for _ in range(8):
                self.graph.replay()
                for key, value in self.sample.items():
                    history[key].append(value.clone())
            if self.td["done"].all():
                break
            if len(history["state"]) > 710:
                raise RuntimeError("event step bound exceeded")
        return self.td, history

    def replay(self, initial, hidden, history):
        # Same parameters, same latent state and proposal masks; no optimizer
        # step occurs until the entire rollout has been differentiated.
        b = len(initial)
        pieces = []
        for i in range(0, len(history["state"]), 16):
            obs = {k: torch.cat(v[i : i + 16]) for k, v in history.items()}
            count = len(obs["state"]) // b
            obs.update({k: initial[k].repeat(count, 1) for k in STATIC})
            td = TensorDict(obs, batch_size=[b * count], device=hidden.device)
            _, _, cache = self.model.decoder.pre_decoder_hook(
                td, self.env, hidden.repeat(count, 1, 1)
            )
            raw, _ = self.model.decoder(td, cache)
            x = neural_scores(td, raw).masked_fill(~td["allowed"], -torch.inf)
            lp = x.log_softmax(-1).gather(2, td["proposed"][..., None]).squeeze(-1)
            pieces.append(lp.sum(1).reshape(count, b))
        ll = torch.cat(pieces)
        expected = torch.stack(history["sample_ll"])
        err = (ll.detach() - expected).abs().max()
        if not err < 1e-3:
            raise ValueError(f"sampling vs replay log-prob mismatch: {err}")
        return ll.sum(0), err.item()


def train(args, policy, sampler, initial, seed, mixed, hashes):
    label = ("ME" if mixed else "M") + f"_{seed}"
    policy.load_state_dict(initial, strict=True)
    policy.train()
    opt = torch.optim.Adam(policy.parameters(), lr=8e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=1e-5)
    start = time.monotonic()
    with (args.run / f"{label}.jsonl").open("x") as log:
        for step in range(1, args.steps + 1):
            # Disjoint from the previous 12/3 warm start and fixed test seed.
            draw = 10_000_000 + seed * 10000 + step
            data = generate(args.batch, 60, 10, seed=draw)
            sha = digest(data)
            assert hashes.setdefault((seed, step), sha) == sha
            torch.manual_seed(draw)
            data = data[torch.arange(args.batch).repeat_interleave(4)].cuda()
            td = sampler.env.reset(data)
            opt.zero_grad(set_to_none=True)
            hidden, _ = policy.encoder(td)
            end, history = sampler.sample_batch(td, hidden)
            if not end["success"].all():
                raise RuntimeError(f"incomplete training batch: {end['failure'].flatten()}")
            seconds = end["clock"].float().flatten()
            energy = (end["flight_wh"] + end["service_wh"]).sum(1)
            cost = 0.5 * (seconds / 1200 + energy / 650) if mixed else seconds / 1200
            assert (
                hashes.setdefault(("first", seed), (seconds.tolist(), energy.tolist()))
                == (seconds.tolist(), energy.tolist())
                if step == 1
                else True
            )
            ll, err = sampler.replay(td, hidden, history)
            cost = cost.view(-1, 4)
            loss = ((cost - cost.mean(1, keepdim=True)).detach() * ll.view(-1, 4)).mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                policy.parameters(), 1.0, error_if_nonfinite=True
            )
            if step == 1:
                assert norm > 0
            opt.step()
            scheduler.step()
            torch.cuda.synchronize()
            row = dict(
                step=step,
                label=label,
                data_sha256=sha,
                seconds=seconds.mean().item(),
                energy=energy.mean().item(),
                loss=loss.item(),
                grad=norm.item(),
                replay_err=err,
                events=int(end["events"].max()),
                elapsed=round(time.monotonic() - start, 3),
                peak_mb=torch.cuda.max_memory_allocated() // 1048576,
            )
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if step in (1, 3, 10, args.steps) or step % 25 == 0:
                print(time.strftime("%T"), row, flush=True)
            if step % 100 == 0 or step == args.steps:
                torch.save(policy.state_dict(), args.run / f"{label}_{step}.pt")
    evaluate(args.run, label, "U4", generate(100, 60, 10, seed=2026), policy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--pilot", type=Path, default=Path("run_uav_01"))
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.root / "src"))
    torch.set_num_threads(1)
    policy = build().cuda().train()
    initial = torch.load(args.pilot / "U4_100.pt", map_location="cpu", weights_only=True)
    policy.load_state_dict(initial, strict=True)
    sampler = Sampler(policy, generate(args.batch * 4, 60, 10).cuda())
    hashes = {}
    for seed in args.seeds:
        for mixed in (False, True):
            train(args, policy, sampler, initial, seed, mixed, hashes)
    print("OBJECTIVES_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
