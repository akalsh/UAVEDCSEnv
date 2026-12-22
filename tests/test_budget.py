"""CPU tests of legacy corridor pairing, schedules, history and Adam recovery."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import uav_budget as budget


class BudgetTests(unittest.TestCase):
    def test_draws_and_grid(self):
        self.assertEqual(set(budget.PAIRS), {
            (arm, seed) for arm in ("M", "ME") for seed in (101, 202, 303)
        })
        self.assertEqual(budget.MODELS, (1, 10, 25, 50, 75, 100, 500, 1000, 1500, 2000))
        self.assertEqual(budget.STATES, (500, 1000, 1500, 2000))
        self.assertEqual(budget.draw_seed(101, 501), 11_010_501)
        self.assertEqual(budget.draw_seed(303, 2000), 13_032_000)
        first = budget.generate(budget.BATCH, 60, 10, seed=budget.draw_seed(101, 1))
        self.assertEqual(
            budget.digest(first),
            "741e1425be3e2c4ed958dee83a20440b98213261f8a0741b74bd2bfb640f0e9d",
        )

    def test_system_clock_loss_and_common_random_numbers(self):
        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(1.0))

            def encoder(self, td):
                return self.scale, None

        class Sampler:
            def __init__(self):
                self.env = self

            def reset(self, data):
                return data

            def sample_batch(self, td, hidden):
                # Four repeats per instance; the last row has a different cost.
                flag = torch.tensor([0, 0, 0, 1]).repeat(len(td) // 4).view(-1, 1)
                return dict(
                    clock=1200 * (1 + flag), delivery_s=flag * 0,
                    flight_wh=650.0 * (1 - flag), service_wh=1950.0 * flag,
                    success=torch.ones_like(flag), events=flag,
                ), flag.float()

            def replay(self, td, hidden, history):
                return hidden * (history.flatten() - 2), 0.0

        hashes = {}
        with patch.object(type(budget.generate(1)), "cuda", lambda td: td), \
             patch.object(torch.cuda, "synchronize"), \
             patch.object(torch.cuda, "max_memory_allocated", return_value=0):
            for arm in ("M", "ME"):
                policy = Policy()
                opt, _ = budget.optimizer(policy)
                row = budget.update(policy, Sampler(), opt, arm, 101, 1, hashes)
                self.assertEqual(row["seconds"], 1500)
                self.assertEqual(row["energy"], 975)
                self.assertEqual(row["loss"], 3 / 16 if arm == "M" else 9 / 32)
                self.assertEqual(torch.initial_seed(), 11_010_001)
        self.assertEqual(len(hashes), 2)

    def test_planar_rejects_different_escape_resume_mode(self):
        from types import SimpleNamespace
        from uav_plane_train import train
        policy = torch.nn.Linear(1, 1)
        state = dict(arm='ME', seed=101, scenario='plane')
        with patch.object(budget, 'load', return_value=policy.state_dict()):
            with self.assertRaisesRegex(ValueError, 'Escape mode'):
                train(None, policy, SimpleNamespace(escape=True), 101, True, state)
            with self.assertRaisesRegex(ValueError, 'Escape mode'):
                train(None, policy, SimpleNamespace(escape=False), 101, True, dict(state, escape=True))

    def test_paired_cosines(self):
        for low, base in ((False, 8e-5), (True, 2e-5)):
            opt, scheduler = budget.optimizer(torch.nn.Linear(1, 1), low)
            self.assertEqual(opt.param_groups[0]["lr"], base)
            for step in range(1, 501):
                opt.step()
                scheduler.step()
                if step == 100:
                    self.assertGreater(opt.param_groups[0]["lr"], 1e-5)
                if step == 250:
                    self.assertAlmostEqual(opt.param_groups[0]["lr"], (base + 1e-5) / 2)
            self.assertEqual(opt.param_groups[0]["lr"], 1e-5)

    @staticmethod
    def step(model, opt, i):
        opt.zero_grad(set_to_none=True)
        model(torch.tensor([[float(i % 7) - 3]])).square().sum().backward()
        opt.step()

    @patch.object(torch.cuda, "get_rng_state", return_value=torch.empty(0, dtype=torch.uint8))
    @patch.object(torch.cuda, "set_rng_state")
    def test_exact_resume_and_immutable_outputs(self, set_rng, get_rng):
        policy = torch.nn.Linear(1, 1)
        opt, cosine = budget.optimizer(policy)
        with tempfile.TemporaryDirectory() as tmp:
            for step in range(1, 2001):
                self.step(policy, opt, step)
                if step <= 500:
                    cosine.step()
                if step > 500:
                    self.assertEqual(opt.param_groups[0]["lr"], 1e-5)
                if step not in budget.STATES:
                    continue
                path = Path(tmp) / f"M_101_{step}.pt"
                budget.save(path, budget.snapshot(policy, opt, cosine, "M", 101, step))
                with self.assertRaises(FileExistsError):
                    budget.save(path, {})
                restored = torch.nn.Linear(1, 1)
                other, frozen = budget.optimizer(restored)
                budget.restore(restored, other, frozen, budget.load(path))
                self.assertEqual(frozen.last_epoch, 500)
                self.assertEqual(other.param_groups[0]["lr"], 1e-5)
                # Compare the very next update to the uninterrupted trajectory.
                self.step(restored, other, step + 1)
                self.step(policy, opt, step + 1)
                for p, q in zip(policy.parameters(), restored.parameters()):
                    self.assertTrue(torch.equal(p, q))
                    for k, v in opt.state[p].items():
                        self.assertTrue(torch.equal(v, other.state[q][k]))
                budget.restore(policy, opt, cosine, budget.load(path))
        self.assertEqual(get_rng.call_count, 4)
        self.assertEqual(set_rng.call_count, 8)

    @patch.object(torch.cuda, "get_rng_state", return_value=torch.empty(0, dtype=torch.uint8))
    @patch.object(torch.cuda, "set_rng_state")
    def test_continuation_loop(self, set_rng, get_rng):
        policy = torch.nn.Linear(1, 1)
        opt, cosine = budget.optimizer(policy)
        for i in range(1, 501):
            self.step(policy, opt, i)
            cosine.step()
        state = budget.snapshot(policy, opt, cosine, "M", 101, 500)

        def fake_update(policy, sampler, opt, arm, seed, step, hashes):
            self.step(policy, opt, step)
            return dict(step=step, lr=opt.param_groups[0]["lr"])

        with tempfile.TemporaryDirectory() as tmp, patch.object(budget, "update", fake_update):
            run = Path(tmp)
            for name in ("main", "states"):
                (run / name).mkdir()
            with redirect_stdout(io.StringIO()):
                budget.train(run, policy, None, None, {}, "M", 101, state=state)
            self.assertEqual(set_rng.call_count, 1)
            self.assertEqual(get_rng.call_count, 4)
            path = run / "main" / "M_101_continue.jsonl"
            rows = list(map(json.loads, path.read_text().splitlines()))
            self.assertEqual([r["step"] for r in rows], list(range(501, 2001)))
            self.assertEqual({r["lr"] for r in rows}, {1e-5})
            for step in (1000, 1500, 2000):
                weights = budget.load(run / "main" / f"M_101_{step}.pt")
                snapshot = budget.load(run / "states" / f"M_101_{step}.pt")
                self.assertEqual(snapshot["step"], step)
                self.assertEqual(snapshot["scheduler"]["last_epoch"], 500)
                for key in weights:
                    self.assertTrue(torch.equal(weights[key], snapshot["model"][key]))

    def test_nonfinite_and_wrong_step_rejected(self):
        policy = torch.nn.Linear(1, 1)
        opt, _ = budget.optimizer(policy)
        self.step(policy, opt, 1)
        with self.assertRaises(RuntimeError):
            budget.check_adam(opt, 500)
        opt.state[policy.weight]["exp_avg"].fill_(float("nan"))
        with self.assertRaises(FloatingPointError):
            budget.check_adam(opt, 1)

    def test_legacy_comparisons(self):
        old = dict(step=1, label="M_101", data_sha256="abc", seconds=1200, energy=650,
                   loss=0, grad=1, replay_err=0, events=200, elapsed=1, peak_mb=100)
        new = dict(old, elapsed=2, peak_mb=200, loss=1e-6)
        self.assertEqual(sum(budget.compare_row(new, old).values()), 1e-6)
        for key in ("step", "label", "data_sha256"):
            with self.assertRaises(RuntimeError):
                budget.compare_row(dict(new, **{key: None}), old)
        policy = torch.nn.Linear(1, 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.pt"
            budget.save(path, policy.state_dict())
            self.assertEqual(budget.compare_model(policy, path)["different"], 0)
            with torch.no_grad():
                policy.weight.add_(0.25)
            diff = budget.compare_model(policy, path)
            self.assertEqual(diff["different"], 1)
            self.assertAlmostEqual(diff["max_abs"], 0.25)
            json.dumps(diff, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
