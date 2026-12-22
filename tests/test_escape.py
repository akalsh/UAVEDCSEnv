"""CPU checks for the opt-in outbound U4 Escape restriction and replay."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from uav_objective import Sampler
from uavedcs import UAVEDCSEnv, generate_plane
from uavedcs.envs.events import CHARGING, HOME, READY, WAIT
from uavedcs.policy import _outbound_candidates, assign, candidate_mask


class Decoder:
    """Use the hidden tensor as per-node logits, without needing a trained model."""

    def pre_decoder_hook(self, td, env, hidden):
        return td, env, hidden

    def __call__(self, td, cache):
        return cache.transpose(1, 2), None


class Escape(unittest.TestCase):
    def setUp(self):
        self.env = UAVEDCSEnv(outbound=True)
        data = generate_plane(8, n=3, m=2)
        data["locs"].zero_()
        data["locs"][:, 2:, 0] = torch.tensor([-1200, -1000, 1100, 1300, 1500, 1540, -1500])
        for key, value in dict(
            speed=10, empty=4, payload_max=2, battery_max=30, reserve=3, demand=1, service=18
        ).items():
            data[key].fill_(value)
        td = self.td = self.env.reset(data)
        # At pickup 6 with only stations 4 and 5 in range. Task 8 remains
        # unreserved so the ordinary end-of-duty rule does not suppress Wait.
        td["claimed"][:, 0] = True
        td["current_node"][:, 0] = 6
        td["load"][:, 0] = 2
        td["battery"][:, 0] = 11
        td["state"][:, 1] = CHARGING
        td["current_node"][:, 1] = 5
        td["due"][:, 1] = 10

        td["load"][1, 0] = 0  # empty at task
        td["claimed"][1, 1] = True
        td["current_node"][2, 0] = 5  # loaded at public station
        td["battery"][3, 0] = 30  # direct home
        td["battery"][4, 0] = 3  # no public station
        td["load"][5:7, 0] = 1  # pickup 7 physically feasible in both rows
        td["commitment"][6, 1] = 7  # but already promised in row 6
        td["done"][7] = True  # padded row
        td["action_mask"] = self.env.get_action_mask(td)

    def test_only_physical_escape_removes_wait(self):
        td = self.td
        physical = td["action_mask"].clone()
        self.assertEqual(physical[0, 0].nonzero().flatten().tolist(), [WAIT, 4, 5])
        self.assertTrue(physical[3, 0, HOME])
        self.assertTrue(physical[5:7, 0, 7].all())
        default, cost = _outbound_candidates(td)
        torch.testing.assert_close(default, candidate_mask(td))
        self.assertTrue(default[..., WAIT].all())
        self.assertFalse(default[6, 0, 7])
        expected = default.clone()
        expected[0, 0, WAIT] = False
        mask, escape_cost = _outbound_candidates(td, escape=True)
        torch.testing.assert_close(mask, expected)
        torch.testing.assert_close(escape_cost, cost)

        raw = torch.zeros_like(td["legs"])
        raw[..., WAIT] = 100
        for kwargs in ({}, {"escape": False}, {"escape": True}):
            with self.subTest(kwargs=kwargs):
                record = {}
                a, lp, forced = assign(td, raw, "U4", record=record, **kwargs)
                enabled = kwargs.get("escape", False)
                torch.testing.assert_close(record["allowed"], expected if enabled else default)
                self.assertEqual(a[0, 0].item(), 5 if enabled else WAIT)
                self.assertFalse(a[1:].any())
                self.assertFalse(forced.any())
                self.assertEqual(lp[7].item(), 0)
                torch.testing.assert_close(td["action_mask"], physical)

    def enable_competition(self):
        td = self.td
        td["state"][5, 1] = READY
        td["due"][5, 1] = torch.inf
        td["action_mask"] = self.env.get_action_mask(td)
        self.assertTrue(td["action_mask"][5, :, 7].all())

    def test_pickup_taken_earlier_this_round_does_not_trigger_escape(self):
        self.enable_competition()
        td = self.td[5:6]
        raw = torch.zeros_like(td["legs"])
        raw[0, 1, 7] = raw[0, 0, WAIT] = 100
        record = {}
        a, _, _ = assign(td, raw, "U4", escape=True, permutation=torch.tensor([1, 0]), record=record)
        self.assertEqual(a.tolist(), [[WAIT, 7]])
        self.assertFalse(record["allowed"][0, 0, 7])
        self.assertTrue(record["allowed"][0, 0, WAIT])

    def test_escape_requires_outbound_u4(self):
        legacy = UAVEDCSEnv().reset(generate_plane(1, n=3, m=2))
        for td, arm in ((legacy, "U4"), (self.td, "U2")):
            with self.assertRaises(ValueError):
                assign(td, torch.zeros_like(td["legs"]), arm, escape=True)

    def test_sampled_conditional_replay_and_gradients(self):
        self.enable_competition()
        td = self.td
        hidden = torch.zeros_like(td["legs"]).transpose(1, 2)
        hidden[5, 7] = 100  # both prefer the same pickup; only the first may take it
        hidden.requires_grad_()
        # Bypass only CUDA graph capture; exercise the real step and replay.
        sampler = Sampler.__new__(Sampler)
        sampler.env, sampler.model = self.env, SimpleNamespace(decoder=Decoder())
        sampler.td, sampler.keys = td.clone(), tuple(td.keys())
        sampler.hidden, sampler.escape = hidden, True
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            with torch.no_grad():
                obs = sampler.one()
            torch.random.default_generator.manual_seed(42)
            record = {}
            _, lp, _ = assign(td, hidden.transpose(1, 2), "U4", sample=True, escape=True, record=record)
        torch.testing.assert_close(obs["action_mask"], td["action_mask"])
        self.assertFalse(obs["allowed"][0, 0, WAIT])
        self.assertEqual(obs["allowed"][5, :, 7].sum().item(), 1)
        self.assertTrue(obs["allowed"][6, 0, WAIT])
        for key in ("allowed", "proposed"):
            torch.testing.assert_close(obs[key], record[key])
        history = {key: [value] for key, value in obs.items()}
        replay, _ = sampler.replay(td, hidden, history)
        torch.testing.assert_close(obs["sample_ll"], lp)
        torch.testing.assert_close(replay, lp)
        grad = torch.autograd.grad(replay.sum(), hidden)[0]
        torch.testing.assert_close(grad, torch.autograd.grad(lp.sum(), hidden)[0])
        self.assertGreater(grad[0, 4:6, 0].abs().sum().item(), 0)
        self.assertEqual(grad[0, WAIT, 0].item(), 0)
        self.assertFalse(grad[7].any())
