"""CPU checks for U4's opt-in home-to-public pickup commitments."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uavedcs import UAVEDCSEnv, generate, generate_plane
from uavedcs.envs.events import CHARGING, HOME, QUEUING, READY, WAIT
from uavedcs.policy import assign, candidate_mask, neural_scores


def instance(tasks, m=1, station=1400):
    data = generate(1, n=len(tasks), m=m)
    data["locs"].zero_()
    data["locs"][:, 2:, 0] = torch.tensor([station, -station, *tasks])
    for key, value in dict(
        speed=10, empty=4, payload_max=2, battery_max=30, reserve=3,
        demand=1, service=18, watts=800,
    ).items():
        data[key].fill_(value)
    return data


def favor(td, node):
    raw = torch.full_like(td["legs"], -100.0)
    raw[..., node] = 100
    return raw


class Outbound(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Avoid a thread-pool launch per tiny conditional reduction on CPU.
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def setUp(self):
        self.env = UAVEDCSEnv(outbound=True)

    def step(self, td, a):
        return self.env.step(td.set("action", a))["next"]

    def test_opt_in_only_and_no_wrong_way_or_impossible_stops(self):
        data = instance([1420])
        legacy = UAVEDCSEnv().reset(data)
        td = self.env.reset(data)
        torch.testing.assert_close(td["action_mask"], legacy["action_mask"])
        self.assertNotIn("commitment", legacy.keys())
        self.assertNotIn("outbound_cost", legacy.keys())
        self.assertFalse(candidate_mask(legacy)[..., 2:4].any())
        self.assertEqual(assign(legacy, favor(legacy, 2), "U4")[0].item(), 4)
        self.assertEqual(assign(td, favor(td, 2), "U4")[0].item(), 2)
        # Close to home; too far to escape after pickup; too heavy.
        for x, demand in [(300, 1), (2700, 1), (1450, 3)]:
            data = instance([x])
            data["demand"].fill_(demand)
            td = self.env.reset(data)
            self.assertTrue(td["action_mask"][..., 2].item())
            self.assertFalse(candidate_mask(td)[..., 2:4].any())

    def test_reservation_and_pickup_use_event_debit_order(self):
        data = instance([2118])
        data['battery_max'].fill_(20.017820358276367)
        td = self.env.reset(data)
        self.assertFalse(torch.isfinite(td['outbound_cost'][0, 0, 0, 0]))
        td['current_node'].fill_(2)
        mask = self.env.get_action_mask(td)
        from uavedcs.envs.energy import _pickup_costs
        _, hover, exit_cost = _pickup_costs(td, td['load'], td['battery_max'] - td['reserve'])
        leg = td['leg_wh'][..., 4:]
        soc, reserve = td['battery'][..., None], td['reserve'][..., None]
        self.assertTrue((leg + hover + exit_cost <= soc - reserve).item())
        self.assertTrue((soc - leg - hover - reserve < exit_cost).item())
        self.assertFalse(mask[0, 0, 4])
        data['battery_max'] += .001
        td = self.env.reset(data)
        self.assertTrue(torch.isfinite(td['outbound_cost'][0, 0, 0, 0]))
        td['current_node'].fill_(2)
        self.assertTrue(self.env.get_action_mask(td)[0, 0, 4])

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_planar_step_1697_no_stranded_pickup(self):
        td = self.env.reset(generate_plane(16, seed=11011697)[12:13].cuda())
        for node in (59, 43, 24):
            a = torch.zeros_like(td['current_node'])
            a[0, 8] = node
            td = self.step(self.step(td, a), a * 0)
        self.assertTrue(td['action_mask'][0, 8, 5])
        # Other CUDA versions may round the sequential debits upward. In that
        # case the pickup can only be accepted if a real exit remains available.
        if td['action_mask'][0, 8, 58]:
            a[0, 8] = 58
            td = self.step(self.step(td, a), a * 0)
            self.assertTrue(td['action_mask'][0, 8, 1:6].any())
        self.assertFalse(td['failure'].any())

    def test_shared_station_priority_busy_owner_and_no_stealing(self):
        td = self.env.reset(instance([1420, 2200, 2100], m=4))
        self.assertEqual(td["action_mask"][0, 0, 4:].tolist(), [True, False, False])
        raw = favor(td, 2)
        order = torch.tensor([2, 0, 1, 3])
        record = {}
        storage = td["commitment"].data_ptr()
        a, lp, forced = assign(td, raw, "U4", permutation=order, record=record)
        self.assertFalse(forced.item())
        self.assertEqual(a.tolist(), [[2, 2, 2, WAIT]])
        self.assertEqual(td["commitment"].data_ptr(), storage)
        # Non-direct first, then nearest. Last UAV cannot steal the direct one.
        self.assertEqual(td["commitment"].tolist(), [[5, 4, 6, 0]])
        self.assertFalse(record["allowed"][0, 3, 1:].any())
        x = neural_scores(td, raw).masked_fill(~record["allowed"], -torch.inf)
        replay = x.log_softmax(-1).gather(2, record["proposed"][..., None]).sum((1, 2))
        torch.testing.assert_close(lp, replay)
        td = self.step(td, a)
        self.assertEqual(td["state"].tolist(), [[CHARGING, QUEUING, QUEUING, READY]])
        self.assertFalse(td["claimed"].any())
        self.assertTrue(td["action_mask"][0, 3, 4])
        self.assertFalse(candidate_mask(td)[..., 1:].any())
        a, _, forced = assign(td, favor(td, 4), "U4")
        self.assertFalse(forced.item())
        self.assertFalse(a.any())
        self.assertEqual(td["commitment"].tolist(), [[5, 4, 6, 0]])
        td = self.step(td, a)
        self.assertEqual(candidate_mask(td)[0, 0].nonzero().flatten().tolist(), [5])
        a, _, _ = assign(td, favor(td, HOME), "U4")
        self.assertEqual(a.tolist(), [[5, WAIT, WAIT, WAIT]])
        self.assertEqual(td["commitment"].tolist(), [[0, 4, 6, 0]])
        self.assertFalse(td["claimed"].any())
        td = self.step(td, a)
        self.assertEqual(td["claimed"].tolist(), [[False, True, False]])

    def test_direct_dispatch_preempts_later_reservation(self):
        td = self.env.reset(instance([1420], m=2))
        raw = favor(td, 2)
        raw[:, 0, 4] = 100
        a, _, _ = assign(td, raw, "U4")
        self.assertEqual(a.tolist(), [[4, WAIT]])
        self.assertFalse(td["commitment"].any())

    def test_gate_and_forced_projection_both_reserve(self):
        data = instance([2100], station=1050)
        for low in (False, True):
            td = self.env.reset(data)
            if low:
                td["battery"].fill_(14.7)
                td["action_mask"] = self.env.get_action_mask(td)
            self.assertFalse(td["action_mask"][..., 4:].any())
            record = {}
            a, _, forced = assign(td, favor(td, WAIT), "U4", record=record)
            self.assertEqual(forced.item(), low)
            self.assertEqual(record["proposed"].item(), WAIT if low else 2)
            self.assertEqual(a.item(), 2)
            self.assertEqual(td["commitment"].item(), 4)
            td = self.step(td, a)
            while not td["done"].item():
                a, _, _ = assign(td, favor(td, 2), "U4")
                td = self.step(td, a)
            self.assertTrue(td["success"].item())
            self.assertEqual(td["public_charges"].item(), 2)  # outbound and loaded return

    def test_loaded_station_chain_must_progress_even_with_unclaimed_work(self):
        data = generate_plane(1, n=1, m=1)
        data["locs"].zero_()
        data["locs"][:, 2:, 0] = torch.tensor([900, 1800, 1900, 2700, 200])
        for key, value in dict(speed=10, empty=4, battery_max=21, reserve=3).items():
            data[key].fill_(value)
        td = self.env.reset(data)
        td["current_node"].fill_(4)
        td["load"].fill_(1)
        td["action_mask"] = self.env.get_action_mask(td)
        self.assertFalse(td["action_mask"][..., HOME].item())
        self.assertTrue(td["action_mask"][..., 3].item())
        self.assertEqual(candidate_mask(td)[0, 0, 2:6].tolist(), [True, False, False, False])
        a, _, _ = assign(td, favor(td, 3), "U4")
        self.assertEqual(a.item(), 2)
        self.assertFalse(td["commitment"].any())
        td = self.step(td, a)
        td = self.step(td, assign(td, favor(td, 3), "U4")[0])
        self.assertTrue(candidate_mask(td)[..., HOME].item())
        self.assertFalse(candidate_mask(td)[..., 2:6].any())

    def test_sampled_plane_rollout_and_replay(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2026)
            td = self.env.reset(generate_plane(8, n=60, m=10, seed=2026))
            launches = 0
            while not td["done"].all():
                raw = torch.randn_like(td["legs"])
                raw[..., 2:6] += 6
                old = td["commitment"].clone()
                ready = (td["state"] == READY) & ~td["done"]
                record = {}
                a, lp, _ = assign(td, raw, "U4", sample=True, record=record)
                self.assertTrue(torch.isfinite(lp).all())
                x = neural_scores(td, raw).masked_fill(~record["allowed"], -torch.inf)
                replay = x.log_softmax(-1).gather(2, record["proposed"][..., None]).sum((1, 2))
                torch.testing.assert_close(lp, replay)
                self.assertTrue(((old == td["commitment"]) | ready).all())
                self.assertTrue(((a == old) | (old == 0) | ~ready).all())
                launches += ((old == 0) & (td["commitment"] != 0)).sum().item()
                td = self.step(td, a)
            self.assertGreater(launches, 0)
            self.assertTrue(td["success"].all())
            self.assertFalse(td["commitment"].any())
            torch.testing.assert_close(td["delivered"].sum(1), td["demand"].sum(1))
