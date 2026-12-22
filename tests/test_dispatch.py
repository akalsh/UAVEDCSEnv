"""Joint proposal and device-side FIFO invariants."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uavedcs import UAVEDCSEnv, generate
from uavedcs.envs.charging import admit
from uavedcs.envs.env import TIMEOUT
from uavedcs.policy import assign


class JointActions(unittest.TestCase):
    def test_shared_station_and_single_owner(self):
        env = UAVEDCSEnv()
        td = env.reset(generate(2, n=5, m=3))
        raw = torch.full_like(td["legs"], -100.0)
        raw[..., 4] = 100
        acts, _, _ = assign(td, raw, "U2")
        self.assertTrue(((acts == 4).sum(1) == 1).all())
        # Put all three UAVs at distinct pickup nodes in this mask fixture.
        td["current_node"][:] = torch.tensor([5, 6, 7])
        td["action_mask"] = env.get_action_mask(td)
        raw[..., 4] = -100
        raw[..., 2] = 100
        for arm in ("U2", "U3", "U4"):
            acts, _, _ = assign(td, raw, arm)
            self.assertTrue((acts == 2).all())

    def test_all_wait_projection_only_without_future(self):
        env = UAVEDCSEnv()
        td = env.reset(generate(4, n=5, m=3))
        raw = torch.full_like(td["legs"], -100.0)
        raw[..., 0] = 100
        for arm in ("U2", "U3"):
            acts, _, forced = assign(td, raw, arm)
            self.assertTrue(forced.all())
            self.assertTrue(((acts >= 4).sum(1) == 1).all())
            nxt = env.step(td.set("action", acts))["next"]
            acts, _, forced = assign(nxt, raw, arm)
            self.assertFalse(forced.any())
            self.assertTrue((acts == 0).all())
            end = env.step(nxt.set("action", acts))["next"]
            self.assertTrue((end["clock"] > nxt["clock"]).all())

    def test_soc_gate_and_limit(self):
        env = UAVEDCSEnv(max_events=1)
        td = env.reset(generate(3, n=10, m=3))
        td["battery"][:, 0] = 0.49 * td["battery_max"][:, 0]
        td["action_mask"] = env.get_action_mask(td)
        self.assertTrue(td["action_mask"][:, 0, 4:].any(-1).all())
        raw = torch.full_like(td["legs"], -100.0)
        raw[..., 0] = 100
        acts, _, forced = assign(td, raw, "U4")
        self.assertTrue((acts[:, 0] == 0).all())
        self.assertTrue((acts[:, 1:] >= 4).all())
        self.assertFalse(forced.any())
        nxt = env.step(td.set("action", acts))["next"]
        self.assertTrue((nxt["failure"] == TIMEOUT).all())
        self.assertFalse(nxt["success"].any())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fifo_cuda_graph(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            inputs = (
                torch.randint(3, (64, 8), device="cuda"),
                torch.rand(64, 8, device="cuda", dtype=torch.float64),
                torch.rand(64, 8, device="cuda") > 0.4,
                torch.zeros(64, 8, device="cuda", dtype=torch.bool),
                torch.ones(64, 3, device="cuda", dtype=torch.long),
            )
            for _ in range(3):
                admit(*inputs)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = admit(*inputs)
            for _ in range(2):
                inputs[1].uniform_()
                graph.replay()
                torch.testing.assert_close(captured, admit(*inputs))
