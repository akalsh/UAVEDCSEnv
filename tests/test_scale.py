import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from ready_stats import windows
from uav_windows import ReleaseWindow
from uav_scale import generate, assign, UAVEDCSEnv
from uavedcs.policy import neural_scores
from uavedcs.envs.events import READY, FLYING, SERVICING


class ScaleTests(unittest.TestCase):
    def test_offline_excludes_launch_and_deduplicates(self):
        t = np.array([0, 1, 2, 6, 8])
        flags = np.array([[1, 1, 1], [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=bool)
        self.assertEqual(windows(t, flags, 0), 1.0)
        self.assertEqual(windows(t, flags, 5), 1.5)  # [1,6] and [8,13]
        self.assertEqual(windows(t, flags, 10), 3.0)

    def test_window_never_slides_or_delays_launch(self):
        hold = ReleaseWindow(5)
        td = UAVEDCSEnv().reset(generate(1, n=8, m=3))
        td["state"][:] = torch.tensor([[READY, FLYING, SERVICING]])
        td["due"][:] = torch.tensor([[torch.inf, 12.0, 14.0]])
        eligible = torch.tensor([[True, False, False]])
        self.assertFalse(hold(td, eligible).item())
        td["clock"].fill_(10)
        self.assertTrue(hold(td, eligible).item())
        td["clock"].fill_(12)
        td["state"][0, 1] = SERVICING
        td["due"][0, 1] = 16.0
        self.assertTrue(hold(td, eligible).item())
        td["clock"].fill_(14)
        td["due"][0, 2] = torch.inf
        self.assertFalse(hold(td, eligible).item())

    def test_replay_matches_conditional_gradients(self):
        td = UAVEDCSEnv().reset(generate(4, n=8, m=5))
        raw = torch.randn_like(td["legs"], requires_grad=True)
        saved = {}
        actions, lp, _ = assign(
            td, raw, "U4", True, permutation=torch.tensor([2, 0, 1, 4, 3]), record=saved
        )
        x = neural_scores(td, raw).masked_fill(~saved["allowed"], -torch.inf)
        replay = x.log_softmax(-1).gather(-1, saved["proposed"][..., None]).sum((1, 2))
        torch.testing.assert_close(replay, lp)
        torch.testing.assert_close(
            torch.autograd.grad(lp.sum(), raw)[0], torch.autograd.grad(replay.sum(), raw)[0]
        )
        for row in actions:
            self.assertEqual(row.unique().numel(), 5)
