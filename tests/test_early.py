"""CPU-only checks for early checkpoint diagnostics; no checkpoint required."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import uav_early as early


class UniformDecoder:
    def pre_decoder_hook(self, td, env, hidden):
        return td, None, None

    def __call__(self, td, cache):
        return torch.zeros_like(td["legs"]), None


class DummyModel:
    decoder = UniformDecoder()

    def encoder(self, td):
        return None, None


class EarlyTests(unittest.TestCase):
    def test_frozen_grid(self):
        self.assertEqual(len(early.grid()), 13)
        self.assertEqual(len(set(early.jobs())), 13 * (1 + 3 * len(early.DRAWS)))
        for label in early.grid():
            self.assertEqual(
                [d for k, m, d in early.jobs() if k == label and m == "GF"], [0]
            )

    def test_conditional_mask_and_projection(self):
        td = early.UAVEDCSEnv().reset(early.generate(1, 3, 3))
        allowed = torch.zeros_like(td["action_mask"])
        allowed[0, 0, 0] = True  # no choice
        allowed[0, 1:, [1, 4]] = True
        td["state"][0, 2] = 1  # busy: exclude even with a synthetic nontrivial mask
        td["legs"].zero_()
        td["legs"][0, 1, 4] = 1800  # equal scores with the home prior
        a = torch.tensor([[0, 1, 0]])
        rec = {"proposed": torch.tensor([[0, 4, 0]]), "allowed": allowed}
        record = early.proposal_stats(td, torch.zeros_like(td["legs"]), rec, a, a, 5)
        self.assertEqual(record["uav"].tolist(), [1])
        self.assertEqual(record["n_task"].item(), 1)
        self.assertAlmostEqual(record["p_home"].item(), 0.5)
        self.assertAlmostEqual(record["entropy"].item(), np.log(2))
        self.assertEqual(record["proposed"].item(), 4)
        self.assertEqual(record["action"].item(), 1)
        self.assertEqual(record["p_gap"].item(), 0)

    def test_draws_and_orders(self):
        data = early.generate(6, 8, 3)

        def run(mode):
            return early.rollout(data, DummyModel(), mode, 71)[:2]

        a, sp = run("SP")
        a2, sp2 = run("SP")
        np.testing.assert_array_equal(a, a2)
        np.testing.assert_array_equal(sp, sp2)
        _, gp = run("GP")
        n = min(len(sp), len(gp))
        np.testing.assert_array_equal(sp[:n], gp[:n])
        _, sf = run("SF")
        np.testing.assert_array_equal(sf, np.tile(np.arange(3), (len(sf), 1)))
        # The no-permutation path in the original greedy decoder is the control.
        from uav_pilot import simulate

        trace = []
        simulate(early.UAVEDCSEnv(), data, "U4", model=DummyModel(), trace=trace)
        np.testing.assert_array_equal(run("GF")[0], torch.stack(trace, 1).numpy())

    def test_sortie_count_and_padding(self):
        count = torch.tensor([[1, 1, 1, 1]])
        after = early.update_picked(count, torch.tensor([[0, 1, 3, 4]]), 4)
        self.assertEqual(after.tolist(), [[1, 0, 1, 2]])
        a = np.zeros((3, 4, 2), int)
        b = np.zeros((3, 5, 2), int)
        self.assertEqual(early.compare_actions(a, b)["action_diffs"], 0)
        b[1, 2:, 1] = 1
        self.assertEqual(
            early.compare_actions(a, b),
            {"action_diffs": 3, "cases_changed": 1, "first_diff_event": 2},
        )

    def test_all_singletons_retained_and_tt_loss_is_count_only(self):
        data = early.generate(1, 2, 1)
        data["locs"][0, 4:] = torch.tensor([[100.0, 0.0], [200.0, 0.0]])

        def fly(route):
            env = early.UAVEDCSEnv()
            td = env.reset(data)
            plan = iter(route)
            trace = []
            while not td["done"].all():
                a = next(plan) if td["state"].item() == early.READY else 0
                trace.append(a)
                td = env.step(td.set("action", torch.tensor([[a]])))["next"]
            self.assertTrue(td["success"].item())
            td["rounds"] = td["forced"] = torch.zeros(1)
            rows = {k: v.numpy() for k, v in early.metrics(td).items()}
            return early.account(data, np.array(trace)[None, :, None], rows)

        short = fly([4, 1, 5, 1])
        long = fly([4, 5, 1])
        self.assertEqual(short["singletons"].item(), 2)
        self.assertTrue(np.isnan(short["TT_mean_km"]).all())
        self.assertAlmostEqual(short["km"].item(), 0.6)
        diff = early.deltas(short, long)
        self.assertAlmostEqual(diff["km"].item(), 0.2)
        self.assertEqual(diff["length_TT_km"].item(), 0)
        self.assertAlmostEqual(diff["physical_count_TT_km"].item(), -0.1)
        self.assertEqual(early.deltas(short, short)["sortie_count_km"].item(), 0)

    def test_common_uses_case_means_not_reference_actions(self):
        case = np.array([0, 0, 0, 0, 1, 1, 1])
        z = {
            "case": case,
            "node": np.array([1, 4, 4, 5, 1, 4, 5]),
            "picked": np.array([0, 1, 1, 2, 0, 1, 2]),
            "n_task": np.ones(len(case)),
            "home_legal": np.ones(len(case), dtype=bool),
            "argmax": np.where(case, 1, 4),
            "proposed": np.full(len(case), 4),
            "p_home": np.where(case, 0.7, 0.1),
        }
        for key in (
            "p_gap",
            "p_best_task",
            "p_wait",
            "p_public",
            "entropy",
            "p_task",
            "p_top",
        ):
            z[key] = np.zeros(len(case))
        stats = early.decision_means(z, 2, common_state=True)
        self.assertNotIn("after_one_actual_home", stats)
        np.testing.assert_array_equal(stats["after_one_n"], [2, 1])
        np.testing.assert_array_equal(stats["after_one_agree_reference"], [1, 0])
        self.assertAlmostEqual(stats["after_one_p_home"].mean(), 0.4)

    def test_paired_means_not_best_of_or_independent_baselines(self):
        labels = dict(early.groups())["M100"]
        base = np.array([3.0, 6.0])
        rows = {(early.BASE, "GF"): [{"x": base}]}
        for i, name in enumerate(labels):
            rows[name, "SP"] = [{"x": base + i + k} for k in (1, 7)]
        effects = list(early.pairs(rows, ("M100", "SP"), ("U4", "GF")))
        self.assertEqual(len(effects), 3)
        for i, delta in enumerate(effects):
            np.testing.assert_array_equal(delta["x"], [4 + i, 4 + i])
        with self.assertRaises(ValueError):
            list(early.matched([1, 2], [1, 2, 3]))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
