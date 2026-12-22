"""Independent event traces and scalar oracles for the batched pickup simulator."""

import random
import sys
import unittest
from pathlib import Path

import torch

# Isolated unittest discovery adds tests/, not the project root, to sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uavedcs import UAVEDCSEnv, generate
from uavedcs.envs.charging import admit
from uavedcs.envs.env import DEADLOCK, INVALID
from uavedcs.envs.events import (
    CHARGING,
    FLYING,
    HOME,
    QUEUING,
    READY,
    SERVICING,
    UNLOADING,
    WAIT,
)


def reference_admit(stations, times, queued, busy, capacities):
    """Allocate each station's spare plugs using ordinary Python FIFO lists."""
    result = [False] * len(stations)
    for station, capacity in enumerate(capacities):
        members = [i for i, s in enumerate(stations) if s == station]
        occupied = sum(busy[i] for i in members)
        line = sorted((times[i], i) for i in members if queued[i])
        for _, i in line[: max(0, capacity - occupied)]:
            result[i] = True
    return result


class GeneratorTests(unittest.TestCase):
    def test_seed_and_parameters(self):
        before = torch.random.get_rng_state()
        data = generate(2, n=5, m=4, seed=37, plugs=2)
        again = generate(2, n=5, m=4, seed=37, plugs=2)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        for key in data.keys():
            self.assertTrue(torch.equal(data[key], again[key]), key)
        self.assertEqual(data["locs"].shape, (2, 9, 2))
        self.assertEqual(data["plugs"].tolist(), [[4, 2, 2]] * 2)
        scaled = generate(2, n=5, m=4, seed=37, battery_scale=0.5)
        for key in ("battery_max", "reserve"):
            torch.testing.assert_close(scaled[key], data[key] / 2)
        for key in ("batch", "n", "m", "plugs", "battery_scale"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                generate(**{"batch": 1, key: 0})


class EventCases:
    def setUp(self):
        self.env = UAVEDCSEnv()

    def instance(self, batch=1, m=1, tasks=(600,), hubs=(-900, 900), plugs=1):
        data = generate(batch, n=len(tasks), m=m, plugs=plugs)
        data["locs"].zero_()
        data["locs"][:, 2:, 0] = torch.tensor((*hubs, *tasks))
        for key, value in dict(
            speed=10,
            empty=4,
            payload_max=5,
            battery_max=30,
            reserve=3,
            demand=1,
            service=18,
            watts=800,
        ).items():
            data[key].fill_(value)
        return data.to(self.device)

    def step(self, td, *rows):
        td["action"] = torch.tensor(rows, device=self.device)
        return self.env.step(td)["next"]

    def check(self, td, key, expected):
        actual = td[key]
        torch.testing.assert_close(
            actual,
            actual.new_tensor(expected),
            rtol=1e-6,
            atol=1e-5,
            msg=lambda msg: f"{key}: {msg}",
        )

    def test_admit_against_fifo(self):
        rng = random.Random(731)
        for fleet, count in ((1, 1), (7, 3), (29, 5)):
            rows = []
            for _ in range(48):
                capacities = [rng.randint(1, 3) for _ in range(count)]
                stations = [rng.randrange(count) for _ in range(fleet)]
                times = [float(rng.randrange(4)) for _ in stations]
                status = rng.choices(["queue", "busy", "other"], weights=[6, 2, 2], k=fleet)
                queued = [s == "queue" for s in status]
                busy = [s == "busy" for s in status]
                for i, s in enumerate(status):
                    if s == "other":
                        stations[i] = count + 2  # flying to a pickup, not a charger
                rows.append((stations, times, queued, busy, capacities))
            expected = [reference_admit(*row) for row in rows]
            args = [torch.tensor(col, device=self.device) for col in zip(*rows)]
            actual = admit(*args)
            self.assertEqual(actual.dtype, torch.bool)
            self.assertEqual(actual.tolist(), expected)

    def test_simultaneous_station_arrivals_and_releases(self):
        # Five equal arrivals at station 2, one at station 3. ID breaks ties
        # locally. A 900 m flight uses 344 W * 90 s = 8.6 Wh; refill at
        # 0.9 * 800 W takes exactly 43 s, including for subsequent admissions.
        td = self.env.reset(self.instance(m=6, plugs=2))
        td = self.step(td, [2, 2, 3, 2, 2, 2])
        self.check(td, "clock", [[90]])
        self.check(td, "state", [[CHARGING, CHARGING, CHARGING, QUEUING, QUEUING, QUEUING]])
        self.check(td, "battery", [[21.4] * 6])
        td = self.step(td, [WAIT] * 6)
        self.check(td, "clock", [[133]])
        self.check(td, "state", [[READY, READY, READY, CHARGING, CHARGING, QUEUING]])
        td = self.step(td, [WAIT] * 6)
        self.check(td, "state", [[READY] * 5 + [CHARGING]])
        td = self.step(td, [WAIT] * 6)
        self.check(td, "clock", [[219]])
        self.check(td, "queue_s", [[0, 0, 0, 43, 43, 86]])
        self.check(td, "charge_s", [[43] * 6])
        self.check(td, "idle_s", [[86, 86, 86, 43, 43, 0]])
        self.check(td, "public_charges", [[1] * 6])
        self.check(td, "battery", [[30] * 6])
        self.check(td, "failure", [[0]])

    def test_wait_jumps_to_next_event_not_next_decision(self):
        td = self.env.reset(self.instance(m=3, tasks=(100, 500)))
        td = self.step(td, [4, 5, WAIT])
        self.check(td, "clock", [[10]])
        self.check(td, "state", [[SERVICING, FLYING, READY]])
        self.check(td, "claimed", [[True, True]])
        self.check(td, "completed", [[False, False]])
        self.assertFalse(td["action_mask"][0, :2, 1:].any())
        self.assertFalse(td["action_mask"][0, 2, 4:].any())
        td = self.step(td, [WAIT] * 3)
        self.check(td, "clock", [[28]])
        self.check(td, "state", [[READY, FLYING, READY]])
        self.check(td, "completed", [[True, False]])
        td = self.step(td, [WAIT] * 3)
        self.check(td, "clock", [[50]])
        self.check(td, "idle_s", [[22, 0, 50]])
        self.check(td, "waits", [[1, 0, 3]])
        self.check(td, "state", [[READY, SERVICING, READY]])

    def test_mixed_deadlocked_invalid_and_live_rows(self):
        data = self.instance(batch=4, m=2)
        data["locs"][3, 4, 0] = 200
        td = self.env.reset(data)
        td = self.step(td, [WAIT, WAIT], [4, 4], [4, WAIT], [WAIT, 4])
        self.check(td, "failure", [[DEADLOCK], [INVALID], [0], [0]])
        self.check(td, "done", [[True], [True], [False], [False]])
        self.check(td, "clock", [[0], [0], [60], [20]])
        self.check(td, "claimed", [[False], [False], [True], [True]])
        self.assertFalse(td["action_mask"][:2, :, 1:].any())
        td = self.step(td, *([[WAIT, WAIT]] * 4))
        td = self.step(td, [WAIT, WAIT], [WAIT, WAIT], [HOME, WAIT], [WAIT, HOME])
        td = self.step(td, *([[WAIT, WAIT]] * 4))
        self.check(td, "events", [[0], [0], [4], [4]])
        self.check(td, "success", [[False], [False], [True], [True]])
        self.check(td, "failure", [[DEADLOCK], [INVALID], [0], [0]])
        self.check(td, "reward", [[-10000], [-10000], [-153], [-73]])

    def test_invalid_busy_reclaim_and_out_of_bounds(self):
        for actions in ([HOME, WAIT], [WAIT, 4], [WAIT, -1], [WAIT, 6]):
            with self.subTest(actions=actions):
                td = self.env.reset(self.instance(m=2, tasks=(100, 500)))
                td = self.step(td, [4, WAIT])
                td = self.step(td, actions)
                self.check(td, "failure", [[INVALID]])
                self.check(td, "done", [[True]])
                self.check(td, "clock", [[10]])
                self.check(td, "claimed", [[True, False]])
                self.check(td, "completed", [[False, False]])

    def test_loaded_flight_station_and_explicit_home_unload(self):
        td = self.env.reset(self.instance())
        # Empty flight: 344 W. Hover before loading: 304 W.
        outward = 344 * 60 / 3600
        hover = 304 * 18 / 3600
        loaded_watts = 80 + 28 * 5**1.5 + 40
        td = self.step(td, [4])
        self.check(td, "flight_wh", [[outward]])
        self.check(td, "service_wh", [[0]])
        self.check(td, "load", [[0]])
        td = self.step(td, [WAIT])
        self.check(td, "battery", [[30 - outward - hover]])
        self.check(td, "service_wh", [[hover]])
        self.check(td, "completed", [[True]])
        self.check(td, "done", [[False]])
        td = self.step(td, [3])
        self.check(td, "state", [[CHARGING]])
        refill = (outward + hover + loaded_watts * 30 / 3600) * 3600 / 720
        td = self.step(td, [WAIT])
        self.check(td, "charge_s", [[refill]])
        self.check(td, "load", [[1]])
        self.check(td, "battery", [[30]])
        td = self.step(td, [HOME])
        self.check(td, "state", [[UNLOADING]])
        self.check(td, "load", [[1]])
        self.check(td, "delivered", [[0]])
        self.check(td, "done", [[False]])
        self.check(td, "flight_wh", [[outward + loaded_watts * 120 / 3600]])
        self.check(td, "battery", [[30 - loaded_watts * 90 / 3600]])
        td = self.step(td, [WAIT])
        self.check(td, "clock", [[60 + 18 + 30 + refill + 90 + 15]])
        self.check(td, "charges", [[1]])
        self.check(td, "delivered", [[1]])
        self.check(td, "load", [[0]])
        self.check(td, "success", [[True]])

    def test_escape_uses_post_pickup_mass_and_connected_stations(self):
        data = self.instance(batch=4, tasks=(500,))
        data["battery_max"].fill_(18)  # 15 Wh usable
        data["demand"][:, 0] = data["demand"].new_tensor([1, 4, 4, 6])
        # A 4 kg pickup can reach the nearby station at 900 m, but cannot
        # traverse 900 m loaded on a full battery, nor fly directly home.
        # In row 2 a chain of two 600 m legs makes escape possible instead.
        data["locs"][2, 2:, 0] = data["locs"].new_tensor([600, 1200, 1250])
        data["locs"][3, 4, 0] = 10  # energy is ample, but exceeds payload
        td = self.env.reset(data)
        self.assertEqual(td["action_mask"][:, 0, 4].tolist(), [True, False, True, False])


class CPUEvents(EventCases, unittest.TestCase):
    device = "cpu"


@unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
class CUDAEvents(EventCases, unittest.TestCase):
    device = "cuda"
