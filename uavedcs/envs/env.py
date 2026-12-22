"""TensorDict API for event-driven pickup. One step advances one event time per live row."""

import torch
from tensordict import TensorDict

from . import energy, events
from .events import READY, HOME

INVALID, DEADLOCK, UNSAFE, TIMEOUT = 1, 2, 3, 4


class UAVEDCSEnv:
    name = "uavedcs"

    def __init__(self, max_events=None, *, outbound=False, objective="system_s"):
        if objective not in ("system_s", "delivery_s"):
            raise ValueError("objective must be system_s or delivery_s")
        self.max_events = max_events
        self.outbound = outbound
        self.objective = objective

    def reset(self, data):
        td = data.clone(False)
        zeros = torch.zeros_like(td["speed"])
        td["state"] = torch.zeros_like(zeros, dtype=torch.long)
        td["current_node"] = td["target"] = torch.full_like(td["state"], HOME)
        td["battery"] = td["battery_max"].clone()
        td["due"] = torch.full_like(zeros, torch.inf, dtype=torch.float64)
        td["arrival"] = torch.zeros_like(td["due"])
        for key in (
            "load",
            "delivered",
            "distance",
            "flight_wh",
            "service_wh",
            "leg_cost",
            "service_cost",
            "leg_length",
        ):
            td[key] = zeros.clone()
        for key in ("charge_s", "queue_s", "idle_s"):
            td[key] = torch.zeros_like(td["due"])
        for key in ("charges", "public_charges", "waits"):
            td[key] = torch.zeros_like(td["state"])
        for key in ("claimed", "completed"):
            td[key] = torch.zeros_like(td["demand"], dtype=torch.bool)
        for key in ("events", "failure", "decisions", "pickups"):
            td[key] = torch.zeros_like(td["state"][:, :1])
        td["clock"] = torch.zeros_like(td["due"][:, :1])
        td["done"] = td["success"] = td["failure"] != 0
        for key in ("delivery_s", "last_charge_s", "system_s", "tail_s"):
            td[key] = torch.zeros_like(td["clock"])
        if self.outbound:
            td["commitment"] = torch.zeros_like(td["state"])
        energy.prepare(td)
        td["action_mask"] = self.get_action_mask(td)
        return td

    def get_action_mask(self, td):
        ready = (td["state"] == READY) & ~td["done"]
        ok = energy.feasibility(td) & ready[..., None]
        # Wait is a private no-op for busy/padded agents. Its joint precondition
        # cannot be represented by a set of independent per-UAV masks.
        return torch.cat((torch.ones_like(ok[..., :1]), ok), -1)

    def get_reward(self, td, actions=None):
        # Failed plans are not short successes. Training uses seconds / 1000.
        return -(td[self.objective][:, 0].float() + 10000 * (td["failure"][:, 0] != 0))

    def step(self, td):
        td = td.clone(False)
        first = td["plugs"].size(1) + 1
        n = td["demand"].size(1)
        a = td["action"]
        safe = a.clamp(0, first + n - 1)
        ok = td["action_mask"].gather(2, safe[..., None]).squeeze(-1) & (safe == a)
        claims = torch.zeros_like(td["demand"], dtype=torch.long).scatter_add_(
            1, (safe - first).clamp_min(0), (safe >= first).long()
        )
        td["claims"] = claims
        bad = ~ok.all(1, keepdim=True) | (claims > 1).any(1, keepdim=True)
        live = ~td["done"]
        failure = torch.where(live & bad, INVALID, td["failure"])
        active = live & ~bad
        events.dispatch(td, safe, active)
        next_time = td["due"].amin(1, keepdim=True)
        blocked = ~torch.isfinite(next_time) | (next_time <= td["clock"])
        failure = torch.where(active & blocked, DEADLOCK, failure)
        events.advance(td, active & ~blocked)
        unsafe = (td["battery"] < td["reserve"] - 1e-4) | (
            td["load"] > td["payload_max"] + 1e-5
        )
        failure = torch.where(live & unsafe.any(1, keepdim=True), UNSAFE, failure)
        home = (td["state"] == READY) & (td["current_node"] == HOME) & (td["load"] == 0)
        success = (
            home.all(1, keepdim=True) & td["completed"].all(1, keepdim=True) & (failure == 0)
        )
        limit = self.max_events or 10 * (n + a.size(1))
        failure = torch.where(
            (td["events"] >= limit) & ~success & (failure == 0), TIMEOUT, failure
        )
        td["failure"], td["success"] = failure, success
        td["done"] = success | (failure != 0)
        # Run to safe completion even when only the last material delivery is scored.
        td["system_s"] = td["clock"]
        td["tail_s"] = torch.where(success, td["clock"] - td["delivery_s"], 0.)
        td["action_mask"] = self.get_action_mask(td)
        td["reward"] = self.get_reward(td)[:, None] * td["done"]
        return TensorDict({"next": td}, batch_size=td.batch_size, device=td.device)
