"""Deterministic event transitions. Each batch row has its own physical clock."""

import torch
from .charging import admit

READY, FLYING, SERVICING, QUEUING, CHARGING, UNLOADING, SLEEPING = range(7)
WAIT, HOME = 0, 1


def dispatch(td, actions, live):
    first = td["plugs"].size(1) + 1
    ready = (td["state"] == READY) & live
    fly = ready & (actions != WAIT)
    sleep = ready & ~fly
    td["state"] = torch.where(fly, FLYING, torch.where(sleep, SLEEPING, td["state"]))
    td["target"] = torch.where(fly, actions, td["target"])
    td["claimed"] = td["claimed"] | (td["claims"] > 0) & live
    dist = td["legs"].gather(2, actions[..., None]).squeeze(-1)
    wh = td["leg_wh"].gather(2, actions[..., None]).squeeze(-1)
    td["due"] = torch.where(fly, td["clock"] + dist / td["speed"], td["due"])
    td["leg_cost"] = torch.where(fly, wh, td["leg_cost"])
    td["leg_length"] = torch.where(fly, dist, td["leg_length"])
    td["decisions"] = td["decisions"] + ready.sum(-1, keepdim=True)
    td["pickups"] = td["pickups"] + ((actions >= first) & fly).sum(-1, keepdim=True)
    td["waits"] = td["waits"] + sleep.long()


def advance(td, live):
    now = td["clock"]
    due, state, node = td["due"], td["state"], td["target"]
    tick = torch.where(live, due.amin(1, keepdim=True), now)
    wake = live & (state == SLEEPING)
    td["idle_s"] = td["idle_s"] + (tick - now) * wake
    td["clock"] = tick
    event = live & (due == tick)
    arrival = event & (state == FLYING)
    served = event & (state == SERVICING)
    charged = event & (state == CHARGING)
    unloaded = event & (state == UNLOADING)
    first = td["plugs"].size(1) + 1
    task = arrival & (node >= first)
    home = arrival & (node == HOME)
    station = arrival & (node > HOME) & (node < first)
    cid = (node - first).clamp_min(0)
    load = td["load"] + td["demand"].gather(1, cid) * served
    delivery = (unloaded & (load > 0)).any(1, keepdim=True)
    td["delivery_s"] = torch.where(delivery, tick, td["delivery_s"])
    td["last_charge_s"] = torch.where(charged.any(1, keepdim=True), tick, td["last_charge_s"])
    td["delivered"] = td["delivered"] + load * unloaded
    td["load"] = load.masked_fill(unloaded, 0.0)
    td["completed"] = td["completed"] | (
        torch.zeros_like(td["completed"], dtype=torch.long).scatter_add_(1, cid, served.long())
        > 0
    )
    td["current_node"] = torch.where(arrival, node, td["current_node"])
    td["distance"] = td["distance"] + td["leg_length"] * arrival
    td["flight_wh"] = td["flight_wh"] + td["leg_cost"] * arrival
    td["service_wh"] = td["service_wh"] + td["service_cost"] * served
    battery = td["battery"] - td["leg_cost"] * arrival - td["service_cost"] * served
    td["battery"] = torch.where(charged, td["battery_max"], battery)
    td["service_cost"] = torch.where(
        task, td["hover_wh"].gather(2, cid[..., None]).squeeze(-1), td["service_cost"]
    )
    # Landing at home always unloads. A final delivery need not recharge for a new sortie.
    request = station | (unloaded & ~td["claimed"].all(1, keepdim=True))
    td["arrival"] = torch.where(request, tick, td["arrival"])
    queued = ((state == QUEUING) | request) & live
    busy = (state == CHARGING) & ~charged
    start = admit(node - 1, td["arrival"], queued, busy, td["plugs"])
    watts = td["watts"].gather(1, (node - 1).clamp(0, first - 2))
    duration = 3600 * (td["battery_max"] - td["battery"]) / (0.9 * watts)
    td["queue_s"] = td["queue_s"] + (tick - now) * ((state == QUEUING) & live)
    td["charge_s"] = td["charge_s"] + (tick - now) * ((state == CHARGING) & live)
    td["charges"] = td["charges"] + start.long()
    td["public_charges"] = td["public_charges"] + (start & (node != HOME)).long()
    state = torch.where(event | wake, READY, state)
    state = torch.where(home, UNLOADING, torch.where(task, SERVICING, state))
    state = torch.where(queued, QUEUING, state)
    td["state"] = torch.where(start, CHARGING, state)
    due = due.masked_fill(event, torch.inf)
    due = torch.where(task, tick + td["service"].gather(1, cid), due)
    due = torch.where(home, tick + 15.0, due)
    td["due"] = torch.where(start, tick + duration, due)
    td["events"] = td["events"] + live.long()
