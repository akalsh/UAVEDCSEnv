"""Flight and hover costs in Wh; distances in m, masses in kg, speed in m/s."""

import torch


def power(empty, load, speed):
    return 80 + 28 * (empty + load).pow(1.5) + 0.04 * speed**3


def wh_per_m(td, load):
    speed, empty = td["speed"], td["empty"]
    if load.ndim == 3:
        speed, empty = speed[..., None], empty[..., None]
    return power(empty, load, speed) / (3600 * speed)


def prepare(td):
    # Minimax path: bottleneck[s] is the smallest required full-battery range
    # along any chain from s to home. Valid because stations never unload.
    xy = td["locs"]
    k = td["plugs"].shape[1]
    d = torch.cdist(xy, xy, compute_mode="donot_use_mm_for_euclid_dist")
    td["distances"] = d
    paths = d[:, 1 : k + 1, 1 : k + 1]
    if "commitment" in td.keys():
        # Same minimax distance, retaining the threshold for each hop budget.
        # With zero diagonal, a path using fewer than the budget also counts.
        ranges = [paths[..., 0]]
        for _ in range(k - 2):
            ranges.append(torch.maximum(paths, ranges[-1][:, None]).amin(-1))
        td["return_ranges"] = torch.stack(ranges, -1)
        td["bottleneck"] = ranges[-1]
        td["outbound_cost"] = _outbound_cost(td, d[:, 1 : k + 1, k + 1 :])
        return
    for j in range(k):  # static geometry, once at reset; not a queue operation
        paths = torch.minimum(paths, torch.maximum(paths[:, :, j : j + 1], paths[:, j : j + 1]))
    td["bottleneck"] = paths[:, :, 0]


def _pickup_costs(td, load, usable):
    k = td["plugs"].size(1)
    post = load[..., None] + td["demand"][:, None]
    post_rate = wh_per_m(td, post)
    # Hover until pickup; the new payload is onboard for the escape leg.
    hover = power(td["empty"], load, 0)[..., None] * td["service"][:, None] / 3600
    viable = post_rate[..., None] * td["bottleneck"][:, None, None] <= usable[:, :, None, None]
    legs = td["distances"][:, None, k + 1 :, 1 : k + 1]
    escape = legs.masked_fill(~viable, torch.inf).amin(-1) * post_rate
    return post, hover, escape


def _outbound_cost(td, legs):
    # [batch, UAV, public station, pickup]. After a home departure and
    # full recharge, the same empty-load pickup test applies at every hub.
    load = torch.zeros_like(td["speed"])
    usable = td["battery_max"] - td["reserve"]
    post, hover, escape = _pickup_costs(td, load, usable)
    cost = legs[:, None] * wh_per_m(td, load)[..., None, None]
    feasible = cost + hover[:, :, None] + escape[:, :, None] <= usable[..., None, None]
    # A promise must remain executable after the same two debits as a real pickup.
    remaining = td["battery_max"][..., None, None] - cost - hover[:, :, None]
    feasible &= escape[:, :, None] <= remaining - td["reserve"][..., None, None]
    feasible &= (post <= td["payload_max"][..., None])[:, :, None] & (legs[:, None] > 0)
    direct, via = feasible[:, :, :1], feasible[:, :, 1:]
    distance = legs[:, None, 1:]
    # Prefer non-direct tasks, then nearest, then lowest ID. Don't detour
    # for a direct pickup unless charging brings the UAV closer to it.
    priority = distance + direct * legs.amax((1, 2))[:, None, None, None]
    return priority.masked_fill(~via | (direct & (distance >= legs[:, None, :1])), torch.inf)


def feasibility(td):
    k = td["plugs"].size(1)
    dist = td["distances"]
    current = td["current_node"]
    legs = dist.gather(1, current[..., None].expand(-1, -1, dist.size(-1)))
    load, usable = td["load"], td["battery_max"] - td["reserve"]
    rate = wh_per_m(td, load)
    leg_wh = legs * rate[..., None]
    available = (td["battery"] - td["reserve"])[..., None]
    hubs = slice(1, k + 1)
    tasks = slice(k + 1, None)
    bottleneck = td["bottleneck"][:, None]
    can_home = rate[..., None] * bottleneck <= usable[..., None]
    hub_ok = (leg_wh[..., hubs] <= available) & can_home & (legs[..., hubs] > 0)
    if "commitment" in td.keys():
        # Number of failed hop budgets: 0 for a direct return, 1 if one
        # intermediate stop is required, etc. Load is constant between hubs.
        required = rate[..., None, None] * td["return_ranges"][:, None]
        td["return_stops"] = (required > usable[..., None, None]).sum(-1)
    post, hover, escape = _pickup_costs(td, load, usable)
    task_ok = (post <= td["payload_max"][..., None]) & ~td["claimed"][:, None]
    task_ok &= leg_wh[..., tasks] + hover + escape <= available
    # Addition can round down even when the two event debits leave no legal
    # exit (float32). Keep the original test AND check the actual post-service SOC.
    remaining = td["battery"][..., None] - leg_wh[..., tasks] - hover
    task_ok &= escape <= remaining - td["reserve"][..., None]
    task_ok &= legs[..., tasks] > 0
    td["legs"], td["leg_wh"], td["hover_wh"] = legs, leg_wh, hover
    return torch.cat((hub_ok, task_ok), -1)
