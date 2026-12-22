"""PARCO embeddings for pickup, plus joint action constraints shared by the pilots."""

import torch
from torch import nn
from .envs.events import HOME, WAIT, READY, CHARGING, QUEUING


class Init(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.embed = nn.Linear(10, dim)

    def forward(self, td):
        xy = td["locs"] / 2000
        k = td["plugs"].size(1)
        a = torch.arange(xy.size(1), device=xy.device)
        kind = torch.stack((a == WAIT, a == HOME, (a > HOME) & (a <= k), a > k), -1)
        tasks = torch.stack((td["demand"], td["service"] / 20), -1)
        hubs = torch.stack((td["plugs"] / 3, td["watts"] / 900), -1)
        return self.embed(
            torch.cat(
                (
                    xy,
                    kind.expand(xy.size(0), -1, -1),
                    nn.functional.pad(tasks, (0, 0, k + 1, 0)),
                    nn.functional.pad(hubs, (0, 0, 1, tasks.size(1))),
                ),
                -1,
            )
        )


class Context(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.embed = nn.Linear(dim * 2 + 11, dim)
        self.communicate = nn.TransformerEncoderLayer(
            dim, 4, 2 * dim, dropout=0.0, batch_first=True
        )

    def forward(self, embeddings, td):
        state = td["state"]
        busy = (state == QUEUING) | (state == CHARGING)
        idx = (td["target"] - 1).clamp(0, td["plugs"].size(1) - 1)
        occupancy = (
            torch.zeros_like(td["plugs"]).scatter_add_(1, idx, busy.long()) / td["plugs"]
        )
        congestion = occupancy[:, None] @ embeddings[:, 1 : 1 + occupancy.size(1)]
        cur = embeddings.gather(
            1, td["current_node"][..., None].expand(-1, -1, embeddings.size(2))
        )
        remaining = (~td["claimed"]).float().mean(1, keepdim=True)
        features = torch.stack(
            (
                td["speed"] / 14,
                td["empty"] / 5,
                td["load"] / td["payload_max"],
                td["payload_max"] / 3,
                td["battery"] / td["battery_max"],
                td["battery_max"] / 60,
                state == READY,
                state / 6,
                td["legs"][..., HOME] / 2000,
                remaining.expand_as(state),
                td["clock"].float().expand_as(state) / 1000,
            ),
            -1,
        )
        return self.communicate(
            self.embed(torch.cat((cur, congestion.expand_as(cur), features), -1))
        )


def build(dim=64):
    from parco.models.policy import PARCOPolicy

    return PARCOPolicy(
        env_name="uavedcs",
        embed_dim=dim,
        num_heads=4,
        num_encoder_layers=2,
        normalization="rms",
        use_final_norm=True,
        init_embedding=Init(dim),
        context_embedding=Context(dim),
    )


def _outbound_candidates(td, *, escape=False):
    mask = td["action_mask"].clone()
    first = td["plugs"].size(1) + 1
    node, promise = td["current_node"], td["commitment"]
    if escape:
        # Test physical reachability, not the task set left after reservations.
        stuck = (td["load"] > 0) & (node >= first) & mask[..., 2:first].any(-1)
        mask[..., WAIT] &= ~(stuck & ~mask[..., HOME] & ~mask[..., first:].any(-1))
    committed = promise != WAIT
    reserved = torch.zeros_like(mask[:, 0]).scatter_(1, promise, True)
    free = ~(td["claimed"] | reserved[:, first:])
    more = free.any(1, keepdim=True)

    # A reservation survives flight, queuing and charging. Only its owner
    # may dispatch to that pickup, and must do so as soon as it is ready.
    tasks = torch.arange(first, mask.size(-1), device=mask.device)
    mask[..., first:] &= torch.where(
        committed[..., None], promise[..., None] == tasks, free[:, None]
    )
    mask[..., HOME] &= ~committed

    # From home, a public stop needs a specific post-charge pickup. From a
    # pickup, allow recharging to continue working or to escape. From another
    # public station, allow only strictly shorter return chains to prevent cycles.
    cost = td["outbound_cost"].masked_fill(~free[:, None, None], torch.inf)
    stops = td["return_stops"]
    here = stops.gather(2, (node - HOME).clamp_max(first - 2)[..., None])
    closer = stops[..., 1:] < here
    need = ~mask[..., HOME]
    returning = torch.where(
        (node >= first)[..., None], (more | need)[..., None], need[..., None] & closer
    )
    mask[..., 2:first] &= ~committed[..., None] & torch.where(
        (node == HOME)[..., None], torch.isfinite(cost.amin(-1)), returning
    )
    mask[..., WAIT] &= (more & ~committed) | ~mask[..., 1:].any(-1)
    return mask, cost


def candidate_mask(td):
    if "commitment" in td.keys():
        return _outbound_candidates(td)[0]
    # Common pilot search restriction, not a physics rule: no recreational
    # station hops from full hubs. Direct home is preferred at end of duty.
    mask = td["action_mask"].clone()
    first = td["plugs"].size(1) + 1
    at_task = td["current_node"] >= first
    more = ~td["claimed"].all(1, keepdim=True)
    mask[..., 2:first] &= (
        (at_task & more) | (~mask[..., HOME] & (td["current_node"] != HOME))
    )[..., None]
    # A returning agent with no remaining work should not loiter.
    mask[..., WAIT] &= more | ~mask[..., 1:].any(-1)
    return mask


def choose(scores, allowed, sample):
    lp = scores.masked_fill(~allowed, -torch.inf).log_softmax(-1)
    rank = lp.detach()
    if sample:
        rank = rank - torch.empty_like(lp).exponential_().log()
    a = rank.argmax(-1)
    return a, lp.gather(-1, a[..., None]).squeeze(-1)


def neural_scores(td, raw):
    # Same weak geometric prior for all three randomly initialized policies.
    first = td["plugs"].size(1) + 1
    scores = 4 * torch.tanh(raw / 4) - td["legs"] / 1200
    scores[..., WAIT] = 4 * torch.tanh(raw[..., WAIT] / 4) - 2
    scores[..., 1:first] -= 1.5
    return scores


def assign(td, raw, arm, sample=False, *, permutation=None, record=None, escape=False):
    first = td["plugs"].size(1) + 1
    outbound = "commitment" in td.keys()
    if escape and not outbound:
        raise ValueError("Escape requires outbound U4")
    if outbound:
        if arm != "U4":
            raise ValueError("outbound commitments require U4")
        mask, cost = _outbound_candidates(td, escape=escape)
        home = td["current_node"] == HOME
        reservations = []
    else:
        mask = candidate_mask(td)
    b, m, l = mask.shape
    device = mask.device
    if arm in ("U0", "U1"):
        costs = td["legs"] if arm == "U0" else 100 * td["leg_wh"]
        scores = -costs.clone()
        scores[..., WAIT] = -1e7
        scores[..., first:] += 1e5
        if arm == "U1":
            idx = (td["target"] - 1).clamp(0, first - 2)
            busy = (td["state"] == CHARGING) | (td["state"] == QUEUING)
            pressure = (
                torch.zeros_like(td["plugs"]).scatter_add_(1, idx, busy.long()) / td["plugs"]
            )
            scores[..., 1:first] -= 1000 * pressure[:, None]
            scores[..., 2:first] -= 600 * (td["load"] / td["payload_max"])[..., None]
    else:
        scores = neural_scores(td, raw)
    if arm == "U2":
        # Independent proposals. Highest probability wins a contested task;
        # ties go to lower IDs. Only pickup nodes are exclusive.
        a, ll = choose(scores, mask, sample)
        p = ll.detach()
        best = torch.full_like(scores[:, 0], -torch.inf).scatter_reduce_(1, a, p, "amax")
        ids = torch.arange(m, device=device).expand(b, -1)
        tied = torch.where(p == best.gather(1, a), ids, m)
        winner = torch.full((b, l), m, device=device, dtype=torch.long).scatter_reduce_(
            1, a, tied, "amin"
        )
        a = a.masked_fill((a >= first) & (ids != winner.gather(1, a)), WAIT)
    else:
        taken = torch.zeros_like(mask[:, 0])
        actions, probs = [None] * m, [None] * m
        if sample and permutation is None:
            if outbound:
                permutation = torch.rand(m, device=device).argsort()
            else:
                permutation = torch.randperm(m, device="cpu").to(device)
        gate = td["battery"] >= 0.5 * td["battery_max"]
        allowed = mask
        if permutation is not None:
            allowed = mask.index_select(1, permutation)
            scores = scores.index_select(1, permutation)
            gate = gate.index_select(1, permutation)
            if outbound:
                cost = cost.index_select(1, permutation)
                home = home.index_select(1, permutation)
        conditional = []
        for j in range(m):  # conditional policy only; no queue operations here
            ok = allowed[:, j] & ~taken
            if outbound:
                # Earlier agents may have taken the best task, or the last one.
                # Re-select the best remaining task independently for each site.
                best, task = cost[:, j].masked_fill(taken[:, None, first:], torch.inf).min(-1)
                ok[:, 2:first] &= ~home[:, j, None] | torch.isfinite(best)
                work = ok[:, first:].any(1) | (home[:, j] & ok[:, 2:first].any(1))
                ok[:, WAIT] &= ~(gate[:, j] & work)
                reserve = (task + first).masked_fill(~home[:, j, None], WAIT)
                reservations.append(nn.functional.pad(reserve, (2, l - first)))
            elif arm == "U4":
                ok[:, WAIT] &= ~(gate[:, j] & ok[:, first:].any(1))
            if record is not None:
                conditional.append(ok)
            act, probs[j] = choose(scores[:, j], ok, sample)
            if outbound:
                reserved = reservations[j].gather(1, act[:, None]).squeeze(1)
                # Mark the pickup, never the shared station. WAIT is not exclusive.
                pickup = torch.where(act >= first, act, reserved)
                taken.scatter_(1, pickup[:, None], (pickup >= first)[:, None])
            else:
                taken.scatter_(1, act[:, None], (act >= first)[:, None])
            actions[j] = act
        a, ll = torch.stack(actions, 1), torch.stack(probs, 1)
        if permutation is not None:
            inverse = permutation.argsort()
            a = a.index_select(1, inverse)
        if record is not None:
            # Keep proposals before the all-Wait projection for on-policy replay.
            cond = torch.stack(conditional, 1)
            record["allowed"] = (
                cond.index_select(1, inverse) if permutation is not None else cond
            )
            record["proposed"] = a
    # Joint safety projection on proposals, independent of network parameters.
    # Only an otherwise all-Wait row with NO pending event needs a forced move.
    stall = (a == WAIT).all(1) & ~torch.isfinite(td["due"]).any(1) & ~td["done"][:, 0]
    real = mask[..., 1:]
    stalled_cost = td["legs"][..., 1:] + 10000 * (torch.arange(1, l, device=device) < first)
    best = stalled_cost.masked_fill(~real, torch.inf).flatten(1).argmin(1)
    forced = stall & real.flatten(1).any(1)
    projected = torch.zeros_like(a).scatter_(
        1, (best // (l - 1))[:, None], (1 + best % (l - 1))[:, None]
    )
    a = torch.where(forced[:, None], projected, a)
    if outbound:
        # Projected station moves need a reservation too. In an all-Wait row
        # the conditional tables above still contain every eligible pickup.
        table = torch.stack(reservations, 1)
        if permutation is not None:
            table = table.index_select(1, inverse)
        new = table.gather(2, a[..., None]).squeeze(-1)
        # Keep the tensor address stable for captured event-step replay. Wait
        # preserves a busy owner's promise; dispatch to the pickup clears it.
        promise = td["commitment"]
        promise.copy_(torch.where(a == WAIT, promise, new))
    return a, ll.sum(1), forced
