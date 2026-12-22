"""FIFO admission on device. Only already landed requests participate."""

import torch


def admit(station, arrival, queued, charging, plugs):
    # station: [B,M] zero-based, plugs: [B,K]. Non-station indices are ignored.
    ids = station.clamp(0, plugs.size(1) - 1)
    busy = torch.zeros_like(plugs).scatter_add_(1, ids, charging.long())
    free = (plugs - busy).gather(1, ids)
    # Stable sort resolves equal arrivals by UAV ID. Prefix counts are per station.
    order = arrival.masked_fill(~queued, torch.inf).argsort(dim=1, stable=True)
    positions = torch.arange(plugs.size(1), device=plugs.device)
    sorted_ids = ids.gather(1, order)
    members = sorted_ids[..., None] == positions
    ranks = members.cumsum(1).gather(2, sorted_ids[..., None]).squeeze(-1)
    rank = torch.zeros_like(order).scatter_(1, order, ranks)
    return queued & (rank <= free)
