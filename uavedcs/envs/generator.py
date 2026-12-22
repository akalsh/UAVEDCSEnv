"""Synthetic corridor instances. Parameters are simulation assumptions, not flight data."""

import torch
from tensordict import TensorDict


def generate(batch, n=12, m=3, seed=101, plugs=1, battery_scale=1.0):
    if min(batch, n, m, plugs, battery_scale) <= 0:
        raise ValueError("positive batch, task, fleet, charger and battery sizes required")
    rng = torch.Generator().manual_seed(seed)

    def uniform(size):
        return torch.rand(batch, size, generator=rng)

    # 0: private Wait token, 1: home, 2 and 3: public stations, 4+: pickups.
    hubs = torch.tensor([[0.0, 0.0], [0.0, 0.0], [-1250.0, 0.0], [1250.0, 0.0]])
    x = (uniform(n) * 2 - 1) * 2000
    y = (uniform(n) * 2 - 1) * 550
    locs = torch.cat((hubs.expand(batch, -1, -1), torch.stack((x, y), -1)), 1)
    capacity = (56 + 10 * uniform(m)) * battery_scale
    return TensorDict(
        dict(
            locs=locs,
            demand=0.35 + 0.65 * uniform(n),
            service=10 + 10 * uniform(n),
            speed=11 + 3 * uniform(m),
            empty=3.8 + 0.6 * uniform(m),
            payload_max=2.4 + uniform(m),
            battery_max=capacity,
            reserve=0.1 * capacity,
            # Home has dedicated bays; the two public stations have limited shared bays.
            plugs=torch.tensor([m, plugs, plugs]).expand(batch, -1).clone(),
            watts=torch.tensor([900.0, 750.0, 750.0]).expand(batch, -1).clone(),
        ),
        batch_size=[batch],
        device="cpu",
    )


def generate_plane(batch, n=60, m=10, seed=101, plugs=1, battery_scale=1.0):
    """Mixed clustered/uniform square, four shared sites. Preserve corridor fleet draws."""
    data = generate(batch, n, m, seed, plugs, battery_scale)
    # Use an independent geometry stream, not the stream for service and mass.
    rng = torch.Generator().manual_seed(seed ^ 0x52435F32)
    hubs = torch.tensor([[0., 0.], [0., 0.], [-1400., -1400.], [-1400., 1400.],
                         [1400., -1400.], [1400., 1400.]])
    clustered = round(.6 * n)
    centres = torch.rand(batch, 4, 2, generator=rng) * 5000 - 2500
    group = torch.randint(4, (batch, clustered, 1), generator=rng)
    near = centres.gather(1, group.expand(-1, -1, 2))
    near += 320 * torch.randn(batch, clustered, 2, generator=rng)
    # Reflect at the boundary rather than accumulating requests along the edges.
    near = 2800 - ((near + 2800).remainder(11200) - 5600).abs()
    scattered = torch.rand(batch, n - clustered, 2, generator=rng) * 5600 - 2800
    order = torch.rand(batch, n, generator=rng).argsort(1)
    xy = torch.cat((near, scattered), 1).gather(1, order[..., None].expand(-1, -1, 2))
    data['locs'] = torch.cat((hubs.expand(batch, -1, -1), xy), 1)
    data['plugs'] = torch.tensor([m] + [plugs] * 4).expand(batch, -1).clone()
    data['watts'] = torch.tensor([900.] + [750.] * 4).expand(batch, -1).clone()
    return data
