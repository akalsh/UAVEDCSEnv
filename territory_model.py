import torch
from torch import nn

from common import model


class Territory(nn.Module):
    def __init__(self, pol, arm):
        super().__init__()
        ctx = pol.decoder.context_embedding
        self.projection = nn.Linear(2, ctx.embed_dim, bias=False)
        nn.init.zeros_(self.projection.weight)
        self.gate = None
        if arm == "E6":
            self.gate = nn.Linear(ctx.embed_dim, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        ctx.project_context.register_forward_hook(self.inject)
        if self.gate is not None:
            ctx.register_forward_hook(self.condition)

    def reset(self, td):
        self.m = td["current_node"].shape[1]
        self.base = td["locs"][:, : self.m]
        self.offsets = torch.zeros_like(self.base)
        self.count = torch.zeros_like(self.base[:, :, :1])
        self.centroid = self.base

    def update(self, td, actions):
        new = ((actions >= self.m) & (actions != td["current_node"])).unsqueeze(-1)
        point = td["locs"].gather(1, actions.unsqueeze(-1).expand(-1, -1, 2))
        self.offsets = self.offsets + new * (point - self.base)
        self.count = self.count + new
        self.centroid = self.base + self.offsets / self.count.clamp_min(1)

    def inject(self, module, inputs, output):
        return output + self.projection(self.centroid - self.base)

    def condition(self, module, inputs, output):
        self.strength = self.gate(output)

    def margin(self, td):
        # Nearest other centroid minus own; do not include depot slots.
        d = torch.cdist(
            self.centroid, td["locs"][:, self.m :], compute_mode="donot_use_mm_for_euclid_dist"
        )
        vals, ids = d.topk(2, dim=1, largest=False)
        other = vals[:, :1].expand_as(d).clone().scatter_(1, ids[:, :1], vals[:, 1:2])
        return other - d

    def adjust(self, td, logits):
        if self.gate is None:
            return logits
        bias = self.strength * self.margin(td)
        return torch.cat([logits[:, :, : self.m], logits[:, :, self.m :] + bias], dim=-1)


def build(arm):
    assert arm in ["E5", "E6"]
    pol = model()
    pol.territory = Territory(pol, arm)
    return pol.cuda()
