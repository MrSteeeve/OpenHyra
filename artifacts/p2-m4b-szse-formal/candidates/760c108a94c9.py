import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.event_embed = nn.Linear(4, 4)
        self.gru = nn.GRUCell(44, 44)
        self.register_buffer("retention", torch.tensor([0.80, 0.95, 0.99]))

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        e = obs.previous_event.to(dtype=x.dtype)
        flow = self.event_embed(e.sign() * e.abs().log1p()).tanh()
        ticks = obs.book_ticks[..., :, 0].to(dtype=torch.int64)
        depth = obs.book_shares[..., :, 0].to(dtype=x.dtype)
        depth = depth.clamp_min(0).log1p()
        return x, flow, ticks, depth

    def _update(self, x, flow, ticks, depth, state):
        if state is None:
            h = x.new_zeros(x.size(0), 44)
            traces = x.new_zeros(x.size(0), 3, 4)
            repair = torch.zeros_like(depth)
        else:
            h, traces, old_ticks, old_depth = state
            repair = (depth - old_depth).clamp_min(0).tanh()
            repair = repair * (ticks == old_ticks).to(dtype=x.dtype)

        g = repair.amax(dim=-1, keepdim=True)
        r = self.retention.to(dtype=x.dtype)
        fast = r[0] * (-g).exp() * traces[:, 0] + (1 - r[0]) * flow
        slow_r = r[None, 1:, None]
        slow = slow_r * traces[:, 1:] + (1 - slow_r) * flow[:, None, :]
        traces = torch.cat((fast[:, None, :], slow), dim=1)
        memory = traces.flatten(1)
        h = self.gru(torch.cat((x, memory), dim=-1), h)
        context = torch.cat((h, memory, repair, depth.tanh()), dim=-1)
        return context, (h, traces, ticks, depth)

    def step_context(self, obs, state):
        return self._update(*self._inputs(obs), state)

    def sequence_context(self, obs):
        x, flow, ticks, depth = self._inputs(obs)
        state = None
        contexts = []
        for t in range(x.size(1)):
            context, state = self._update(
                x[:, t], flow[:, t], ticks[:, t], depth[:, t], state
            )
            contexts.append(context)
        if not contexts:
            return x.new_empty(x.size(0), 0, 60)
        return torch.stack(contexts, dim=1)
