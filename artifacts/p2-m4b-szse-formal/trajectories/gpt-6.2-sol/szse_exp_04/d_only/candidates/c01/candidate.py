import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRUCell(52, 40)
        self.trace_rate = nn.Parameter(torch.zeros(2, 10))

    def _depth(self, shares, dtype):
        logq = shares.to(dtype=dtype).clamp_min(0).log1p()
        return logq / (1.0 + logq)

    def _advance(self, x, depth, state):
        if state is None:
            h = x.new_zeros(x.size(0), 40)
            trace = depth
        else:
            h, trace = state

        # Read the signed deficit before incorporating current depth.
        pressure = (trace - depth) * (1.0 - depth)
        local = pressure.flatten(1)
        h = self.gru(torch.cat((x, local), dim=-1), h)
        rate = 0.05 + 0.45 * self.trace_rate.sigmoid()
        trace = trace + rate * (depth - trace)
        return torch.cat((h, local), dim=-1), (h, trace)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        depth = self._depth(obs.book_shares, x.dtype)
        return self._advance(x, depth, state)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        depth = self._depth(obs.book_shares, x.dtype)
        if x.size(1) == 0:
            return x.new_empty(x.size(0), 0, 60)
        state = None
        contexts = []
        for t in range(x.size(1)):
            context, state = self._advance(x[:, t], depth[:, t], state)
            contexts.append(context)
        return torch.stack(contexts, dim=1)
