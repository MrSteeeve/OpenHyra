import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.drive = nn.Linear(32, 4)
        self.gru = nn.GRUCell(40, 52)
        self.register_buffer(
            "retention", torch.tensor([0.85] * 4 + [0.985] * 4)
        )

    def _update(self, x, state):
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        h, trace = state.split((52, 8), dim=-1)
        u = self.drive(x).tanh().repeat(1, 2)
        innovation = u - trace
        r = self.retention.to(dtype=trace.dtype)
        next_trace = trace + (1 - r) * innovation
        next_h = self.gru(torch.cat((x, innovation), dim=-1), h.contiguous())
        return torch.cat((next_h, next_trace), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        context = self._update(x, state)
        return context, context

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        if x.size(1) == 0:
            return x.new_empty((x.size(0), 0, 60))
        state = None
        contexts = []
        for x_t in x.unbind(dim=1):
            state = self._update(x_t, state)
            contexts.append(state)
        return torch.stack(contexts, dim=1)
