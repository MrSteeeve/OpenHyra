import torch
from torch import nn

from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(36, 56, batch_first=True)
        self.register_buffer(
            "flow_retention", torch.tensor([0.75, 0.90, 0.97, 0.99])
        )

    def _flow_terms(self, obs, x):
        u = previous_flow(obs).to(dtype=x.dtype).tanh()
        r = self.flow_retention.to(dtype=x.dtype)
        return u * (1.0 - r), r

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        traces, decay = self._flow_terms(obs, x)
        length = x.size(1)
        if length == 0:
            return x.new_empty((x.size(0), 0, 60))

        # Inclusive causal scan. Each doubling composes adjacent affine
        # blocks; a block of length `stride` retains decay = r**stride.
        stride = 1
        while stride < length:
            traces = torch.cat(
                (
                    traces[:, :stride],
                    traces[:, stride:] + decay * traces[:, :-stride],
                ),
                dim=1,
            )
            decay = decay.square()
            stride *= 2

        hidden, _ = self.gru(torch.cat((x, traces), dim=-1))
        return torch.cat((hidden, traces), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        innovation, r = self._flow_terms(obs, x)
        if state is None:
            state = x.new_zeros((x.size(0), 60))

        traces = state[:, 56:] * r + innovation
        gru_input = torch.cat((x, traces), dim=-1).unsqueeze(1)
        _, hidden = self.gru(
            gru_input, state[:, :56].contiguous().unsqueeze(0)
        )
        context = torch.cat((hidden[0], traces), dim=-1)
        return context, context
