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
            "flow_retention", torch.tensor([0.55, 0.80, 0.93, 0.98])
        )

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        r = self.flow_retention.to(dtype=x.dtype)
        flow = previous_flow(obs).to(dtype=x.dtype).tanh()
        return x, (1.0 - r) * flow, r

    def sequence_context(self, obs):
        x, traces, decay = self._inputs(obs)
        # Inclusive causal scan: at each round, add the preceding
        # block's accumulated contribution, discounted by its lag.
        lag = 1
        while lag < x.size(1):
            tail = traces[:, lag:] + decay * traces[:, :-lag]
            traces = torch.cat((traces[:, :lag], tail), dim=1)
            decay = decay.square()
            lag *= 2

        h, _ = self.gru(torch.cat((x, traces), dim=-1))
        return torch.cat((h, traces), dim=-1)

    def step_context(self, obs, state):
        x, innovation, r = self._inputs(obs)
        if state is None:
            state = x.new_zeros((x.size(0), 60))

        traces = r * state[:, 56:] + innovation
        gru_input = torch.cat((x, traces), dim=-1).unsqueeze(1)
        _, h = self.gru(gru_input, state[:, :56].contiguous().unsqueeze(0))
        context = torch.cat((h[0], traces), dim=-1)
        return context, context
