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
        self.gru = nn.GRU(38, 54, batch_first=True)
        self.register_buffer(
            "flow_retention",
            torch.tensor([0.60, 0.75, 0.86, 0.925, 0.962, 0.980]),
        )

    def _flow_update(self, obs, dtype):
        direction = previous_flow(obs).to(dtype=dtype).sign()
        retention = self.flow_retention.to(dtype=dtype)
        weight = direction.abs() * (1.0 - retention)
        return 1.0 - weight, weight * direction

    @staticmethod
    def _scan(a, b):
        # Inclusive prefix composition of affine maps m -> a*m + b.
        # With zero initial memory, the prefix intercept is the trace.
        stride = 1
        length = b.size(1)
        while stride < length:
            a_right = a[:, stride:]
            b_next = b[:, stride:] + a_right * b[:, :-stride]
            a_next = a_right * a[:, :-stride]
            b = torch.cat((b[:, :stride], b_next), dim=1)
            a = torch.cat((a[:, :stride], a_next), dim=1)
            stride *= 2
        return b

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        a, b = self._flow_update(obs, x.dtype)
        trace = self._scan(a, b)
        h, _ = self.gru(torch.cat((x, trace), dim=-1))
        return torch.cat((h, trace), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        h_prev = state[:, :54]
        trace_prev = state[:, 54:]
        a, b = self._flow_update(obs, x.dtype)
        trace = a * trace_prev + b
        gru_input = torch.cat((x, trace), dim=-1).unsqueeze(1)
        _, h = self.gru(gru_input, h_prev.unsqueeze(0).contiguous())
        context = torch.cat((h[0], trace), dim=-1)
        return context, context
