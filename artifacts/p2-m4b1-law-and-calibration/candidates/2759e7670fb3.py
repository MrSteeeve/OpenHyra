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
            "flow_retention", torch.tensor([0.50, 0.80, 0.94, 0.98])
        )
        # 23,116 trainable parameters with the inherited B0 heads.

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        r = self.flow_retention.to(dtype=x.dtype)
        flow = previous_flow(obs).to(dtype=x.dtype).tanh()
        return x, (1.0 - r) * flow, r

    @staticmethod
    def _scan_traces(update, retention):
        # At each pass, double the length of each causal partial sum.
        # Zero initial state; no division by small retention powers.
        traces = update
        span = 1
        decay = retention
        length = update.size(1)
        while span < length:
            tail = traces[:, span:] + decay * traces[:, :-span]
            traces = torch.cat((traces[:, :span], tail), dim=1)
            decay = decay.square()
            span *= 2
        return traces

    def sequence_context(self, obs):
        x, update, r = self._inputs(obs)
        if x.size(1) == 0:
            return x.new_zeros((x.size(0), 0, 60))
        traces = self._scan_traces(update, r)
        hidden, _ = self.gru(torch.cat((x, traces), dim=-1))
        return torch.cat((hidden, traces), dim=-1)

    def step_context(self, obs, state):
        x, update, r = self._inputs(obs)
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        traces = r * state[:, 56:] + update
        gru_input = torch.cat((x, traces), dim=-1).unsqueeze(1)
        _, hidden = self.gru(gru_input, state[:, :56].unsqueeze(0).contiguous())
        context = torch.cat((hidden[0], traces), dim=-1)
        return context, context
