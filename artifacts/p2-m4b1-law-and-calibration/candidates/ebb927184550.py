import torch
from torch import nn
from torch.nn import functional as F

from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    hidden_size = 44

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(36, self.hidden_size, batch_first=True)
        self.flow_readout = nn.Linear(4, 16)
        self.register_buffer(
            "retention", torch.tensor([0.55, 0.75, 0.93, 0.98])
        )

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        flow = previous_flow(obs).to(dtype=x.dtype)
        return x, flow

    def _context(self, hidden, summaries):
        return torch.cat(
            (hidden, self.flow_readout(summaries).tanh()), dim=-1
        )

    def sequence_context(self, obs):
        x, flow = self._inputs(obs)
        steps = x.size(1)
        if steps == 0:
            return x.new_empty((x.size(0), 0, 60))

        r = self.retention.to(dtype=x.dtype)
        # Conv1d cross-correlates: the newest observation gets lag zero.
        lag = torch.arange(steps - 1, -1, -1, device=x.device)
        kernels = (1.0 - r[:, None]) * r[:, None].pow(lag[None, :])
        causal_flow = F.pad(flow.transpose(1, 2), (steps - 1, 0))
        summaries = F.conv1d(causal_flow, kernels.unsqueeze(1)).transpose(1, 2)
        hidden, _ = self.gru(torch.cat((x, summaries), dim=-1))
        return self._context(hidden, summaries)

    def step_context(self, obs, state):
        x, flow = self._inputs(obs)
        if state is None:
            hidden = x.new_zeros((x.size(0), self.hidden_size))
            summaries = x.new_zeros((x.size(0), 4))
        else:
            hidden, summaries = state

        r = self.retention.to(dtype=x.dtype)
        next_summaries = r * summaries + (1.0 - r) * flow
        gru_input = torch.cat((x, next_summaries), dim=-1).unsqueeze(1)
        _, next_hidden = self.gru(gru_input, hidden.unsqueeze(0))
        next_hidden = next_hidden.squeeze(0)
        return (
            self._context(next_hidden, next_summaries),
            (next_hidden, next_summaries),
        )
