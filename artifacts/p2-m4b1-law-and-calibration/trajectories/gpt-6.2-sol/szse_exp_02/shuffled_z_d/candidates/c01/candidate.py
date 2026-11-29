import torch
from torch import nn
from torch.nn import functional as F

from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    lag_count = 16
    hidden_size = 44

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(36, self.hidden_size, batch_first=True)
        self.flow_readout = nn.Linear(4, 16)

        # Windows are ordered oldest to newest, with lag zero at the end.
        lag = torch.arange(self.lag_count, -1, -1, dtype=torch.float32)
        retention = torch.tensor([0.55, 0.75, 0.90, 0.97])
        kernels = retention[:, None].pow(lag[None, :])
        kernels = kernels / kernels.sum(dim=-1, keepdim=True)
        self.register_buffer("flow_kernels", kernels)

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        flow = previous_flow(obs).to(dtype=x.dtype).squeeze(-1)
        return x, flow

    def _summaries(self, windows):
        return F.linear(windows, self.flow_kernels.to(dtype=windows.dtype))

    def _context(self, hidden, summaries):
        return torch.cat((hidden, self.flow_readout(summaries).tanh()), dim=-1)

    def sequence_context(self, obs):
        x, flow = self._inputs(obs)
        if x.size(1) == 0:
            return x.new_empty((x.size(0), 0, 60))

        padded = F.pad(flow, (self.lag_count, 0))
        windows = padded.unfold(-1, self.lag_count + 1, 1)
        summaries = self._summaries(windows)
        hidden, _ = self.gru(torch.cat((x, summaries), dim=-1))
        return self._context(hidden, summaries)

    def step_context(self, obs, state):
        x, flow = self._inputs(obs)
        if state is None:
            hidden = x.new_zeros((x.size(0), self.hidden_size))
            history = x.new_zeros((x.size(0), self.lag_count))
        else:
            hidden, history = state

        window = torch.cat((history, flow.unsqueeze(-1)), dim=-1)
        summaries = self._summaries(window)
        gru_input = torch.cat((x, summaries), dim=-1).unsqueeze(1)
        _, next_hidden = self.gru(gru_input, hidden.unsqueeze(0))
        next_hidden = next_hidden.squeeze(0)
        next_history = window[:, 1:].contiguous()
        return self._context(next_hidden, summaries), (next_hidden, next_history)
