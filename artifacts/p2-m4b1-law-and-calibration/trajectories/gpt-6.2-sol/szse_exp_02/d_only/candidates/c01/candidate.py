import torch
from torch import nn
import torch.nn.functional as F

from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    HISTORY = 12
    GRU_WIDTH = 48

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(36, self.GRU_WIDTH, batch_first=True)
        self.trace_readout = nn.Linear(4, 12)

        # Delay-line slots are ordered oldest to newest.
        retention = torch.tensor([0.55, 0.72, 0.88, 0.97])
        ages = torch.arange(self.HISTORY - 1, -1, -1)
        kernel = retention[:, None].pow(ages[None, :])
        self.register_buffer(
            "flow_kernel", kernel / kernel.sum(dim=-1, keepdim=True)
        )

    def _flow(self, obs, x):
        return previous_flow(obs).to(dtype=x.dtype).tanh().squeeze(-1)

    def _traces(self, history):
        return F.linear(history, self.flow_kernel.to(dtype=history.dtype))

    def _context(self, hidden, traces):
        return torch.cat((hidden, self.trace_readout(traces).tanh()), dim=-1)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        flow = self._flow(obs, x)
        # Each window ends at the previous event already carried by obs[t].
        history = F.pad(flow, (self.HISTORY - 1, 0)).unfold(
            -1, self.HISTORY, 1
        )
        traces = self._traces(history)
        hidden, _ = self.gru(torch.cat((x, traces), dim=-1))
        return self._context(hidden, traces)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        flow = self._flow(obs, x)
        if state is None:
            hidden = x.new_zeros((x.size(0), self.GRU_WIDTH))
            history = x.new_zeros((x.size(0), self.HISTORY))
        else:
            hidden, history = state

        history = torch.cat((history[:, 1:], flow.unsqueeze(-1)), dim=-1)
        traces = self._traces(history)
        gru_input = torch.cat((x, traces), dim=-1).unsqueeze(1)
        _, next_hidden = self.gru(gru_input, hidden.unsqueeze(0))
        hidden = next_hidden[0]
        # 48 hidden + 12 delay-line scalars; 20,416 trainable parameters
        # relative to the supplied B0 count, with all four heads inherited.
        return self._context(hidden, traces), (hidden, history)
