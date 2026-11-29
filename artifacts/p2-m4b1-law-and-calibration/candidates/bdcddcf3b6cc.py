import torch
from torch import nn
import torch.nn.functional as F

from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    FLOW_HISTORY = 12
    MARK_HISTORY = 8
    GRU_WIDTH = 40

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.mark = nn.Linear(32, 1)
        nn.init.constant_(self.mark.bias, -2.0)
        self.gru = nn.GRU(39, self.GRU_WIDTH, batch_first=True)
        self.trace_readout = nn.Linear(7, 60 - self.GRU_WIDTH)

        self.register_buffer(
            "flow_kernel", self._kernel(self.FLOW_HISTORY, [0.55, 0.72, 0.88, 0.97])
        )
        self.register_buffer(
            "mark_kernel", self._kernel(self.MARK_HISTORY, [0.55, 0.78, 0.93])
        )

    @staticmethod
    def _kernel(length, retention):
        ages = torch.arange(length - 1, -1, -1)
        weights = torch.tensor(retention)[:, None].pow(ages[None, :])
        return weights / weights.sum(dim=-1, keepdim=True)

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        flow = previous_flow(obs).to(dtype=x.dtype).tanh().squeeze(-1)
        mark = self.mark(x).sigmoid().squeeze(-1)
        return x, flow, mark

    def _traces(self, flow_history, mark_history):
        flow = F.linear(flow_history, self.flow_kernel.to(dtype=flow_history.dtype))
        excitation = F.linear(
            mark_history, self.mark_kernel.to(dtype=mark_history.dtype)
        )
        return torch.cat((flow, excitation), dim=-1)

    def _context(self, hidden, traces):
        return torch.cat((hidden, self.trace_readout(traces).tanh()), dim=-1)

    def sequence_context(self, obs):
        x, flow, mark = self._inputs(obs)
        flow_history = F.pad(flow, (self.FLOW_HISTORY - 1, 0)).unfold(
            -1, self.FLOW_HISTORY, 1
        )
        mark_history = F.pad(mark, (self.MARK_HISTORY - 1, 0)).unfold(
            -1, self.MARK_HISTORY, 1
        )
        traces = self._traces(flow_history, mark_history)
        hidden, _ = self.gru(torch.cat((x, traces), dim=-1))
        return self._context(hidden, traces)

    def step_context(self, obs, state):
        x, flow, mark = self._inputs(obs)
        if state is None:
            batch = x.size(0)
            hidden = x.new_zeros((batch, self.GRU_WIDTH))
            flow_history = x.new_zeros((batch, self.FLOW_HISTORY))
            mark_history = x.new_zeros((batch, self.MARK_HISTORY))
        else:
            hidden, flow_history, mark_history = state

        flow_history = torch.cat((flow_history[:, 1:], flow.unsqueeze(-1)), dim=-1)
        mark_history = torch.cat((mark_history[:, 1:], mark.unsqueeze(-1)), dim=-1)
        traces = self._traces(flow_history, mark_history)
        gru_input = torch.cat((x, traces), dim=-1).unsqueeze(1)
        _, next_hidden = self.gru(gru_input, hidden.unsqueeze(0))
        hidden = next_hidden[0]
        return self._context(hidden, traces), (hidden, flow_history, mark_history)
