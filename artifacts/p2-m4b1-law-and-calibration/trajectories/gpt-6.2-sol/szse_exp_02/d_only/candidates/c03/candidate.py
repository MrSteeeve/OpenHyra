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

        retention = torch.tensor([0.55, 0.72, 0.88, 0.97])
        ages = torch.arange(self.HISTORY - 1, -1, -1)
        kernel = retention[:, None].pow(ages[None, :])
        self.register_buffer(
            "flow_kernel", kernel / kernel.sum(dim=-1, keepdim=True)
        )

        # Shared queue encoder, with separate pooled bid and ask summaries.
        # 16 + 204 added trainable parameters; recurrent state is unchanged.
        self.queue_encoder = nn.Linear(1, 8)
        self.queue_gate = nn.Linear(16, 12)
        nn.init.zeros_(self.queue_gate.weight)
        nn.init.zeros_(self.queue_gate.bias)

        level = torch.arange(10, dtype=torch.float32)
        weights = 0.5 ** level
        self.register_buffer("queue_weights", weights / weights.sum())

    def _flow(self, obs, x):
        return previous_flow(obs).to(dtype=x.dtype).tanh().squeeze(-1)

    def _traces(self, history):
        return F.linear(history, self.flow_kernel.to(dtype=history.dtype))

    def _context(self, obs, hidden, traces):
        # Preserve both sides and all ten levels; no synthetic queue entries.
        shares = obs.book_shares.to(dtype=hidden.dtype).clamp(0, 1e9)
        depth = torch.log1p(shares) / 20.0
        local = self.queue_encoder(depth.unsqueeze(-1)).tanh()
        weights = self.queue_weights.to(dtype=local.dtype)
        pooled = (local * weights[:, None]).sum(dim=-2)
        sides = pooled.flatten(start_dim=-2)
        gain = 1.0 + 0.5 * self.queue_gate(sides).tanh()
        readout = (self.trace_readout(traces) * gain).tanh()
        return torch.cat((hidden, readout), dim=-1)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        flow = self._flow(obs, x)
        history = F.pad(flow, (self.HISTORY - 1, 0)).unfold(
            -1, self.HISTORY, 1
        )
        traces = self._traces(history)
        hidden, _ = self.gru(torch.cat((x, traces), dim=-1))
        return self._context(obs, hidden, traces)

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
        return self._context(obs, hidden, traces), (hidden, history)
