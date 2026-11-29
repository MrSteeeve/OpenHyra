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

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        flow = previous_flow(obs).to(dtype=x.dtype).tanh()
        retention = self.flow_retention.to(dtype=x.dtype)
        return x, flow * (1.0 - retention), retention

    @staticmethod
    def _flow_scan(innovations, retention):
        # Inclusive prefix scan: at each stage combine adjacent
        # blocks of length `stride`, with a zero initial state.
        memory = innovations
        stride = 1
        decay = retention
        while stride < memory.size(1):
            memory = torch.cat(
                (
                    memory[:, :stride],
                    memory[:, stride:] + decay * memory[:, :-stride],
                ),
                dim=1,
            )
            stride *= 2
            decay = decay.square()
        return memory

    def sequence_context(self, obs):
        x, innovations, retention = self._inputs(obs)
        if x.size(1) == 0:
            return x.new_zeros((x.size(0), 0, 60))
        memory = self._flow_scan(innovations, retention)
        hidden, _ = self.gru(torch.cat((x, memory), dim=-1))
        return torch.cat((hidden, memory), dim=-1)

    def step_context(self, obs, state):
        x, innovation, retention = self._inputs(obs)
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        hidden_prev, memory_prev = state.split((56, 4), dim=-1)
        memory = retention * memory_prev + innovation
        gru_input = torch.cat((x, memory), dim=-1).unsqueeze(1)
        _, hidden = self.gru(gru_input, hidden_prev.unsqueeze(0).contiguous())
        context = torch.cat((hidden.squeeze(0), memory), dim=-1)
        return context, context
