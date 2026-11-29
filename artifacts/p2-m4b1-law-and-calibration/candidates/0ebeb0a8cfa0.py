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
            "retention",
            torch.tensor([0.60, 0.74, 0.85, 0.92, 0.96, 0.985]),
        )

    def _flow_terms(self, obs, x):
        retention = self.retention.to(x)
        flow = previous_flow(obs).to(x).tanh()
        return retention, (1.0 - retention) * flow

    @staticmethod
    def _scan(increments, retention):
        # Inclusive causal scan with zero initial memory. Each pass
        # combines adjacent blocks whose length is `stride`.
        memory = increments
        decay = retention
        stride = 1
        length = increments.size(1)
        while stride < length:
            memory = torch.cat(
                (
                    memory[:, :stride],
                    memory[:, stride:] + decay * memory[:, :-stride],
                ),
                dim=1,
            )
            decay = decay.square()
            stride *= 2
        return memory

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        if x.size(1) == 0:
            return x.new_empty((x.size(0), 0, 60))

        retention, increments = self._flow_terms(obs, x)
        memory = self._scan(increments, retention)
        hidden, _ = self.gru(torch.cat((x, memory), dim=-1))
        return torch.cat((hidden, memory), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        hidden_prev, memory_prev = state.split((54, 6), dim=-1)

        retention, increment = self._flow_terms(obs, x)
        memory = retention * memory_prev + increment
        gru_input = torch.cat((x, memory), dim=-1).unsqueeze(1)
        _, hidden = self.gru(gru_input, hidden_prev.unsqueeze(0))
        context = torch.cat((hidden[0], memory), dim=-1)
        return context, context
