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
            "retention",
            torch.tensor([2.0 ** (-1.0 / h) for h in (2, 5, 12, 30)]),
        )
        # Relative to B0: encoder and heads unchanged, GRU saves 516 params.
        # Total: 23,728 trainable parameters and 60 recurrent scalars.

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        r = self.retention.to(dtype=x.dtype)
        drive = previous_flow(obs).to(dtype=x.dtype).tanh() * (1.0 - r)
        return x, drive, r

    def sequence_context(self, obs):
        x, memory, r = self._inputs(obs)
        length = x.size(1)
        if length == 0:
            return x.new_empty((x.size(0), 0, 60))

        # Inclusive causal scan. At stride k, merge two adjacent
        # length-k partial sums, decaying the earlier sum by r**k.
        stride = 1
        decay = r
        while stride < length:
            memory = torch.cat(
                (
                    memory[:, :stride],
                    memory[:, stride:] + decay * memory[:, :-stride],
                ),
                dim=1,
            )
            stride *= 2
            decay = decay.square()

        hidden, _ = self.gru(torch.cat((x, memory), dim=-1))
        return torch.cat((hidden, memory), dim=-1)

    def step_context(self, obs, state):
        x, drive, r = self._inputs(obs)
        if state is None:
            hidden_prev = x.new_zeros((x.size(0), 56))
            memory = drive
        else:
            hidden_prev = state[:, :56]
            memory = r * state[:, 56:] + drive

        gru_input = torch.cat((x, memory), dim=-1).unsqueeze(1)
        hidden, _ = self.gru(gru_input, hidden_prev.unsqueeze(0).contiguous())
        context = torch.cat((hidden[:, 0], memory), dim=-1)
        return context, context
