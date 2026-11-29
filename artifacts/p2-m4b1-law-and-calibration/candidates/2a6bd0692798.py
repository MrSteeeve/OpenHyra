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
        self.gru = nn.GRU(32, 56, batch_first=True)
        self.excitation_projection = nn.Linear(4, 32, bias=False)
        # Two timescales, each with positive- and negative-flow channels.
        self.register_buffer("retention", torch.tensor([0.55, 0.55, 0.90, 0.90]))

    def _excitation_inputs(self, obs, dtype):
        flow = previous_flow(obs).to(dtype=dtype).tanh()
        sides = torch.cat((flow.clamp_min(0), (-flow).clamp_min(0)), dim=-1)
        marks = torch.cat((sides, sides), dim=-1)
        retention = self.retention.to(dtype=dtype)
        return retention, (1.0 - retention) * marks

    def _gru_inputs(self, encoded, excitation):
        correction = self.excitation_projection(excitation).tanh()
        return (encoded + 0.25 * correction).tanh()

    @staticmethod
    def _scan(increments, retention):
        # Affine prefix scan with zero initial excitation. At offset k,
        # the earlier block is discounted by r**k before being added.
        values = increments
        decay = retention
        offset = 1
        while offset < increments.size(1):
            values = torch.cat(
                (
                    values[:, :offset],
                    values[:, offset:] + decay * values[:, :-offset],
                ),
                dim=1,
            )
            offset *= 2
            decay = decay.square()
        return values

    def sequence_context(self, obs):
        encoded = self.encoder(self.raw_features(obs))
        retention, increments = self._excitation_inputs(obs, encoded.dtype)
        excitation = self._scan(increments, retention)
        hidden, _ = self.gru(self._gru_inputs(encoded, excitation))
        return torch.cat((hidden, 0.25 * excitation), dim=-1)

    def step_context(self, obs, state):
        encoded = self.encoder(self.raw_features(obs))
        retention, increment = self._excitation_inputs(obs, encoded.dtype)
        if state is None:
            state = encoded.new_zeros((encoded.size(0), 60))
        hidden_prev, excitation_prev = state.split((56, 4), dim=-1)
        excitation = retention * excitation_prev + increment
        _, hidden = self.gru(
            self._gru_inputs(encoded, excitation).unsqueeze(1),
            hidden_prev.unsqueeze(0).contiguous(),
        )
        hidden = hidden.squeeze(0)
        context = torch.cat((hidden, 0.25 * excitation), dim=-1)
        next_state = torch.cat((hidden, excitation), dim=-1)
        return context, next_state
