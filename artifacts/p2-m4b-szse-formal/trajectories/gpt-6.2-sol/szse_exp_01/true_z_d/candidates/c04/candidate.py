import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.event_drive = nn.Linear(4, 1)
        self.forecast = nn.Linear(60, 1)
        self.gate = nn.Linear(3, 1)
        nn.init.constant_(self.gate.bias, -2.)
        self.gru = nn.GRUCell(43, 54)
        self.register_buffer("retention", torch.tensor([.70, .95, .99]))

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        q = obs.book_shares[..., :, 0].to(x.dtype).clamp_min(0)
        bid, ask = q.unbind(-1)
        depth = bid + ask
        imbalance = (bid - ask) / (depth + 1)
        event = self.event_drive(obs.previous_event.to(x.dtype)).squeeze(-1).tanh()
        drive = torch.stack((imbalance, event), dim=-1)
        gate_inputs = torch.stack(
            (imbalance.abs(), depth.log1p() / 16, obs.is_own.to(x.dtype)), dim=-1
        )
        return x, drive, gate_inputs

    def _advance(self, x, drive, gate_inputs, state):
        if state is None:
            state = x.new_zeros(x.size(0), 60)
        prior = state[:, 54:].reshape(x.size(0), 3, 2)
        forecast = self.forecast(state).tanh()
        surprise = drive[:, 1:] - forecast
        weight = self.gate(gate_inputs).sigmoid()
        rate = 1 - self.retention.to(x.dtype).view(1, 3, 1)
        trace = (prior + rate * (drive.unsqueeze(1) - prior)).flatten(1)
        queue_delta = drive[:, :1] - prior[:, :, 0]
        inputs = torch.cat(
            (x, trace, queue_delta, forecast, weight * surprise), dim=-1
        )
        h = self.gru(inputs, state[:, :54])
        return torch.cat((h, trace), dim=-1)

    def step_context(self, obs, state):
        x, drive, gate_inputs = self._inputs(obs)
        state = self._advance(x, drive, gate_inputs, state)
        return state, state

    def sequence_context(self, obs):
        x, drive, gate_inputs = self._inputs(obs)
        state = None
        contexts = []
        for t in range(x.size(1)):
            state = self._advance(x[:, t], drive[:, t], gate_inputs[:, t], state)
            contexts.append(state)
        return torch.stack(contexts, dim=1) if contexts else x.new_empty(x.size(0), 0, 60)
