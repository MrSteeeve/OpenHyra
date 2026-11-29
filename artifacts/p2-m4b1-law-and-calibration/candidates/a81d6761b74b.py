import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)

        # Shared across levels; the two output groups gate even and odd
        # depth features separately.
        self.queue_gate = nn.Linear(3, 8)
        self.queue_readout = nn.Linear(80, 32, bias=False)
        self.register_buffer("level_coordinate", torch.linspace(0.0, 1.0, 10))
        nn.init.normal_(self.queue_readout.weight, std=0.01)

        # Trainable parameters: 24244 + (3*8 + 8) + 80*32 = 26836.

    def _encode(self, obs):
        base = self.encoder(self.raw_features(obs))

        # Both step and sequence inputs retain the last two axes [2, 10].
        shares = obs.book_shares.to(dtype=base.dtype).clamp_min(0)
        bid, ask = shares.unbind(dim=-2)
        total = bid + ask
        mass = torch.log1p(total)
        mass = mass / (1.0 + mass)
        skew = (bid - ask) / (1.0 + total)

        level = self.level_coordinate.to(dtype=base.dtype).expand_as(mass)
        gate_input = torch.stack((mass, skew.square(), level), dim=-1)
        even_gate, odd_gate = self.queue_gate(gate_input).sigmoid().chunk(
            2, dim=-1
        )
        queue = torch.cat(
            (mass.unsqueeze(-1) * even_gate, skew.unsqueeze(-1) * odd_gate),
            dim=-1,
        )
        correction = self.queue_readout(queue.flatten(start_dim=-2))
        return (base + correction).tanh()

    def sequence_context(self, obs):
        context, _ = self.gru(self._encode(obs))
        return context

    def step_context(self, obs, state):
        x = self._encode(obs)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, hidden = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        context = hidden[0]
        return context, context
