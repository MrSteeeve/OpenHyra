import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        self.queue_gate = nn.Linear(20, 32, bias=False)
        self.event_drive = nn.Linear(5, 32)
        nn.init.zeros_(self.queue_gate.weight)

    def _inputs(self, obs):
        base = self.encoder(self.raw_features(obs))
        shares = obs.book_shares.to(dtype=base.dtype).clamp(0, 1e8)
        depth = shares.cumsum(dim=-1)
        thin = 1.0 / (1.0 + depth.log1p())
        gate = self.queue_gate(thin.flatten(-2)).tanh()
        event = obs.previous_event.to(dtype=base.dtype)
        event = event.sign() * event.abs().log1p()
        own = obs.is_own.to(dtype=base.dtype).unsqueeze(-1)
        drive = self.event_drive(torch.cat((event, own), dim=-1)).tanh()
        return (base + gate * drive).tanh()

    def sequence_context(self, obs):
        return self.gru(self._inputs(obs))[0]

    def step_context(self, obs, state):
        x = self._inputs(obs)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return h[0], h[0]
