import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        self.queue_gate = nn.Linear(20, 8, bias=False)
        self.history = nn.Linear(60, 8, bias=False)
        self.mix = nn.Linear(8, 60, bias=False)
        nn.init.zeros_(self.mix.weight)

    def _readout(self, obs, h):
        q = obs.book_shares.to(dtype=torch.float32).clamp_min(0)
        relative = q / q.mean(dim=-1, keepdim=True).clamp_min(1.0)
        profile = relative.log1p().flatten(-2).to(dtype=h.dtype)
        interaction = self.queue_gate(profile).tanh() * self.history(h).tanh()
        return h + self.mix(interaction)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        h, _ = self.gru(x)
        return self._readout(obs, h)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return self._readout(obs, h[0]), h[0]
