import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        self.event_route = nn.Linear(4, 16, bias=False)
        self.depth_route = nn.Linear(20, 16, bias=False)
        self.mix = nn.Linear(16, 32, bias=False)

    def _encode(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        q = obs.book_shares.to(dtype=x.dtype).clamp_min(0).flatten(-2)
        q = q / q.sum(dim=-1, keepdim=True).clamp_min(1)
        e = obs.previous_event.to(dtype=x.dtype)
        e = e.sign() * e.abs().log1p()
        routed = self.event_route(e).tanh() * self.depth_route(q).tanh()
        own = obs.is_own.to(dtype=x.dtype).unsqueeze(-1)
        return x + own * self.mix(routed).tanh()

    def sequence_context(self, obs):
        return self.gru(self._encode(obs))[0]

    def step_context(self, obs, state):
        x = self._encode(obs)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return h[0], h[0]
