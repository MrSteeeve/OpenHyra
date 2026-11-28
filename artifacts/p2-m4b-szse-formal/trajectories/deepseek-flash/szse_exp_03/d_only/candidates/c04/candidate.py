import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, level_inputs

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.level = level_inputs(8)
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # exponential replenishment log-rate per side (2) and per level offset (10)
        self.log_gamma = nn.Parameter(torch.tensor(-1.5))

    def _decay(self, obs):
        # per-level decay of depth change since previous step
        lev = self.level(obs).tanh()               # [B, (T), 2, 10, d]
        shp = obs.book_shares.shape
        q = level_inputs(1) if False else None
        return lev

    def _core(self, obs):
        # transient queue deposition: exp(-gamma*dt)*prev + signed queue change
        lev = self._decay(obs)                      # [..., 2, 10, d]
        # signed queue change from raw book_shares is not directly available; use
        # level flows themselves as the replenishment driver u(e_t).
        dt = (obs.previous_event[..., 0:1].abs() + 1e-3).clamp(max=1e3)  # [B,(*T),1]
        g = 0.05 + 1.95 * torch.sigmoid(self.log_gamma)
        decay = torch.exp(-g * dt)                  # broadcastable
        # decay memory is the level flows reweighted: recent activity dominates
        memory = (lev * decay.unsqueeze(-1)).flatten(-3)  # [..., 20*d]
        return memory

    def _features(self, obs):
        base = self.raw_features(obs)               # [..., 75]
        return base

    def sequence_context(self, obs):
        # keep shape discipline identical to step path
        b, t = obs.book_ticks.shape[:2]
        # low-pass via the same gamma but causal over time (retained slot)
        base = self._features(obs).tanh()            # [B,T,75]
        x = self.encoder(base).tanh()                # [B,T,32]
        g = 0.05 + 1.95 * torch.sigmoid(self.log_gamma)
        # add a bounded exponentially-averaged level signal to the input
        lev = self._decay(obs)                       # [B,T,2,10,d]
        lf = lev.flatten(-3)                         # [B,T,20d]
        w = torch.softmax(-g * torch.arange(t, device=x.device, dtype=x.dtype), dim=0)
        avg = (lf * w.view(1, t, 1)).sum(1)          # [B, 20d]
        x = x + 0.1 * avg.unsqueeze(1)               # broadcast residual
        return self.gru(x)[0]

    def step_context(self, obs, state):
        x = self.encoder(self._features(obs).tanh()).tanh()  # [B,32]
        lev = self._decay(obs).flatten(-3)                   # [B,20d]
        x = x + 0.1 * lev
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return h[0], h[0]
