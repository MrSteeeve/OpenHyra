import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32 + 22, 60, batch_first=True)
        # per-level log-depth projection (shared, side-symmetric): 10 -> 8
        self.lvl = nn.Linear(10, 8)
        # level-gated intensity bias from mean touch depth (C04 gate)
        self.gate = nn.Linear(2, 4)

    def _queue_feats(self, ticks, shares):
        # ticks, shares: [..., 2, 10]
        logq = torch.log1p(shares.clamp_min(0.0))          # [...,2,10]
        lv = self.lvl(logq).tanh()                         # [...,2,8]
        b = lv[..., 0, :]; a = lv[..., 1, :]               # [...,8]
        # reflection-symmetric pairwise combine: bid-level - ask-level
        sym = (b + a) * 0.5
        asym = (b - a) * 0.5
        touch = logq[..., :, 0]                            # [...,2]
        g = self.gate(touch).tanh()                        # [...,4]
        return torch.cat([sym, asym, g], dim=-1)           # [...,20]

    def _dt_feat(self, e):
        # previous_event [...,4]: self-excitation proxy from event magnitude
        return torch.sigmoid(e[..., 0:1] - e[..., 3:4])    # [...,1]

    def _aug(self, obs_t_ticks, obs_t_shares, prev, is_own):
        # broadcast last is_own scalar as feature
        ow = is_own.unsqueeze(-1).to(obs_t_ticks.dtype)
        return torch.cat([self._queue_feats(obs_t_ticks, obs_t_shares),
                          self._dt_feat(prev), ow], dim=-1)  # [...,22]

    def sequence_context(self, obs):
        B, T = obs.book_ticks.shape[:2]
        base = self.encoder(self.raw_features(obs))         # [B,T,32]
        aug = self._aug(obs.book_ticks, obs.book_shares,
                        obs.previous_event, obs.is_own)     # [B,T,22]
        x = torch.cat([base, aug], dim=-1).tanh()
        return self.gru(x)[0]

    def step_context(self, obs, state):
        base = self.encoder(self.raw_features(obs))         # [B,32]
        aug = self._aug(obs.book_ticks, obs.book_shares,
                        obs.previous_event, obs.is_own)     # [B,22]
        x = torch.cat([base, aug], dim=-1).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return h[0], h[0]
