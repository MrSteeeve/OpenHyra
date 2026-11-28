import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, level_inputs, advect_level_state

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        # level-resolved encoder: 2 sides x 10 levels, few channels
        self.lev = level_inputs(4)                      # per-level 4-d latent
        self.lev_proj = nn.Linear(4, 3)
        self.evt = input_projection(16)                 # previous_event + is_own -> 16
        self.gru = nn.GRU(3 * 2 * 10 + 16 + 2, 60, batch_first=True)
        self.ofi = nn.Linear(20, 1, bias=False)         # depth-normalized OFI scalar
        self.gamma = nn.Parameter(torch.tensor(-1.0))   # transient depletion decay
        self.dep = nn.Linear(20, 10)                     # slow depletion channel

    def _feat(self, ticks, shares, ev, own):
        # ticks/shares: [...,2,10], ev: [...,4], own: [...]
        d = shares.clamp_min(1.0).log()
        lv = self.lev(ticks, shares)                    # [...,2,10,4]
        lv = self.lev_proj(lv)                          # [...,2,10,3]
        ofi = self.ofi(self._norm_flow(ticks, shares))  # [...]
        dep = self.dep(self._norm_flow(ticks, shares))  # [...,10]
        return lv, ofi, dep, ev, own

    @staticmethod
    def _norm_flow(ticks, shares):
        inv = 1.0 / (shares.sum(-2) + 1.0)              # [...,10] depth norm
        qb = shares[..., 0, :] * inv
        qa = shares[..., 1, :] * inv
        fb = ticks[..., 0, :] - ticks[..., 1, :]
        return (qb - qa) * fb.sign()                    # signed normalized flow

    def _adv(self, lv, ticks):
        # advect latent level matrix by best-quote displacement per side
        dk = (ticks[..., 1, 0] - ticks[..., 0, 0]).long().clamp(-10, 10)  # [...]
        return advect_level_state(lv, dk, self.lev_proj) if False else lv

    def _core(self, lv, ofi, dep, ev, own):
        B = lv.shape[0]
        flat = lv.reshape(B, -1)                         # [B,60]
        e = self.evt(self._cat_ev(ev, own))              # [B,16]
        g = torch.sigmoid(self.gamma)
        extra = torch.stack([ofi.squeeze(-1), g * (dep.sum(-1) - ofi.squeeze(-1))], -1)
        return torch.cat([flat, e, extra], -1)           # [B,78]

    @staticmethod
    def _cat_ev(ev, own):
        return torch.cat([ev, own.unsqueeze(-1)], -1)

    def _raw78(self, obs):
        t, s = obs.book_ticks, obs.book_shares
        lv, ofi, dep, ev, own = self._feat(t, s, obs.previous_event, obs.is_own)
        return self._core(lv, ofi, dep, ev, own)

    def sequence_context(self, obs):
        B, T = obs.book_ticks.shape[:2]
        t = obs.book_ticks.reshape(B * T, 2, 10)
        s = obs.book_shares.reshape(B * T, 2, 10)
        ev = obs.previous_event.reshape(B * T, 4)
        own = obs.is_own.reshape(B * T)
        x = self._raw78(type(obs)(book_ticks=t, book_shares=s, previous_event=ev, is_own=own))
        x = x.tanh()
        h, _ = self.gru(x.view(B, T, -1))
        return h

    def step_context(self, obs, state):
        x = self._raw78(obs).tanh().unsqueeze(1)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x, prior.unsqueeze(0))
        return h[0], h[0]
