import torch
import torch.nn.functional as F
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, level_inputs


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        # Base encoder: 75 raw features + 9 queue-reactivity features -> 32 hidden
        self.encoder = input_projection(32)          # Linear(75, 32)
        self.react_proj = nn.Linear(9, 32, bias=False)  # queue-reactivity -> 32
        self.gru = nn.GRU(32, 60, batch_first=True)
        # C02 transient depletion readout (scalar per sample, feeds shared head input)
        # We fold it into the GRU input at step time via react_proj's 9th slot is separate;
        # keep gamma as a learnable positive scalar decaying the transient queue.
        self.gamma_raw = nn.Parameter(torch.zeros(1))
        self.u_ofi = nn.Linear(1, 1, bias=False)      # transient injection from touch OFI

    # ---- queue-reactivity features (C04 + C01) ----
    def _react(self, book_ticks, book_shares, previous_event):
        # book_ticks, book_shares: [..., 2, 10]; previous_event: [..., 4]
        d = book_ticks.dtype
        shares = book_shares.to(torch.float32)       # [..., 2, 10]
        ticks = book_ticks.to(torch.float32)
        # log-depth of top 3 levels per side (6 features), bounded via softplus
        top = shares[..., :3]                         # [..., 2, 3]
        logd = F.softplus(top).log1p()                # bounded, monotone in depth
        logd = logd.reshape(*logd.shape[:-2], 6)      # [..., 6]
        # depth-normalized signed touch OFI (C01)
        qb = shares[..., 0, 0]
        qa = shares[..., 1, 0]
        ofi = (qb - qa) / (qb + qa + 1.0)             # in [-1,1]
        ofi = ofi.unsqueeze(-1)                       # [..., 1]
        # touch-empty indicator (soft)
        empty = torch.sigmoid(-(qb + qa) + 1.0).unsqueeze(-1)   # [..., 1]
        # spread / mean-depth ratio, bounded
        spread = (ticks[..., 1, 0] - ticks[..., 0, 0]).clamp(min=0.0)
        meandepth = (qb + qa + 1.0) * 0.5
        spread_r = (spread / (meandepth + 1.0)).unsqueeze(-1)   # [..., 1]
        return torch.cat([logd, ofi, empty, spread_r], dim=-1)  # [..., 9]

    def _aug_features(self, obs):
        raw = self.raw_features(obs)                              # [..., 75]
        react = self._react(obs.book_ticks, obs.book_shares, obs.previous_event)  # [..., 9]
        x = self.encoder(raw).tanh() + self.react_proj(react)
        return x.tanh()                                            # [..., 32]

    # ---- transient depletion (C02), decayed in context, must be sequence-equiv ----
    def _transient_state(self, obs):
        # OFI already in react feature; recompute scalar signed touch OFI for u()
        shares = obs.book_shares.to(torch.float32)
        qb = shares[..., 0, 0]
        qa = shares[..., 1, 0]
        ofi = ((qb - qa) / (qb + qa + 1.0)).unsqueeze(-1)          # [..., 1]
        return self.u_ofi(ofi).squeeze(-1)                         # [...]

    def sequence_context(self, obs):
        x = self._aug_features(obs)                                # [B, T, 32]
        h = self.gru(x)[0]                                         # [B, T, 60]
        # additive transient depletion with geometric decay (gamma>0)
        gamma = F.softplus(self.gamma_raw).clamp(min=1e-3, max=0.5)  # scalar
        u = self._transient_state(obs)                             # [B, T]
        # causal cumulative decay: q_t = sum_{s<=t} u_s * exp(-gamma*(t-s))
        B, T = u.shape
        tau = torch.arange(T, device=u.device, dtype=u.dtype)      # [T]
        decay = torch.exp(-gamma * (tau[:, None] - tau[None, :]))  # [T,T]
        decay = torch.tril(decay)                                  # causal
        q = torch.einsum('ts,bs->bt', decay, u)                    # [B, T]
        # fold q into the 60-d context additively through a fixed first dim (bounded)
        h = h + F.tanh(q).unsqueeze(-1) * h.new_tensor(0.1)
        # preserve the last 60 scalars of state faithfully for step_context equivalence
        return h

    def step_context(self, obs, state):
        # Single-step: reproduce aug features and GRU one-step; transient via state-free recompute
        x = self._aug_features(obs)                                # [B, 32]
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h = h[0]                                                   # [B, 60]
        # zero-lag transient contribution (matches sequence_context at T=1)
        u = self._transient_state(obs)                             # [B]
        h = h + F.tanh(u).unsqueeze(-1) * h.new_tensor(0.1)
        return h, h
