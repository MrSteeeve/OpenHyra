import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(34)  # 75 raw -> 32, +2 OFI channels
        self.gru = nn.GRU(34, 60, batch_first=True)

    def _ofi(self, ticks, shares):
        # ticks, shares: [..., 2, 10]; use level 0 per side
        qb = shares[..., 0, 0].clamp(min=0.0)
        qa = shares[..., 1, 0].clamp(min=0.0)
        dqb = torch.diff(qb, dim=-1, prepend=qb[..., :1])
        dqa = torch.diff(qa, dim=-1, prepend=qa[..., :1])
        denom = (qb + qa + 1.0)
        ofi_b = dqb / denom
        ofi_a = dqa / denom
        ofi = torch.clamp((ofi_b - ofi_a), -1.0, 1.0)
        return ofi  # [..., ...]

    def _feats(self, obs, t_index=None):
        ticks = obs.book_ticks
        shares = obs.book_shares
        # price sign from mid moves
        mb = (ticks[..., 0, 0] + ticks[..., 1, 0]) * 0.5
        dmid = torch.diff(mb, dim=-1, prepend=mb[..., :1])
        sgn = torch.sign(dmid)
        qb = shares[..., 0, 0].clamp(min=0.0)
        qa = shares[..., 1, 0].clamp(min=0.0)
        dqb = torch.diff(qb, dim=-1, prepend=qb[..., :1])
        dqa = torch.diff(qa, dim=-1, prepend=qa[..., :1])
        denom = qb + qa + 1.0
        ofi = torch.clamp((dqb - dqa) / denom, -1.0, 1.0)
        own = obs.is_own.to(ofi.dtype)
        flow = torch.clamp(sgn + own * 0.5 * ofi, -1.5, 1.5)
        return ofi, flow

    def sequence_context(self, obs):
        base = self.raw_features(obs)
        ofi, flow = self._feats(obs)  # [B, T]
        x = torch.cat([base, ofi.unsqueeze(-1), flow.unsqueeze(-1)], dim=-1)
        x = self.encoder(x).tanh()
        return self.gru(x)[0]

    def step_context(self, obs, state):
        base = self.raw_features(obs)  # [B, 75]
        ticks = obs.book_ticks  # [B, 2, 10]
        shares = obs.book_shares
        qb = shares[:, 0, 0].clamp(min=0.0)
        qa = shares[:, 1, 0].clamp(min=0.0)
        # use previous_event[3] as prior mid proxy for diff; fall back to zero shift
        prev = obs.previous_event  # [B, 4]
        dmid = prev[:, 3].to(qb.dtype)
        qb_prev = prev[:, 0].to(qb.dtype).clamp(min=0.0)
        qa_prev = prev[:, 1].to(qb.dtype).clamp(min=0.0)
        dqb = qb - qb_prev
        dqa = qa - qa_prev
        denom = qb + qa + 1.0
        ofi = torch.clamp((dqb - dqa) / denom, -1.0, 1.0)
        sgn = torch.sign(dmid)
        own = obs.is_own.to(ofi.dtype)
        flow = torch.clamp(sgn + own * 0.5 * ofi, -1.5, 1.5)
        x = torch.cat([base, ofi.unsqueeze(-1), flow.unsqueeze(-1)], dim=-1)
        x = self.encoder(x).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return h[0], h[0]
