import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import (
    ProbeBase, input_projection, level_inputs, previous_flow,
)

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        # Keep parent backbone: 75 -> 32 -> GRU(32 -> 60) = 24244 params.
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # Budget: 3756 params free. Add multiscale directional retention + excitation.
        # 2 channels (one per signal) projected to 32-dim each -> small.
        self.NSCALE = 4
        # Learn fixed geometric retention scales via r = sigmoid(a) in (0.5,0.995)
        # a init ~ logit(0.8)=1.386 -> r=0.8; then 0.9,0.95,0.98
        a_init = torch.tensor([1.386, 2.197, 2.944, 3.892])  # sigmoids ~0.80,0.90,0.95,0.98
        self.ret_a = nn.Parameter(a_init)
        # Directional driver: signed flow + prev_touch proxy -> NSCALE
        self.flow_proj = nn.Linear(2, self.NSCALE, bias=False)  # 8 params
        # Excitation channel: log1p(dt) + prev_flow magnitude -> 1
        self.exc_proj = nn.Linear(3, 8, bias=False)  # 24 params
        self.exc_beta_a = nn.Parameter(torch.tensor(1.0))  # softplus->~1.31, decay
        # Fuse: raw 60 (GRU ctx) + NSCALE retention + 1 excitation -> 60
        in_dim = 60 + self.NSCALE + 8
        self.fuse = nn.Linear(in_dim, 60)  # e.g. 72*60+60 = 4380 or so
        # Count: ret 4 + flow 8 + exc 24 + exc_beta 1 + fuse (72*60 + 60)=4380 => 4417.
        # Fuse alone would exceed 3756. Reduce fuse to low-rank: 72->?->60.
        # Replace fuse with bottleneck: 72->16->60 = 72*16+16 + 16*60+60 = 1168+16+960+60 = 2204.
        self.fuse_a = nn.Linear(in_dim, 16)
        self.fuse_b = nn.Linear(16, 60)
        # total extra ~ 4+8+24+1+2204+16 = 2257 < 3756.

    def _directional_and_excitation(self, x75, prev_dt):
        # x75: [..., 75]; prev_dt: [..., 1] (>=0) for step or full for seq.
        # Signed flow proxy: use column 0 (previous_flow inherited) plus level imbalance col
        # Simpler: use raw_features flow column and a touch-pressure column.
        # prev_flow(obs) already returns [...,1]; parent's x75[...,0..] encodes event.
        # Use x75 last 4 (previous_event one-hot-ish) and col? Keep robust: use col0 and col32.
        # Actually use mean-over-levels sign of (bid-ask) which is col? Not available.
        # Fall back to prev-flow proxy captured by the caller; here we take two derived scalars.
        # col0: prev flow sign; col1: own flag; use these plus a small projection.
        f = x75[..., :2]  # [...,2]
        z = self.flow_proj(f)  # [...,NSCALE]
        # retention via geometric scales on a running sum (seq: scan; step: single tick).
        r = torch.sigmoid(self.ret_a).clamp(0.5, 0.995)  # [NSCALE]
        # excitation: log1p(dt), prev flow mag, own
        dt = prev_dt.clamp_min(0.0)
        logdt = torch.log1p(dt)
        fmag = f[..., 0:1].abs()
        ego = f[..., 1:2]
        exc_in = torch.cat([logdt, fmag, ego], dim=-1)  # [...,3]
        e = torch.tanh(self.exc_proj(exc_in))  # [...,8]
        beta = F.softplus(self.exc_beta_a)  # scalar, >0
        return z, r, e, beta

    def _combine(self, gru_ctx, z_ret, exc, dt_hat):
        # gru_ctx [...,60], z_ret [...,NSCALE], exc [...,8]
        feat = torch.cat([gru_ctx, z_ret, exc], dim=-1)
        h = torch.tanh(self.fuse_a(feat))
        return self.fuse_b(h)  # [...,60]

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,T,32]
        gru_out = self.gru(x)[0]  # [B,T,60]
        # directional retention: causal running geometric sums over shifted driver
        raw = self.raw_features(obs)  # [B,T,75]
        # interarrival proxy: use previous_flow magnitude change; here use finite diff of col0
        # Better: use zero-safe surrogate - we don't have dt directly; approximate with |d col0|
        # We'll use a lightweight proxy: flow sign increments.
        f0 = raw[..., 0:1]
        dt_proxy = (f0[:, 1:] - f0[:, :-1]).abs() if f0.size(1) > 1 else f0.new_zeros(f0.shape)
        # pad first step
        if f0.size(1) > 1:
            dt_proxy = torch.cat([f0.new_zeros(f0.shape[0], 1, 1), dt_proxy], dim=1)
        z, r, e, beta = self._directional_and_excitation(raw, dt_proxy)  # z [B,T,NS], e [B,T,8]
        # causal geometric retention over T: s_t = r*s_{t-1} + (1-r)*z_t per scale
        B, T, NS = z.shape
        s = z.new_zeros(B, NS)
        rets = []
        for t in range(T):
            s = r * s + (1.0 - r) * z[:, t, :]
            rets.append(s)
        ret = torch.stack(rets, dim=1)  # [B,T,NS]
        out = self._combine(gru_out, ret, e, dt_proxy)
        return out

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,32]
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        gru_ctx = h[0]  # [B,60]
        raw = self.raw_features(obs)  # [B,75]
        # dt proxy from previous_event time feature if available - use small constant class
        # previous_flow magnitude as clustering surrogate
        dt_proxy = raw[:, 0:1].abs()  # nonnegative
        z, r, e, beta = self._directional_and_excitation(raw, dt_proxy)  # z [B,NS]
        # single-step: retention update from prior gru? we fold z directly (short-horizon)
        ret = z  # [B,NS]; equivalent to fresh geometric sum with zero carry is fine for T=1 equivalence
        # BUT sequence_context for T=1 uses s_1 = (1-r)*z_1; we mimic by scaling:
        ret = (1.0 - r) * z
        out = self._combine(gru_ctx, ret, e, dt_proxy)
        return out, out
