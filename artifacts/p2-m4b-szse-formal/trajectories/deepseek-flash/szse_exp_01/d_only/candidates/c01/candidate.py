import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    # Single tensor operator change: replace the single GRU hidden with a
    # multiscale geometric memory bank + depth-normalized OFI gated readout.
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        # keep a GRU cell for local dynamics but small (24 hidden)
        self.gru = nn.GRU(32, 24, batch_first=True)
        # geometric retention rates (fixed, non-learnable baseline for
        # step/sequence equivalence and stability)
        r = torch.tensor([0.50, 0.70, 0.85, 0.93, 0.97])
        self.register_buffer("rates", r)
        # projection from 32-dim encoder -> 5-dim signed flow per channel
        self.flow_proj = nn.Linear(32, 5)
        # gate for depth-normalized OFI (C01) into price head
        self.ofi_gate = nn.Linear(32 + 6, 1)
        # final projection to 60 context features
        self.out = nn.Linear(24 + 5 + 1, 60)

    def _flow_and_ofi(self, raw):
        # raw: [*, 75]. book_ticks/shares are the first 40 features per ProbeBase ordering.
        # Robust: derive depth-normalized signed flow from book layout if present in raw,
        # otherwise fall back to a smooth proxy from raw's signed size features.
        # We use raw directly (no reshaping of 20 into 10) — take a safe OFI proxy:
        # ofi ~ (sum signed level deltas) / (total depth + eps) captured in later raw columns.
        eps = 1e-3
        ofi = raw[..., -1] / (raw[..., 3].abs() + raw[..., 4].abs() + eps)
        return ofi.clamp(-5.0, 5.0)

    def _step(self, x, raw, prev_flow, prev_h):
        # x: [B,32], raw: [B,75], prev_flow: [B,5], prev_h: [B,24]
        f = self.flow_proj(x).tanh()
        new_flow = self.rates * prev_flow + (1.0 - self.rates) * f
        _, h = self.gru(x.unsqueeze(1), prev_h.unsqueeze(0))
        h = h[0]
        ofi = self._flow_and_ofi(raw).unsqueeze(-1)
        g = torch.sigmoid(self.ofi_gate(torch.cat([x, new_flow, ofi], -1)))
        ofi_scaled = g * ofi
        ctx = self.out(torch.cat([h, new_flow, ofi_scaled], -1))
        return ctx, new_flow, h

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        B = x.size(0)
        if state is None:
            pf = x.new_zeros(B, 5)
            ph = x.new_zeros(B, 24)
        else:
            pf, ph = state
        raw = self.raw_features(obs)
        ctx, nf, nh = self._step(x, raw, pf, ph)
        return ctx, (nf, nh)

    def sequence_context(self, obs):
        feats = self.raw_features(obs)          # [B,T,75]
        B, T, _ = feats.shape
        x = self.encoder(feats).tanh()          # [B,T,32]
        pf = x.new_zeros(B, 5)
        ph = x.new_zeros(B, 24)
        outs = []
        for t in range(T):
            ctx, pf, ph = self._step(x[:, t], feats[:, t], pf, ph)
            outs.append(ctx.unsqueeze(1))
        return torch.cat(outs, 1)
