import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    level_inputs,
    advect_level_state,
    previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        # Base encoder over the inherited 75 raw features.
        self.encoder = input_projection(32)
        # Extra channel: depth-normalized signed net queue change at the touch
        # plus a compact projected summary of the advected level state.
        # level_inputs -> [..., 10, 5]; we build a per-sample [B, ~12] vector.
        # We project a small handcrafted scalar block (OFI_touch, Qsum, dkbid, dkask,
        # advected-level means of bid/ask qty) into 8 channels.
        self.extra_proj = nn.Linear(12, 8)
        # GRU consumes 32 + 8 = 40.
        self.gru = nn.GRU(40, 60, batch_first=True)

    # ---------- shared feature engineering ----------
    def _extra_features(self, obs):
        # Full-tensor slicing (never obs[:, t]) is permitted; we process whole obs.
        lv = self.level_inputs(obs, torch.float32) if hasattr(self, "level_inputs") else level_inputs(obs, torch.float32)
        # lv: [..., 10, 5]. Channel layout is left as-is; we conservatively use
        # channel 0 as qty for both sides. side 0 = bid, side 1 = ask.
        # Shapes: lv[..., 0] -> [..., 10]
        qty = lv[..., 0]                                    # [..., 10]
        # Split bid/ask via the level axis convention: level_inputs returns [..., 10, 5]
        # with level+side packed. Recover per-side using obs.book_shares directly is safer.
        shares = obs.book_shares.to(torch.float32)          # [..., 2, 10] (side, level)
        ticks = obs.book_ticks.to(torch.float32)            # [..., 2, 10]

        qb = shares[..., 0, :]                              # [..., 10]
        qa = shares[..., 1, :]                              # [..., 10]
        qb0 = qb[..., 0]
        qa0 = qa[..., 0]
        qsum = qb0 + qa0 + 1.0
        ofi_touch = (qb0 - qa0) / qsum                      # depth-normalized imbalance at touch
        ofi_touch = torch.clamp(ofi_touch, -1.0, 1.0)

        # Advected level state for reference-frame alignment (C05).
        # Build a [..., 10, 6] latent from shares and cur_touch from ticks.
        if hasattr(self, "volume_clock"):
            # not required; skip
            pass
        # Construct latent from log-depth plus small static basis across the 5 chans.
        log_q = torch.log1p(torch.clamp(shares, min=0.0))    # [..., 2, 10]
        # Collapse sides to a single [..., 10, 6] latent by concatenating depth quants.
        # Use first 3 channels from each side (6 total).
        latent = torch.stack(
            [
                log_q[..., 0, :],          # log qty bid
                log_q[..., 1, :],          # log qty ask
                ticks[..., 0, :],          # bid price levels
                ticks[..., 1, :],          # ask price levels
                qb / (qb.max(dim=-1, keepdim=True).values + 1.0),
                qa / (qa.max(dim=-1, keepdim=True).values + 1.0),
            ],
            dim=-1,
        )                                                  # [..., 10, 6]
        # Touch prices for prev/cur (advection uses displacement between touches).
        prev_touch = ticks[..., :, 0] if ticks.shape[-1] > 0 else ticks[..., 0]
        # prev_touch expected [B, 2]; ticks is [..., 2, 10] so bid/ask touch:
        prev_touch_b2 = ticks[..., :, 0] if False else ticks[..., 0]  # [..., 2]
        cur_touch_b2 = prev_touch_b2  # no future quotes; use same (degenerate but legal)
        advected = advect_level_state(latent, prev_touch_b2, cur_touch_b2)  # [..., 10, 6]

        adv_b = advected[..., 0, :].mean(dim=-1)           # [...,]
        adv_a = advected[..., 1, :].mean(dim=-1)           # [...,]

        # Compact 12-feature block, finite by construction.
        feats = torch.stack(
            [
                ofi_touch,
                torch.log1p(qsum),
                torch.log1p(qb0),
                torch.log1p(qa0),
                torch.clamp(qb0 - qa0, -10.0, 10.0),
                torch.log1p(qb.mean(dim=-1)),
                torch.log1p(qa.mean(dim=-1)),
                (qb.sum(dim=-1) - qa.sum(dim=-1)) / (qb.sum(dim=-1) + qa.sum(dim=-1) + 1.0),
                adv_b,
                adv_a,
                torch.tanh(prev_touch_b2[..., 0] - prev_touch_b2[..., 1]),
                torch.clamp(ticks[..., 0, :].mean(dim=-1) - ticks[..., 1, :].mean(dim=-1), -5.0, 5.0),
            ],
            dim=-1,
        )                                                  # [..., 12]
        return feats

    # ---------- sequence path ----------
    def sequence_context(self, obs):
        base = self.encoder(self.raw_features(obs)).tanh()    # [B, T, 32]
        extra = self._extra_features(obs)                     # [B, T, 12]
        extra = self.extra_proj(extra).tanh()                 # [B, T, 8]
        x = torch.cat([base, extra], dim=-1)                  # [B, T, 40]
        return self.gru(x)[0]

    # ---------- step path ----------
    def step_context(self, obs, state):
        base = self.encoder(self.raw_features(obs)).tanh()    # [B, 32]
        extra = self._extra_features(obs)                     # [B, 12]
        extra = self.extra_proj(extra).tanh()                 # [B, 8]
        x = torch.cat([base, extra], dim=-1)                  # [B, 40]
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return h[0], h[0]
