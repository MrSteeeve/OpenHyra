import torch
from torch import nn
import torch.nn.functional as F

from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    level_inputs,
    previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    """B0 GRU backbone + C03-style multi-scale signed-flow retention.

    State layout: [B, 60] = [B, 48] GRU hidden + [B, 12] slow directional memory
    (6 geometric scales x 2 channels: signed depth-change share, prev event side).
    Total real scalars per sample = 60. Step and sequence contexts are numerically
    equivalent by construction (shared GRU + shared affine scale update).
    """

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 48, batch_first=True)

        # 6 geometric retention scales, bounded strictly in (0.5, 0.995).
        # base rates then sigmoid-mapped into the legal interval.
        raw = torch.linspace(-2.0, 1.0, 6)
        self.register_buffer("_scale_raw", raw)

        # Slow memory input: signed depth-change share (1) + prev side sum (1)
        # plus the two retained channels themselves -> small affine projection
        # that shapes the slow signal before it enters the encoder.
        self.slow_proj = nn.Linear(6, 6)
        # Fold slow memory into encoder output: 32 + 12 -> 32
        self.fold = nn.Linear(32 + 12, 32)

    # ---- helpers -------------------------------------------------------
    def _scales(self):
        r = 0.5 + 0.495 * torch.sigmoid(self._scale_raw)  # in (0.5, 0.995)
        return r  # [6]

    @staticmethod
    def _signed_share(obs, dtype):
        # Per-sample signed depth-change proxy: (d_bid - d_ask) net change of
        # best few levels plus trade sign via previous_event[..., 3] if present.
        ticks = obs.book_ticks.to(dtype)       # [..., 2, 10]
        shares = obs.book_shares.to(dtype)     # [..., 2, 10]
        # signed liquidity at top 3 levels per side, depth normalized
        liq = shares[..., :3].sum(dim=-1)     # [..., 2]
        tot = liq.sum(dim=-1, keepdim=True) + 1e-3
        imb = (liq[..., 0] - liq[..., 1]) / tot.squeeze(-1)  # [...,] in [-1,1]
        prev = obs.previous_event.to(dtype)    # [..., 4]
        side = prev[..., 0].clamp(-1.0, 1.0)   # signed aggressor side
        # combine imbalance sign with flow side
        return 0.5 * (imb + side)

    def _slow_input(self, obs, dtype):
        s = self._signed_share(obs, dtype)     # [...]
        pv = previous_flow(obs).to(dtype).squeeze(-1)  # [...] signed prior flow
        return s + pv

    # ---- core ----------------------------------------------------------
    def _encode_with_slow(self, x_enc, slow):
        # x_enc [N,32], slow [N,12]
        z = torch.cat([x_enc, slow], dim=-1)
        return self.fold(z).tanh()

    def sequence_context(self, obs):
        dtype = torch.float32
        x = self.encoder(self.raw_features(obs)).tanh()   # [B,T,32]
        B, T, _ = x.shape
        slow_in = self._slow_input(obs, dtype)            # [B,T]
        r = self._scales().to(x.dtype)                    # [6]

        # Causal geometric retention over time on the shared slow input.
        # m_mem[b,t,m] = r_m * m_mem[b,t-1,m] + (1-r_m) * slow_in[b,t]
        mem = x.new_zeros((B, T, 6))
        prev = x.new_zeros((B, 6))
        one_minus = 1.0 - r
        for t in range(T):
            s_t = slow_in[:, t].unsqueeze(-1)             # [B,1]
            prev = r.unsqueeze(0) * prev + one_minus.unsqueeze(0) * s_t
            mem[:, t, :] = prev
        # Map 6 scales -> 12 channels (duplicate with a learned mix) via slow_proj.
        slow12 = self.slow_proj(mem)                      # [B,T,6]
        slow12 = torch.cat([slow12, mem], dim=-1)         # [B,T,12]

        x_fold = self._encode_with_slow(x, slow12)        # [B,T,32]
        h_all = self.gru(x_fold)[0]                       # [B,T,48]
        return torch.cat([h_all, slow12], dim=-1)         # [B,T,60]

    def step_context(self, obs, state):
        dtype = torch.float32
        x = self.encoder(self.raw_features(obs)).tanh()   # [B,32]
        B = x.size(0)
        if state is None:
            state = x.new_zeros((B, 60))
        h_prev = state[:, :48]
        slow_prev = state[:, 48:]                         # [B,12]

        slow_in = self._slow_input(obs, dtype)            # [B]
        r = self._scales().to(x.dtype)                    # [6]
        cur_mem = slow_prev[:, 6:]                        # [B,6] previous scale mem
        new_mem = r.unsqueeze(0) * cur_mem + (1.0 - r).unsqueeze(0) * slow_in.unsqueeze(-1)
        slow12 = self.slow_proj(new_mem)
        slow12 = torch.cat([slow12, new_mem], dim=-1)     # [B,12]

        x_fold = self._encode_with_slow(x, slow12)        # [B,32]
        _, h = self.gru(x_fold.unsqueeze(1), h_prev.unsqueeze(0))
        h_new = h[0]                                      # [B,48]
        new_state = torch.cat([h_new, slow12], dim=-1)    # [B,60]
        return new_state, new_state
