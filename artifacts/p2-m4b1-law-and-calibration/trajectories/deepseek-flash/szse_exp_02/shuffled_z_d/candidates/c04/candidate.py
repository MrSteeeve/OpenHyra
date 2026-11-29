import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """B0 GRU backbone plus a selective multiscale directional memory.

    State = [B, 60] concatenation of:
      - GRU fast track: h_gru in [B, 36]
      - slow multiscale directional memory: m in [B, 24]  (3 scales x 8 dims)

    Selective write: the slow state is updated by a gated keyed-erase on a
    low-rank subspace (d rank-1 erase terms, d <= 8), keyed by a depth-
    normalized signed-flow/OFI direction; orthogonal components persist.
    State budget: 36 + 24 = 60 (GRU hidden 36 < 60, m = 24).
    """

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        # GRU fast track width 36 to free params/state budget for slow memory
        self.gru = nn.GRU(32, 36, batch_first=True)

        # Slow multiscale memory width: 3 scales x 8 channels = 24 state dims
        self.n_scale = 3
        self.d = 8  # per-scale channel width (also rank for selective erase)

        # Per-scale geometric retention (logit -> sigmoid in (0.5, 0.995))
        self.retain_logit = nn.Parameter(torch.tensor([1.6, 3.1, 4.4]))

        # Map encoder features -> candidate new write per scale
        self.write = nn.Linear(32, self.n_scale * self.d)

        # Key for selective erase: depth-normalized signed queue/flow direction
        self.key = nn.Linear(32, self.d)

        # Gate for how much of the keyed direction to erase (beta in (0,1))
        self.beta = nn.Linear(32, 1)

        # Readout of slow memory into context, blended with GRU track
        self.readout = nn.Linear(self.n_scale * self.d, 24)

    # ---- feature assembly (causal, no future) -----------------------------
    def _features(self, obs):
        # raw_features returns [..., 75]; encoder -> 32, tanh-bounded
        feats = self.encoder(self.raw_features(obs)).tanh()
        return feats

    # ---- slow state step (batched over [B, T] or [B]) ---------------------
    def _slow_step(self, feat, m_prev):
        """feat: [..., 32], m_prev: [..., n_scale, d] -> m_new: [..., n_scale, d]."""
        n_s, d = self.n_scale, self.d
        r = torch.sigmoid(self.retain_logit).view(1, 1, n_s, 1) if feat.dim() == 4 else \
            torch.sigmoid(self.retain_logit).view(1, n_s, 1)

        write = self.write(feat)
        if feat.dim() == 4:
            write = write.view(*feat.shape[:2], n_s, d)
        else:
            write = write.view(*feat.shape[:-1], n_s, d)

        # New candidate along keyed direction, floored so other routes survive
        cand = torch.tanh(write) * 0.5

        # Selective keyed erase on the per-scale d-dim subspace
        k = self.key(feat)  # [..., d]
        k = F.normalize(k, dim=-1, eps=1e-6)
        kk = k.unsqueeze(-1) * k.unsqueeze(-2)  # [..., d, d]
        if feat.dim() == 4:
            kk = kk.unsqueeze(-3)  # [..., 1, d, d]
        else:
            kk = kk.unsqueeze(-3)
        beta = torch.sigmoid(self.beta(feat) - 2.0)  # bias -2, in (0,1)
        if feat.dim() == 4:
            beta = beta.view(*feat.shape[:2], 1, 1)
        else:
            beta = beta.view(*feat.shape[:-1], 1, 1)

        eye = torch.eye(d, dtype=feat.dtype, device=feat.device)
        # (I - beta * kk) applied per scale as a [d,d] map on each scale's d-vector
        # m_prev shape: [..., n_scale, d]
        # Build [n_scale, d, d] erase map, broadcast over batch/time
        reset = eye - beta * kk  # [..., n_scale, d, d]
        m_erased = torch.matmul(reset, m_prev.unsqueeze(-1)).squeeze(-1)

        # Floor other routes at >=0.05 of |m| magnitude by adding positive candidate
        m_new = r * m_erased + (1.0 - r) * cand + 0.05 * cand
        return m_new

    # ---- vectorized sequence pass ----------------------------------------
    def sequence_context(self, obs):
        B, T = obs.book_ticks.shape[0], obs.book_ticks.shape[1]
        feat = self._features(obs)  # [B, T, 32]

        # Fast GRU track
        h_gru = self.gru(feat)[0]  # [B, T, 36]

        # Slow multiscale scaled memory, unrolled vectorized over time via scan
        n_s, d = self.n_scale, self.d
        m = feat.new_zeros((B, n_s, d))
        outs = []
        # T <= 256, scalar-loop over time only (batched over B and scales)
        for t in range(T):
            m = self._slow_step(feat[:, t], m)
            outs.append(m)
        m_seq = torch.stack(outs, dim=1)  # [B, T, n_scale, d]
        m_flat = m_seq.reshape(B, T, n_s * d)

        slow_ctx = torch.tanh(self.readout(m_flat))  # [B, T, 24]
        return torch.cat([h_gru, slow_ctx], dim=-1)  # [B, T, 60]

    # ---- step pass (must match sequence to atol 1e-5) --------------------
    def step_context(self, obs, state):
        feat = self._features(obs)  # [B, 32]

        state = feat.new_zeros((feat.size(0), 60)) if state is None else state
        h_prev = state[:, :36]
        m_prev = state[:, 36:].view(feat.size(0), self.n_scale, self.d)

        _, h_gru = self.gru(feat.unsqueeze(1), h_prev.unsqueeze(0))
        h_gru = h_gru[0]  # [B, 36]

        m_new = self._slow_step(feat, m_prev)
        slow_ctx = torch.tanh(self.readout(m_new.reshape(feat.size(0), -1)))

        ctx = torch.cat([h_gru, slow_ctx], dim=-1)
        return ctx, ctx
