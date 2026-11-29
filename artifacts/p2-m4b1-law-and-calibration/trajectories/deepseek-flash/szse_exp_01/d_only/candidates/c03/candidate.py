import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection, level_inputs


class CandidateLOBWorldModel(ProbeBase):
    """
    B0 + parameter-free multi-timescale signed-flow persistence appended to the
    GRU input. Uses C01 depth-normalized signed OFI at the touch and C03
    geometric retention filters (retentions fixed, not learned). No new
    parameters beyond B0's encoder+GRU (24244/28000); state stays [B,60].
    """

    # fixed geometric retentions in (0.5, 0.995) per C03 guard
    _RHOS = (0.60, 0.85, 0.95, 0.985)
    # raw_features is 75-d; we add len(RHOS) flow-persistence channels and
    # len(RHOS) excitation-envelope channels to the 75-d encoder input.
    _EXTRA = 2 * 4

    def __init__(self):
        super().__init__()
        # encoder widened on the input side: 75 -> (75 + 8) = 83.
        self.encoder = input_projection(32)
        # Rebuild the input projection with 83 inputs instead of 75.
        self.encoder = nn.Linear(75 + self._EXTRA, 32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # auxiliary state buffers (NOT recurrent state; recomputed each call
        # from the observation window, so they consume 0 recurrent budget).
        rhos = torch.tensor(self._RHOS, dtype=torch.float32)
        self.register_buffer("_rhos", rhos, persistent=False)

    # ---------- feature construction (shared by step/sequence) ----------
    def _signed_ofi_touch(self, book_ticks, book_shares):
        """
        book_ticks, book_shares: [..., 2, 10] float already.
        C01 depth-normalized signed net queue change at the touch (level 0),
        using signed *depth* on both sides so equal net flow at touch is
        comparable across depths.
        Returns [..., 1].
        """
        eps = 1e-3
        qb = book_shares[..., 0, 0].clamp_min(0.0)
        qa = book_shares[..., 1, 0].clamp_min(0.0)
        # depth-normalized imbalance at touch; signed (bid - ask)
        imb = (qb - qa) / (qb + qa + eps)
        # also a proxy for quote-change pressure from tick deltas within level 0
        pb = book_ticks[..., 0, 0]
        pa = book_ticks[..., 1, 0]
        spread = (pa - pb).clamp_min(1.0)
        # spread-scaled imbalance, bounded
        g = imb * (1.0 / spread)
        g = torch.tanh(g)  # bounded signed flow proxy
        return g.unsqueeze(-1)

    def _extra_features(self, obs):
        """
        Build [..., 8] extra channels:
          [..., :4]  geometric-retention flow persistence (C03)
          [..., 4:]  bounded excitation envelope (C06)
        Works for obs with leading dims [B] or [B, T].
        """
        dtype = torch.float32
        ticks = obs.book_ticks.to(dtype)
        shares = obs.book_shares.to(dtype)
        s = self._signed_ofi_touch(ticks, shares)  # [..., 1]

        rhos = self._rhos.to(dtype=s.dtype)

        if ticks.dim() == 3:  # [B, 2, 10] -> step mode
            # No sequence axis: treat as single-step; persistence collapses to s.
            pers = s.expand(*s.shape[:-1], rhos.numel())  # [B, 4]
            # excitation envelope from immediate previous_event sign
            prev = obs.previous_event.to(dtype)  # [B, 4]
            exc0 = torch.tanh(prev.abs().sum(dim=-1, keepdim=True))
            exc = exc0.expand(*exc0.shape[:-1], rhos.numel())  # [B, 4]
            return torch.cat([pers, exc], dim=-1)  # [B, 8]

        # Sequence mode: ticks [B, T, 2, 10]
        B, T = ticks.shape[0], ticks.shape[1]
        s_seq = s.squeeze(-1)  # [B, T]
        # geometric retention: r_t = rho*r_{t-1} + (1-rho)*s_t, r_0 = s_0
        # vectorized via associative scan using cumulative form
        # r_t = (1-rho) * sum_{k<=t} rho^{t-k} s_k + rho^{t+1} s_0 ... use
        # simple causal cumulative formulation:
        # r_t = rho * r_{t-1} + (1-rho) * s_t, r_{-1} = s_0
        pers_list = []
        for rho in rhos:
            r = s_seq[:, 0]
            out = [r]
            for t in range(1, T):
                r = rho * r + (1.0 - rho) * s_seq[:, t]
                out.append(r)
            pers_list.append(torch.stack(out, dim=1))  # [B, T]
        pers = torch.stack(pers_list, dim=-1)  # [B, T, 4]

        # excitation envelope: bounded nonneg decayed amplitude of prev events
        prev = obs.previous_event.to(dtype)  # [B, T, 4]
        amp = torch.tanh(prev.abs().sum(dim=-1))  # [B, T]
        exc_list = []
        for rho in rhos:  # reap same RHOS as decay constants (subcritical)
            e = amp[:, 0]
            out = [e]
            for t in range(1, T):
                e = rho * e + (1.0 - rho) * amp[:, t]
                out.append(e)
            exc_list.append(torch.stack(out, dim=1))
        exc = torch.stack(exc_list, dim=-1)  # [B, T, 4]

        return torch.cat([pers, exc], dim=-1)  # [B, T, 8]

    def _inputs(self, obs):
        base = self.raw_features(obs)  # [..., 75]
        extra = self._extra_features(obs)  # [..., 8]
        return torch.cat([base, extra], dim=-1)

    # ---------------------- contract methods ----------------------
    def sequence_context(self, obs):
        x = self.encoder(self._inputs(obs)).tanh()  # [B, T, 32]
        return self.gru(x)[0]  # [B, T, 60]

    def step_context(self, obs, state):
        x = self.encoder(self._inputs(obs)).tanh()  # [B, 32]
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h0 = h[0]
        return h0, h0
