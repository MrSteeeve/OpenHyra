import torch
import torch.nn.functional as F
from torch import nn

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """B0 + leaky multiscale signed-flow moments and arrival-intensity accumulator.

    Replaces the tail of the GRU hidden state with K_leaky raw accumulators
    (state budget preserved at 60 scalars) so the event/level/timing heads can
    read finite-lag sign persistence and arrival clustering directly.
    """

    N_LEAKY = 4          # leaky sign moments at geometric retention scales
    N_EVENT = 3          # one-hot-ish slot for last-event-type intensity
    N_EXTRA = N_LEAKY + N_EVENT
    H_GRU = 60 - N_EXTRA  # keep total per-sample state at exactly 60

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, self.H_GRU, batch_first=True)
        # Learnable per-scale logits for the leaky retention rates (C03 guard:
        # r in (0.5, 0.995)). Initialized spread across a useful range.
        init_logits = torch.tensor([0.2, 0.8, 1.6, 2.4], dtype=torch.float32)
        self.leak_logits = nn.Parameter(init_logits)
        # Scalar decay for the arrival-intensity accumulator (C06 guard: beta>0).
        self.intensity_beta_raw = nn.Parameter(torch.tensor(0.5))

    # ---- helpers -------------------------------------------------------
    def _leaky_rates(self):
        # r = 0.5 + 0.495 * sigmoid(logit) -> in (0.5, 0.995)
        return 0.5 + 0.495 * torch.sigmoid(self.leak_logits)

    def _signed_flow(self, obs):
        # Signed event flow proxy from previous_event + is_own, cast to float.
        pe = obs.previous_event.to(torch.float32)          # [..., 4]
        own = obs.is_own.to(torch.float32).unsqueeze(-1)   # [..., 1]
        # combine: trade-sign field is pe[...,0]; own aggressor flips perspective.
        sign = pe[..., 0]
        sign = sign * (1.0 - own.squeeze(-1)) + (-sign) * own.squeeze(-1)
        return sign

    def _event_slot(self, obs):
        # Discrete slot index from previous_event: use magnitude of event code.
        pe = obs.previous_event.to(torch.float32)
        return pe.sum(dim=-1).clamp(0, self.N_EVENT - 1)

    # ---- sequence path -------------------------------------------------
    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()      # [B,T,32]
        g = self.gru(x)[0]                                   # [B,T,H_GRU]
        B, T, _ = g.shape

        sign = self._signed_flow(obs)                        # [B,T]
        rates = self._leaky_rates()                          # [K]
        # Vectorized leaky accumulation: m_t = r*m_{t-1} + (1-r)*sign_t
        leaky = g.new_zeros((B, T, self.N_LEAKY))
        m = g.new_zeros((B, self.N_LEAKY))
        # Small T (<=256) so a bounded recurrence is fine; keep python loop
        # but with O(1) tensor ops per step (no nested divisive ops).
        for t in range(T):
            m = rates * m + (1.0 - rates) * sign[:, t:t + 1]
            leaky[:, t, :] = m

        # Arrival-intensity accumulator: lambda_t = beta*lambda_{t-1} + 1
        beta = torch.sigmoid(self.intensity_beta_raw)
        lam = g.new_zeros((B,))
        inten = g.new_zeros((B, T, 1))
        for t in range(T):
            lam = beta * lam + 1.0
            inten[:, t, 0] = lam

        slot = self._event_slot(obs).to(torch.float32)       # [B,T]
        slot_feat = g.new_zeros((B, T, self.N_EVENT))
        for i in range(self.N_EVENT):
            slot_feat[:, :, i] = (slot == float(i)).to(g.dtype)

        return torch.cat([g, leaky, inten, slot_feat], dim=-1)  # [B,T,60]

    # ---- step path -----------------------------------------------------
    def step_context(self, obs, state):
        # state layout: [B, H_GRU] GRU hidden; [B, N_LEAKY] leaky; [B,1] inten;
        # [B, N_EVENT] slot one-hot. Total = 60.
        x = self.encoder(self.raw_features(obs)).tanh()      # [B,32]
        B = x.size(0)
        if state is None:
            h_gru = x.new_zeros((B, self.H_GRU))
            m_prev = x.new_zeros((B, self.N_LEAKY))
            lam_prev = x.new_zeros((B,))
            slot_prev = x.new_zeros((B, self.N_EVENT))
        else:
            h_gru = state[:, : self.H_GRU]
            m_prev = state[:, self.H_GRU : self.H_GRU + self.N_LEAKY]
            lam_prev = state[:, self.H_GRU + self.N_LEAKY]
            slot_prev = state[:, self.H_GRU + self.N_LEAKY + 1 :]

        _, h = self.gru(x.unsqueeze(1), h_gru.unsqueeze(0))
        g = h[0]                                             # [B,H_GRU]

        sign = self._signed_flow(obs)                        # [B]
        rates = self._leaky_rates()                          # [K]
        m_new = rates * m_prev + (1.0 - rates) * sign.unsqueeze(-1)

        beta = torch.sigmoid(self.intensity_beta_raw)
        lam_new = beta * lam_prev + 1.0

        slot = self._event_slot(obs).to(torch.float32)       # [B]
        slot_feat = g.new_zeros((B, self.N_EVENT))
        for i in range(self.N_EVENT):
            slot_feat[:, i] = (slot == float(i)).to(g.dtype)

        ctx = torch.cat(
            [g, m_new, lam_new.unsqueeze(-1), slot_feat], dim=-1
        )                                                    # [B,60]
        return ctx, ctx
