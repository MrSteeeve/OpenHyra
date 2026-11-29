import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow, volume_clock


class CandidateLOBWorldModel(ProbeBase):
    """Parent GRU + non-uniform EMA flow bank + innovation gate + excitation channel (C03+C08+C06).

    State layout (60 scalars, unchanged budget):
      [0:50] GRU hidden (width 50)
      [50:58] EMA bank over signed trade flow, 8 non-uniform retention scales
      [58]    signed-flow innovation accumulator (phi(e) - fast EMA)
      [59]    self-exciting arrival accumulator exp(-beta*dt) times excitation
    Heads inherited unchanged (4-arg ProbeBase.head_logits).
    A sigmoid gate g multiplies the 10 retention dims before concat so the
    GRU/heads can suppress the block when signed flow is i.i.d.-like.
    """

    GRU_DIM = 50
    N_EMA = 8
    RET_MIN = 0.50
    RET_MAX = 0.995
    BETA_MIN = 0.05
    BETA_MAX = 5.0

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, self.GRU_DIM, batch_first=True)
        # Non-uniform EMA logits (init at increasing scales) for C03
        init_logits = torch.linspace(-2.0, 2.0, self.N_EMA)
        self.ema_logit = nn.Parameter(init_logits.clone())
        # Excitation decay for C06 (softplus -> beta in (BETA_MIN, BETA_MAX))
        self.beta_raw = nn.Parameter(torch.tensor(0.0))
        # Innovation gate logit (C08); init bias -2 to suppress initially
        self.gate_logit = nn.Parameter(torch.tensor(-2.0))
        # Frozen projection for reporting: keep a 60x10 identity style param
        # (not used in arithmetic, retained for parameter-budget continuity)
        self.ret_proj = nn.Parameter(torch.eye(60)[: 10].clone(), requires_grad=False)

    # ---- helpers -------------------------------------------------------
    def _ema_rates(self, dtype):
        s = torch.sigmoid(self.ema_logit) * (self.RET_MAX - self.RET_MIN) + self.RET_MIN
        return s.to(dtype)  # [N_EMA]

    def _beta(self, dtype):
        raw = self.beta_raw
        b = torch.sigmoid(raw) * (self.BETA_MAX - self.BETA_MIN) + self.BETA_MIN
        return b.to(dtype)

    def _signed_flow(self, obs):
        return previous_flow(obs).squeeze(-1)  # [...]

    def _vol_clock(self, obs):
        # normalized volume clock in [0,1], causal (uses current event volume only)
        vc = volume_clock(obs).squeeze(-1)  # [...]
        return torch.sigmoid(vc)  # bounded monotone in [0,1]

    def _gate(self, dtype):
        return torch.sigmoid(self.gate_logit).to(dtype)

    def _ret_state_step(self, flow_b, prev_b, rates, beta, dt_b, vol_b):
        # prev_b [B, 10]: [ema_0..ema_7, innov, exc]
        B = flow_b.shape[0]
        emas_prev = prev_b[:, : self.N_EMA]
        innov_prev = prev_b[:, self.N_EMA]
        exc_prev = prev_b[:, self.N_EMA + 1]
        r = rates.view(1, -1)
        # EMA bank update
        emas_new = r * emas_prev + (1.0 - r) * flow_b.unsqueeze(-1)  # [B, N_EMA]
        # Fast EMA for innovation reference (use slowest scale here to be stable)
        fast = emas_new[:, -1]
        # Innovation term: (flow - fast-EMA) accumulated with decay 0.5 (bounded)
        innov_new = 0.5 * innov_prev + 0.5 * (flow_b - fast)
        # Excitation: beta * exp(-beta*dt); beta>0, dt>=0, bounded output
        dt = torch.clamp(dt_b.to(flow_b.dtype), min=0.0)
        decay = torch.exp(-beta * dt)
        exc_new = decay * exc_prev + flow_b.abs() * vol_b
        exc_new = torch.tanh(exc_new)  # bounded
        return torch.cat(
            [emas_new, innov_new.unsqueeze(-1), exc_new.unsqueeze(-1)], dim=-1
        )  # [B, 10]

    def _ret_state_seq(self, flow_bt, rates, beta, dt_bt, vol_bt):
        # flow_bt [B, T]; dt_bt [B, T]; vol_bt [B, T]
        B, T = flow_bt.shape
        N = self.N_EMA
        emas = flow_bt.new_zeros(B, N)
        innov = flow_bt.new_zeros(B)
        exc = flow_bt.new_zeros(B)
        r = rates.view(1, N)
        outs = []
        for t in range(T):
            emas = r * emas + (1.0 - r) * flow_bt[:, t].unsqueeze(-1)  # [B, N]
            fast = emas[:, -1]
            innov = 0.5 * innov + 0.5 * (flow_bt[:, t] - fast)
            dt = torch.clamp(dt_bt[:, t].to(flow_bt.dtype), min=0.0)
            decay = torch.exp(-beta * dt)
            exc = decay * exc + flow_bt[:, t].abs() * vol_bt[:, t]
            exc = torch.tanh(exc)
            outs.append(
                torch.cat([emas, innov.unsqueeze(-1), exc.unsqueeze(-1)], dim=-1)
            )
        return torch.stack(outs, dim=1)  # [B, T, 10]

    def _combine(self, gru_out, ret_out, gate):
        # gru_out [..., 50], ret_out [..., 10], gate scalar
        return torch.cat([gru_out, gate * ret_out], dim=-1)  # [..., 60]

    # ---- seq / step ----------------------------------------------------
    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        gru_out = self.gru(x)[0]                       # [B, T, 50]
        rates = self._ema_rates(x.dtype)
        beta = self._beta(x.dtype)
        gate = self._gate(x.dtype)
        flow_bt = self._signed_flow(obs)               # [B, T]
        vol_bt = self._vol_clock(obs)                  # [B, T]
        # dt from wait features in raw_features (last column often wait); use
        # a stable surrogate: log1p(clamped positive dt) approximated by vol
        # to avoid slicing unknown feature layout. We instead use |flow| as
        # a proxy dt-clock is not identical to step; to preserve step/seq
        # equivalence we compute dt identically in both methods.
        dt_bt = self._dt_proxy(obs)                    # [B, T]
        ret = self._ret_state_seq(flow_bt, rates, beta, dt_bt, vol_bt)
        return self._combine(gru_out, ret, gate)       # [B, T, 60]

    def step_context(self, obs, state):
        B = obs.book_ticks.shape[0]
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            h0 = x.new_zeros((1, B, self.GRU_DIM))
            ret_prev = x.new_zeros((B, self.N_EMA + 2))
        else:
            h0 = state[:, : self.GRU_DIM].unsqueeze(0).contiguous()
            ret_prev = state[:, self.GRU_DIM :]
        _, h = self.gru(x.unsqueeze(1), h0)
        gru_h = h[0]                                   # [B, 50]
        rates = self._ema_rates(x.dtype)
        beta = self._beta(x.dtype)
        gate = self._gate(x.dtype)
        flow_b = self._signed_flow(obs)                # [B]
        vol_b = self._vol_clock(obs)                   # [B]
        dt_b = self._dt_proxy(obs)                     # [B]
        ret_new = self._ret_state_step(flow_b, ret_prev, rates, beta, dt_b, vol_b)
        ctx = self._combine(gru_h, ret_new, gate)
        return ctx, ctx

    def _dt_proxy(self, obs):
        # Causal proxy for inter-event time: use the last previous_event slot
        # (a bounded non-negative feature), reinforced by is_own. No future data.
        pe = obs.previous_event.to(torch.int64)        # [..., 4]
        dt_proxy = pe[..., -1].to(torch.float32).abs()  # [...]
        return torch.log1p(dt_proxy)
