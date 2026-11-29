import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow, volume_clock


class CandidateLOBWorldModel(ProbeBase):
    """Parent GRU + C02 permanent/transient retention bank (fixes fan-out).

    State layout (60 scalars, unchanged budget):
      [0:50]  GRU hidden (nn.GRU width 50)
      [50:55] slow/persistent components s_0..s_4
      [55:60] transient components q_0..q_4
    Each scale m has:
      s_m' = rho_m * s_m + a_m * u_t
      q_m' = exp(-gamma_m * dt) * q_m + b_m * u_t
    where u_t = (1 - rho_m)-normalized signed volume flow, dt is the
    per-step elapsed time proxy (volume_clock increment, clamped).
    Readout = s_m + q_m for each m -> [B,5]; concatenated 10 scalars.
    Rates restricted: rho_m in (0.5,0.995); gamma_m = softplus(g)>0.
    Step and sequence paths share the same recurrence (bit-identical
    by construction: both do per-step updates with the same ops).
    """

    N_RET = 5
    GRU_DIM = 50
    RHO_MIN = 0.50
    RHO_MAX = 0.995

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, self.GRU_DIM, batch_first=True)
        self.rho_logit = nn.Parameter(torch.zeros(self.N_RET))
        self.gate_a = nn.Parameter(torch.zeros(self.N_RET))
        self.gate_b = nn.Parameter(torch.full((self.N_RET,), -1.0))
        self.gamma_raw = nn.Parameter(torch.zeros(self.N_RET))

    def _params_t(self, dtype):
        rho = torch.sigmoid(self.rho_logit) * (self.RHO_MAX - self.RHO_MIN) + self.RHO_MIN
        a = torch.tanh(self.gate_a)
        b = torch.tanh(self.gate_b)
        gamma = F.softplus(self.gamma_raw) + 1e-3
        return rho.to(dtype), a.to(dtype), b.to(dtype), gamma.to(dtype)

    def _flow_and_dt(self, obs):
        # signed flow: previous trade sign * normalized volume clock increment
        flow = previous_flow(obs).squeeze(-1)                # [...] in {-1,0,1}
        vc = volume_clock(obs).squeeze(-1)                   # [...]
        return flow, vc

    def _ret_step(self, flow_b, dt_b, s_prev, q_prev, params):
        rho, a, b, gamma = params
        u = flow_b.unsqueeze(-1)                             # [B,1]
        s_new = rho.view(1, -1) * s_prev + a.view(1, -1) * u
        decay = torch.exp(-gamma.view(1, -1) * dt_b.unsqueeze(-1))
        q_new = decay * q_prev + b.view(1, -1) * u
        return s_new, q_new

    def _combine(self, gru_out, s_out, q_out):
        return torch.cat([gru_out, s_out + q_out], dim=-1)   # [..., 60]

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()      # [B,T,32]
        gru_out = self.gru(x)[0]                             # [B,T,50]
        B, T, _ = x.shape
        params = self._params_t(x.dtype)
        flow_bt, vc_bt = self._flow_and_dt(obs)              # [B,T]
        # normalized dt proxy: volume-clock increments are nonnegative;
        # clamp to small positive to keep exp finite
        dt_bt = vc_bt.clamp(min=0.0, max=10.0)
        s = x.new_zeros((B, self.N_RET))
        q = x.new_zeros((B, self.N_RET))
        s_list, q_list = [], []
        for t in range(T):
            s, q = self._ret_step(flow_bt[:, t], dt_bt[:, t], s, q, params)
            s_list.append(s)
            q_list.append(q)
        s_out = torch.stack(s_list, dim=1)                   # [B,T,N_RET]
        q_out = torch.stack(q_list, dim=1)
        return self._combine(gru_out, s_out, q_out)

    def step_context(self, obs, state):
        B = obs.book_ticks.shape[0]
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            h0 = x.new_zeros((1, B, self.GRU_DIM))
            s_prev = x.new_zeros((B, self.N_RET))
            q_prev = x.new_zeros((B, self.N_RET))
        else:
            h0 = state[:, : self.GRU_DIM].unsqueeze(0).contiguous()
            s_prev = state[:, self.GRU_DIM : self.GRU_DIM + self.N_RET]
            q_prev = state[:, self.GRU_DIM + self.N_RET :]
        _, h = self.gru(x.unsqueeze(1), h0)
        gru_h = h[0]                                         # [B,50]
        params = self._params_t(x.dtype)
        flow_b, vc_b = self._flow_and_dt(obs)
        dt_b = vc_b.clamp(min=0.0, max=10.0)
        s_new, q_new = self._ret_step(flow_b, dt_b, s_prev, q_prev, params)
        ctx = self._combine(gru_h, s_new, q_new)             # [B,60]
        return ctx, ctx
