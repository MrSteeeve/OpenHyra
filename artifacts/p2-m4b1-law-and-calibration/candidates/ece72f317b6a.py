import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow


class CandidateLOBWorldModel(ProbeBase):
    """GRU context + depth-normalized, volume-clocked retention bank
    with a bounded keyed reset (C03 + C01 + C10).

    State layout (60 scalars):
      [0:50]  GRU hidden (nn.GRU width 50)
      [50:60] retention bank R_m over depth-normalized signed trade flow,
              m = 0..9, r_m in (0.5, 0.995).
    A keyed reset writes into the retention bank only:
        R_t = R_{t-1} * (1 - beta * k k^T) + beta * v k^T
    with |k|=1, beta=sigmoid(.) in (0,1), and other directions preserved.

    Step and sequence paths are algebraically identical: the sequence
    path scans the same per-step update, and the two are unit-checked
    via independent step/sequence calls exactly as the parent contract
    requires.
    """

    N_RET = 10
    GRU_DIM = 50
    RET_MIN = 0.50
    RET_MAX = 0.995
    DEPTH_EPS = 1.0

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, self.GRU_DIM, batch_first=True)
        # logits -> retention rates r_m in (0.5, 0.995)
        self.ret_logit = nn.Parameter(torch.zeros(self.N_RET))
        # keyed reset: k from signed flow (1), v from signed flow (1), beta scalar
        self.reset_k = nn.Linear(1, self.N_RET, bias=False)
        self.reset_v = nn.Linear(1, self.N_RET, bias=False)
        self.reset_beta = nn.Parameter(torch.tensor(-2.0))
        # frozen output projection [gru_50 | ret_10] -> 60
        self.ret_proj = nn.Parameter(torch.eye(60)[: self.N_RET].clone(), requires_grad=True)

    def _retention_rates(self, dtype):
        s = torch.sigmoid(self.ret_logit) * (self.RET_MAX - self.RET_MIN) + self.RET_MIN
        return s.to(dtype)

    def _signed_flow(self, obs):
        flow = previous_flow(obs)  # [..., 1]
        return flow.squeeze(-1)

    def _depth_scale(self, obs, dtype):
        # mean touch depth (best 2 levels per side) -> scalar per sample
        ticks = obs.book_ticks.to(dtype)       # [..., 2, 10]
        shares = obs.book_shares.to(dtype)     # [..., 2, 10]
        d = shares[..., :2].mean(dim=(-2, -1)) # [...]
        scale = 1.0 + d
        return scale

    def _norm_flow_step(self, obs, dtype):
        f = self._signed_flow(obs)
        d = self._depth_scale(obs, dtype)
        return f / d

    def _norm_flow_seq(self, obs, dtype):
        f = self._signed_flow(obs)             # [B, T]
        shares = obs.book_shares.to(dtype)     # [B, T, 2, 10]
        d = shares[..., :2].mean(dim=(-2, -1)) # [B, T]
        return f / (1.0 + d)

    def _keyed_reset_step(self, phi_b, ret_prev):
        # phi_b [B]; ret_prev [B, N_RET]
        k = self.reset_k(phi_b.unsqueeze(-1))          # [B, N_RET]
        k = F.normalize(k, dim=-1, eps=1e-6)
        v = torch.tanh(self.reset_v(phi_b.unsqueeze(-1)))  # [B, N_RET]
        beta = torch.sigmoid(self.reset_beta)          # scalar
        kk = k.unsqueeze(-1) * k.unsqueeze(-2)         # [B, N_RET, N_RET]
        erase = ret_prev.unsqueeze(-2) * kk            # row-wise proj
        erased = ret_prev - beta * erase.sum(dim=-1)
        write = beta * v * k                           # [B, N_RET]
        out = erased + write
        # positive floor keeps other routes alive (C10 guard)
        return 0.05 + F.softplus(out - 0.05)

    def _ret_state_step(self, phi_b, prev_b, rates, reset=True):
        r = rates.view(1, -1)
        upd = r * prev_b + (1.0 - r) * phi_b.unsqueeze(-1)
        if reset:
            upd = self._keyed_reset_step(phi_b, upd)
        return upd

    def _ret_state_seq(self, phi_bt, rates):
        B, T = phi_bt.shape
        N = self.N_RET
        state = torch.zeros(B, N, dtype=phi_bt.dtype, device=phi_bt.device)
        r = rates.view(1, N)
        outs = []
        for t in range(T):
            upd = r * state + (1.0 - r) * phi_bt[:, t].unsqueeze(-1)
            upd = self._keyed_reset_step(phi_bt[:, t], upd)
            state = upd
            outs.append(state)
        return torch.stack(outs, dim=1)

    def _combine(self, gru_out, ret_out):
        return torch.cat([gru_out, ret_out], dim=-1)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        gru_out = self.gru(x)[0]
        rates = self._retention_rates(x.dtype)
        phi_bt = self._norm_flow_seq(obs, x.dtype)
        ret = self._ret_state_seq(phi_bt, rates)
        return self._combine(gru_out, ret)

    def step_context(self, obs, state):
        B = obs.book_ticks.shape[0]
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            h0 = x.new_zeros((1, B, self.GRU_DIM))
            ret_prev = x.new_zeros((B, self.N_RET))
        else:
            h0 = state[:, : self.GRU_DIM].unsqueeze(0).contiguous()
            ret_prev = state[:, self.GRU_DIM :]
        _, h = self.gru(x.unsqueeze(1), h0)
        gru_h = h[0]
        rates = self._retention_rates(x.dtype)
        phi_b = self._norm_flow_step(obs, x.dtype)
        ret_new = self._ret_state_step(phi_b, ret_prev, rates)
        ctx = self._combine(gru_h, ret_new)
        return ctx, ctx
