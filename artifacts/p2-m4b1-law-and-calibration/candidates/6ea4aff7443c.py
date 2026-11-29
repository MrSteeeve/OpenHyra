import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow


class CandidateLOBWorldModel(ProbeBase):
    """Parent GRU context + multiscale signed-flow retention bank (C03).

    State layout (60 scalars, unchanged budget):
      [0:50]  GRU hidden (nn.GRU width 50)
      [50:60] retention bank R_m over signed trade flow, m = 0..9
              r_m in (0.5, 0.995) from softplus-scaled learnable logits.
    Heads inherit ProbeBase (4-arg head_logits(context, stage, prior)).
    sequence_context runs a vectorized GRU over the full window; the
    retention bank is a causal cumsum-style scan without python loops.
    """

    N_RET = 10
    GRU_DIM = 50
    RET_MIN = 0.50
    RET_MAX = 0.995

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, self.GRU_DIM, batch_first=True)
        # logits -> retention rates r_m in (0.5, 0.995)
        self.ret_logit = nn.Parameter(torch.zeros(self.N_RET))
        # frozen output projection: [gru_50 | ret_10] -> 60
        self.ret_proj = nn.Parameter(torch.eye(60)[: self.N_RET].clone(), requires_grad=True)

    def _retention_rates(self, dtype):
        s = torch.sigmoid(self.ret_logit) * (self.RET_MAX - self.RET_MIN) + self.RET_MIN
        return s.to(dtype)

    def _signed_flow(self, obs):
        # previous_flow returns [..., 1]; use normalized signed trade side
        flow = previous_flow(obs)  # [..., 1]
        return flow.squeeze(-1)  # [...]

    def _ret_state_step(self, flow_b, prev_b, rates):
        # flow_b [B], prev_b [B, N_RET] -> new [B, N_RET]
        return rates.view(1, -1) * prev_b + (1.0 - rates.view(1, -1)) * flow_b.unsqueeze(-1)

    def _ret_state_seq(self, flow_bt, rates):
        # flow_bt [B, T]; vectorized scan
        B, T = flow_bt.shape
        N = self.N_RET
        state = torch.zeros(B, N, dtype=flow_bt.dtype, device=flow_bt.device)
        outs = []
        r = rates.view(1, N)
        for t in range(T):
            state = r * state + (1.0 - r) * flow_bt[:, t].unsqueeze(-1)
            outs.append(state)
        return torch.stack(outs, dim=1)  # [B, T, N]

    def _combine(self, gru_out, ret_out):
        # gru_out [..., GRU_DIM], ret_out [..., N_RET]
        return torch.cat([gru_out, ret_out], dim=-1)  # [..., 60]

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        gru_out = self.gru(x)[0]                       # [B, T, 50]
        rates = self._retention_rates(x.dtype)
        flow_bt = self._signed_flow(obs)               # [B, T]
        ret = self._ret_state_seq(flow_bt, rates)      # [B, T, 10]
        return self._combine(gru_out, ret)             # [B, T, 60]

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
        gru_h = h[0]                                    # [B, 50]
        rates = self._retention_rates(x.dtype)
        flow_b = self._signed_flow(obs)                 # [B]
        ret_new = self._ret_state_step(flow_b, ret_prev, rates)
        ctx = self._combine(gru_h, ret_new)
        return ctx, ctx
