import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    # Causal multiscale exponential retention on signed trade flow.
    # 4 rates chosen inside (0.5, 0.995). Retention r^t decays strictly
    # so causal step recursion == sequence Toeplitz formulation.
    R_VALUES = (0.5, 0.9, 0.98, 0.995)
    HIDDEN = 56  # GRU hidden shrinks 60 -> 56 to host 4 EMA scalars in the state

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, self.HIDDEN, batch_first=True)
        # Learned bounded per-scale readout gain; init near 0.05 (softplus(-3)).
        self.ema_scale = nn.Parameter(torch.full((4,), -3.0))

    # ---- helpers -----------------------------------------------------
    @staticmethod
    def _as_flow_feature(flow, like_dim):
        # Ensure previous_flow result ends with a singleton feature dim.
        if like_dim == 2 and flow.dim() == 1:
            return flow.unsqueeze(-1)          # [B] -> [B,1]
        if like_dim == 3 and flow.dim() == 2:
            return flow.unsqueeze(-1)          # [B,T] -> [B,T,1]
        return flow

    def _ema_seq(self, x_flow):
        # x_flow: [B, T, 1]; return causal EMAs [B, T, 4].
        B, T, _ = x_flow.shape
        device, dtype = x_flow.device, x_flow.dtype
        idx = torch.arange(T, device=device, dtype=torch.float32)
        diff = idx[:, None] - idx[None, :]                    # [T,T], i-j
        mask = (diff >= 0).to(dtype)
        diff_clamped = diff.clamp(min=0)
        xin = x_flow.squeeze(-1)                              # [B,T]
        outputs = []
        for r in self.R_VALUES:
            r_t = torch.tensor(float(r), device=device, dtype=dtype)
            W = r_t.pow(diff_clamped) * mask                  # [T,T] causal
            ema_t = torch.einsum("ij,bj->bi", W, xin)         # [B,T]
            outputs.append(ema_t)
        return torch.stack(outputs, dim=-1)                   # [B,T,4]

    def _ema_step(self, x_flow, ema_prev):
        # x_flow: [B,1]; ema_prev: [B,4]; returns [B,4].
        r_vec = torch.tensor(
            self.R_VALUES, device=x_flow.device, dtype=x_flow.dtype
        ).unsqueeze(0)                                        # [1,4]
        return ema_prev * r_vec + x_flow                      # broadcast [B,4]

    # ---- contract methods -------------------------------------------
    def sequence_context(self, obs):
        raw = self.raw_features(obs)                          # [B,T,75]
        x = self.encoder(raw).tanh()                          # [B,T,32]
        h_all = self.gru(x)[0]                                # [B,T,56]

        flow = self._as_flow_feature(self.previous_flow(obs), like_dim=3)
        ema = self._ema_seq(flow)                             # [B,T,4]
        scale = F.softplus(self.ema_scale)                    # [4]
        return torch.cat([h_all, ema * scale], dim=-1)        # [B,T,60]

    def step_context(self, obs, state):
        raw = self.raw_features(obs)                          # [B,75]
        x = self.encoder(raw).tanh()                          # [B,32]
        B = x.size(0)

        if state is None:
            h_prev = x.new_zeros((B, self.HIDDEN))
            ema_prev = x.new_zeros((B, 4))
        else:
            h_prev = state[:, : self.HIDDEN]
            ema_prev = state[:, self.HIDDEN : self.HIDDEN + 4]

        _, h = self.gru(x.unsqueeze(1), h_prev.unsqueeze(0))  # [1,B,56]
        h_new = h[0]                                          # [B,56]

        flow = self._as_flow_feature(self.previous_flow(obs), like_dim=2)
        ema_new = self._ema_step(flow, ema_prev)              # [B,4]

        scale = F.softplus(self.ema_scale)
        context = torch.cat([h_new, ema_new * scale], dim=-1)
        next_state = torch.cat([h_new, ema_new], dim=-1)
        return context, next_state
