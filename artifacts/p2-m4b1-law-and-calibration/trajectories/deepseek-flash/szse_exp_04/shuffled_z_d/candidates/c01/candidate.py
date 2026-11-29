import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    """
    C03 multiscale directional persistence on top of B0 GRU.

    GRU hidden reduced 60 -> 54; 6 geometric retention scalars r_m^lag (m=1..6)
    driven by an odd signed-flow coordinate. Retention state [B,6] appended
    to [B,54] => context [B,60]. Total state = 60 scalars.

    Signed-flow driver: linear of raw_features -> 1, tanh-squashed, odd-ish
    (linear with no bias on signed features). Retention: s_m <- r_m * s_{m-1? },
    update: s_m_t = r_m * s_m_prev + (1-r_m) * z_t, with r_m = sigmoid(rho_m)
    in (0.5, 0.995) via rho init so sigmoid hits target mid-range.
    """
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 54, batch_first=True)
        # signed-flow driver: 75 -> 1, no bias (odd under feature sign flip proxy)
        self.driver = nn.Linear(75, 1, bias=False)
        # retention logits; init so sigmoid(rho_m) spread across (0.5, 0.995)
        # targets: 0.55, 0.70, 0.82, 0.90, 0.95, 0.985
        tgt = torch.tensor([0.55, 0.70, 0.82, 0.90, 0.95, 0.985])
        rho = torch.log(tgt / (1.0 - tgt))
        self.retention_rho = nn.Parameter(rho.clone())
        # small projection of [GRU54 | ret6] -> head-visible 60 residual mix
        # but heads consume 60 already, so we just concatenate (54+6=60).
        # A tiny learnable scale on retention to keep influence bounded:
        self.ret_scale = nn.Parameter(torch.tensor(0.5))

    def _retention_coef(self):
        # clamp into (0.5, 0.995)
        r = torch.sigmoid(self.retention_rho)
        return r.clamp(0.5, 0.995)

    def _driver(self, obs):
        # raw_features: [..., 75]
        x = self.raw_features(obs).to(torch.float32)
        z = torch.tanh(self.driver(x))
        return z  # [...,1]

    def _retention_update(self, z_seq, s_prev):
        # z_seq: [B, T] ; s_prev: [B, 6] ; returns [B, T, 6]
        r = self._retention_coef().to(z_seq.dtype)  # [6]
        one_minus_r = 1.0 - r
        s = s_prev
        outs = []
        for t in range(z_seq.size(1)):
            zt = z_seq[:, t:t+1]  # [B,1]
            s = r.unsqueeze(0) * s + one_minus_r.unsqueeze(0) * zt  # [B,6]
            outs.append(s.unsqueeze(1))
        return torch.cat(outs, dim=1)  # [B,T,6]

    def _context_from_parts(self, gru_out, ret_seq):
        # gru_out [B,T,54], ret_seq [B,T,6]
        ret = torch.tanh(self.ret_scale * ret_seq)
        return torch.cat([gru_out, ret], dim=-1)  # [B,T,60]

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,T,32]
        gru_out = self.gru(x)[0]  # [B,T,54]
        z = self._driver(obs).squeeze(-1)  # [B,T]
        B, T = z.shape
        s_prev = z.new_zeros((B, 6))
        ret_seq = self._retention_update(z, s_prev)  # [B,T,6]
        return self._context_from_parts(gru_out, ret_seq)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,32]
        # state is [B,60] = [gru54 | ret6]
        if state is None:
            h0 = x.new_zeros((x.size(0), 54))
            ret_prev = x.new_zeros((x.size(0), 6))
        else:
            h0 = state[:, :54]
            ret_prev = state[:, 54:60]
        _, h = self.gru(x.unsqueeze(1), h0.unsqueeze(0))
        h = h[0]  # [B,54]
        z = self._driver(obs)  # [B,1]
        r = self._retention_coef().to(z.dtype)  # [6]
        ret_new = r.unsqueeze(0) * ret_prev + (1.0 - r).unsqueeze(0) * z  # [B,6]
        ret_b = torch.tanh(self.ret_scale * ret_new)  # [B,6]
        ctx = torch.cat([h, ret_b], dim=-1)  # [B,60]
        return ctx, ctx
