import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        # signed flow memory bank (C03) + transient (C02)
        self.K = 6
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 24, batch_first=True)
        self.mode_lin = nn.Linear(32, self.K)
        # learned positive retention in (0.5, 0.995)
        self.ret_raw = nn.Parameter(torch.zeros(self.K))
        self.decay_raw = nn.Parameter(torch.zeros(1))
        self.out = nn.Linear(24 + self.K + 1, 60)

    def _ret(self):
        return 0.5 + 0.495 * torch.sigmoid(self.ret_raw)

    def _run(self, x, h0, s0, q0):
        # x: [B,T,32];  h: [B,24]; s: [B,K]; q: [B,1]
        r = self._ret()
        g = torch.sigmoid(self.decay_raw)
        hs, ss, qs = [], [], []
        h, s, q = h0, s0, q0
        for t in range(x.size(1)):
            xt = torch.tanh(x[:, t])
            _, hn = self.gru(xt.unsqueeze(1), h.unsqueeze(0))
            h = hn[0]
            # signed flow proxy: net scaled trade direction via first feature (previous_event sign)
            flow = torch.tanh(x[:, t, :1])  # bounded signed scalar
            s = s * r.unsqueeze(0) + flow * self.mode_lin(xt).clamp(-1, 1)
            q = g * q + flow
            hs.append(h); ss.append(s); qs.append(q)
        if hs:
            H = torch.stack(hs, 1)
            S = torch.stack(ss, 1)
            Q = torch.stack(qs, 1)
        else:
            B = x.size(0)
            H = x.new_zeros((B, 0, 24)); S = x.new_zeros((B, 0, self.K)); Q = x.new_zeros((B, 0, 1))
        ctx = self.out(torch.cat([H, S, Q], dim=-1))
        return ctx, h, s, q

    def sequence_context(self, obs):
        B, T = obs.is_own.shape
        x = self.encoder(self.raw_features(obs))
        h0 = x.new_zeros((B, 24))
        s0 = x.new_zeros((B, self.K))
        q0 = x.new_zeros((B, 1))
        ctx, _, _, _ = self._run(x, h0, s0, q0)
        return ctx

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs))
        if state is None:
            B = x.size(0)
            h = x.new_zeros((B, 24)); s = x.new_zeros((B, self.K)); q = x.new_zeros((B, 1))
        else:
            h, s, q = state
        ctx, h, s, q = self._run(x.unsqueeze(1), h, s, q)
        return ctx[:, 0], (h, s, q)
