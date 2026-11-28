import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow

class CandidateLOBWorldModel(ProbeBase):
    # Multiscale geometric memory (C03/C02): sum_m w_m * r_m * h_{m,t-1} + phi(flow)
    # replaces part of the GRU's single fixed timescale with slow-retention channels
    # so long-horizon sign persistence (session_sign_acf_sum, session_flow_vr) is
    # carried in state rather than erased each step.
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        M = 4
        self.M = M
        self.retain = nn.Parameter(torch.linspace(0.55, 0.985, M))
        self.chan_w = nn.Parameter(torch.full((M,), 0.25))
        self.chan_in = nn.Linear(32, M)
        self.chan_norm = nn.LayerNorm(M)
        self.mem_proj = nn.Linear(M, 60)
        self.gate = nn.Linear(32, 60)

    def _mem_step(self, x, h_prev):
        # x: [B,32]; h_prev: [B,M] memory channels
        r = torch.sigmoid(self.retain)  # (0.5, 0.995) range
        feed = self.chan_in(x)          # [B,M] per-channel flow input
        h = r * h_prev + feed
        z = self.chan_norm(h * self.chan_w)
        m = self.mem_proj(z)            # [B,60]
        g = torch.sigmoid(self.gate(x))
        return m * g, h

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,T,32]
        out = self.gru(x)[0]
        B, T, _ = x.shape
        h = x.new_zeros((B, self.M))
        mems = []
        for t in range(T):
            m, h = self._mem_step(x[:, t], h)
            mems.append(m)
        mem = torch.stack(mems, dim=1)
        return out + mem

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            prior = x.new_zeros((x.size(0), 60))
            hmem = x.new_zeros((x.size(0), self.M))
        else:
            prior, hmem = state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        hn = h[0]
        m, hmem2 = self._mem_step(x, hmem)
        ctx = hn + m
        return ctx, (ctx, hmem2)
