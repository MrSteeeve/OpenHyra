import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.enc = input_projection(32)
        # order-flow sign readout -> drives multiscale memory input
        self.flow = nn.Linear(32, 1)
        self.imp = nn.Linear(32, 1)
        # 4 geometric retention scales; 4 cols = 4 dims of scale memory
        self.nm = 4
        self.ret = nn.Parameter(torch.tensor([0.55, 0.75, 0.90, 0.98]))
        # per-scale weights on flow sign
        self.w = nn.Parameter(torch.zeros(4))
        # transient impact decay
        self.gamma = nn.Parameter(torch.tensor(0.0))
        # 4-dim multiscale memory + 1 impact + 1 event-intensity = 6 scalars/row -> 60 total
        self.gru = nn.GRU(32 + 6, 60, batch_first=True)

    def _core(self, x, m):
        # x [B,32]; m [B,6] = [4 multiscale mem, impact, intensity]
        return torch.cat([x, m], dim=-1)

    def _upd(self, x, m):
        f = torch.sigmoid(self.flow(x))            # [B,1] signed flow strength
        u = self.imp(x)                             # [B,1] event impulse
        r = torch.sigmoid(self.ret)                 # in (0,1), 4 scales
        mm = m[:, :4] * r.unsqueeze(0) + f * torch.tanh(self.w).unsqueeze(0)
        q = torch.exp(-torch.nn.functional.softplus(self.gamma)) * m[:, 4:5] + u
        lam = 0.9 * m[:, 5:6] + torch.relu(u)
        return torch.cat([mm, q, lam], dim=-1)

    def sequence_context(self, obs):
        x = self.enc(self.raw_features(obs))
        B, T, _ = x.shape
        m = x.new_zeros((B, 6))
        outs = []
        h = x.new_zeros((1, B, 60))
        for t in range(T):
            m = self._upd(x[:, t], m)
            o, h = self.gru(self._core(x[:, t], m).unsqueeze(1), h)
            outs.append(o)
        return torch.cat(outs, dim=1)

    def step_context(self, obs, state):
        x = self.enc(self.raw_features(obs)).tanh()
        if state is None:
            m = x.new_zeros((x.size(0), 6))
            h = x.new_zeros((1, x.size(0), 60))
        else:
            m, h = state
        m = self._upd(x, m)
        o, h = self.gru(self._core(x, m).unsqueeze(1), h)
        return o[:, 0], (m, h)
