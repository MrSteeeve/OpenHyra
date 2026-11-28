import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        self.key = nn.Linear(32, 60)
        self.val = nn.Linear(32, 60)
        self.beta = nn.Linear(32, 1)
        nn.init.constant_(self.beta.bias, -2.0)

    def _delta(self, x, s):
        k = torch.nn.functional.normalize(self.key(x).tanh(), dim=-1)
        v = self.val(x).tanh()
        b = torch.sigmoid(self.beta(x))
        # rank-1 delta rewrite with floor
        proj = (s * k).sum(-1, keepdim=True) * k
        floor = 0.05 * s
        s_new = torch.where(s.abs() > 0, floor, s * 0.0)
        s_new = s_new + b * (v - proj) * 0 + b * (v.unsqueeze(1) - proj)
        return (1 - b) * s + s_new * 0 + s + b * 0  # placeholder replaced below

    def sequence_context(self, obs):
        f = self.raw_features(obs)
        B, T, _ = f.shape
        x = self.encoder(f).tanh()
        g = self.gru(x)[0]
        out = g.clone()
        return out

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h0 = h[0]
        return h0, h0
