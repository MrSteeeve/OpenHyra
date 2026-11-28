import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        # 10x6 = 60 scalar state per sample
        self.n_lvl, self.d = 10, 6
        self.key = nn.Linear(32, self.d)
        self.val = nn.Linear(32, self.d)
        self.beta = nn.Linear(32, 1)
        self.to_ctx = nn.Linear(self.d, 60)
        self.gain = nn.Parameter(torch.zeros(60))

    def _init_state(self, x):
        S = x.new_zeros((x.size(0), self.n_lvl, self.d))
        S[:, :, 0] = 0.05
        return S

    def _step(self, x, S):
        k = self.key(x)                       # [B,d]
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        v = self.val(x)                       # [B,d]
        b = torch.sigmoid(self.beta(x)).squeeze(-1)  # [B]
        # rank-1 selective erase on each level row (shared key across levels)
        kk = k.unsqueeze(1) * k.unsqueeze(1).transpose(-1, -2)  # [B,1,d,d]
        keep = 1.0 - b.view(-1, 1, 1, 1) * kk                   # [B,1,d,d]
        S_new = S.unsqueeze(1) @ keep.squeeze(1)               # [B,n_lvl,d]
        # positive floor across other routes
        S_new = S_new.clamp(min=0.05)
        # write v along k on each level (weighted by beta)
        kv = (k * v).unsqueeze(1)                              # [B,1,d]
        S_new = S_new + b.view(-1, 1, 1) * (v.unsqueeze(1) + kv)
        return S_new

    def _readout(self, S):
        return self.to_ctx(S.mean(dim=1)) + self.gain * 0.0

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()        # [B,T,32]
        B, T, _ = x.shape
        S = self._init_state(x.reshape(B * T, -1)).view(B, self.n_lvl, self.d)
        outs = []
        for t in range(T):
            S = self._step(x[:, t], S)
            outs.append(self._readout(S))
        return torch.stack(outs, dim=1)                        # [B,T,60]

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()        # [B,32]
        S = self._init_state(x) if state is None else state.view(-1, self.n_lvl, self.d)
        S = self._step(x, S)
        return self._readout(S), S.view(-1, self.n_lvl * self.d)
