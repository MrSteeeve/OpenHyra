import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        # Project 32 -> key dim 10, value dim 6, beta (scalar logit)
        self.k_proj = nn.Linear(32, 10)
        self.v_proj = nn.Linear(32, 6)
        self.beta_proj = nn.Linear(32, 1)
        self.readout = nn.Linear(60, 60)

    def _keyval(self, x):  # x [B,32]
        k = self.k_proj(x)
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        v = self.v_proj(x)
        beta = torch.sigmoid(self.beta_proj(x)).clamp(0.05, 0.5)  # [B,1]
        return k, v, beta

    def _update(self, x, S):
        # S [B,10,6], x [B,32]
        k, v, beta = self._keyval(x)                # [B,10],[B,6],[B,1]
        # rank-one erase: S <- S - beta*(S k) k^T
        Sk = torch.einsum('bld,bl->bd', S, k)        # [B,6]
        S = S - beta.unsqueeze(-1) * Sk.unsqueeze(1) * k.unsqueeze(-1)
        # write v along k with floor on orthogonal routes
        S = S + beta.unsqueeze(-1) * v.unsqueeze(1) * k.unsqueeze(-1)
        # soft floor keeps orthogonal routes alive
        S = torch.where(S.abs() < 0.05, S * 0.5, S)
        return S

    def _flat(self, S, x):
        return self.readout(torch.cat([S.reshape(S.size(0), -1), x], dim=-1))

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()   # [B,T,32]
        B, T, _ = x.shape
        S = x.new_zeros((B, 10, 6))
        outs = []
        for t in range(T):
            S = self._update(x[:, t], S)
            outs.append(self._flat(S, x[:, t]))
        return torch.stack(outs, dim=1)                   # [B,T,60]

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()   # [B,32]
        S = x.new_zeros((x.size(0), 10, 6)) if state is None else state
        S = self._update(x, S)
        return self._flat(S, x), S
