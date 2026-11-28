import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.key = nn.Linear(32, 60)
        self.val = nn.Linear(32, 60)
        self.gate = nn.Linear(32, 1)

    def _cell(self, x, S):
        x = self.encoder(self.raw_features(x)).tanh() if x.dim() < 3 else None
        return S

    def _update(self, feats, S):
        h = self.encoder(feats).tanh()
        k = torch.nn.functional.normalize(self.key(h), dim=-1)
        v = self.val(h).tanh()
        beta = torch.sigmoid(self.gate(h)) * 0.95 + 0.02
        kk = k.unsqueeze(-1) * k.unsqueeze(-2)
        S = S * (1.0 - beta.unsqueeze(-1) * kk) + beta.unsqueeze(-1) * v.unsqueeze(-1) * k
        return S.clamp(-4.0, 4.0)

    def sequence_context(self, obs):
        f = self.raw_features(obs)
        B, T, _ = f.shape
        S = f.new_zeros((B, 60))
        outs = []
        for t in range(T):
            S = self._update(f[:, t], S)
            outs.append(S)
        return torch.stack(outs, dim=1)

    def step_context(self, obs, state):
        S = obs.previous_event.new_zeros((obs.previous_event.size(0), 60)) if state is None else state
        S = self._update(self.raw_features(obs), S)
        return S, S
