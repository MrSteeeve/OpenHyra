import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # C08 prediction innovation filter: predict phi_hat from previous hidden state
        self.predict = nn.Linear(60, 32)
        # innovation gate, initial bias -2 so innovation is initially weak
        self.gate = nn.Linear(60, 32)
        with torch.no_grad():
            self.gate.bias.fill_(-2.0)
            self.gate.weight.mul_(0.1)
            self.predict.weight.mul_(0.1)
            self.predict.bias.zero_()

    def _innovate(self, x, prior):
        # x: [..., 32], prior: [..., 60]
        pred = self.predict(torch.tanh(prior))
        g = torch.sigmoid(self.gate(torch.tanh(prior)))  # [...,32]
        nu = x - pred
        return x + g * nu

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,T,32]
        B, T, D = x.shape
        h = x.new_zeros((B, 60))
        outs = []
        for t in range(T):
            xt = self._innovate(x[:, t], h)
            out, h = self.gru(xt.unsqueeze(1), h.unsqueeze(0))
            outs.append(out)
        return torch.cat(outs, dim=1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        xt = self._innovate(x, prior)
        _, h = self.gru(xt.unsqueeze(1), prior.unsqueeze(0))
        return h[0], h[0]
