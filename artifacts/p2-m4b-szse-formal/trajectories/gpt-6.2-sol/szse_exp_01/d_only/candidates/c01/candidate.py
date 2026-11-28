import torch
from torch import nn
from torch.nn import functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.baseline = nn.GRU(32, 40, batch_first=True)
        self.drive = nn.Linear(32, 20)
        self.decay = nn.Parameter(torch.linspace(-2.5, 0.3, 20))
        self.transient_readout = nn.Linear(20, 60, bias=False)

    def _advance(self, x, state):
        if state is None:
            b = x.new_zeros(x.size(0), 40)
            q = x.new_zeros(x.size(0), 20)
        else:
            b, q = state

        _, h = self.baseline(x.unsqueeze(1), b.unsqueeze(0))
        b = h[0]
        gamma = F.softplus(self.decay) + 0.001
        retention = torch.exp(-gamma)
        q = retention * q - torch.expm1(-gamma) * self.drive(x).tanh()
        context = F.pad(b, (0, 20)) + self.transient_readout(q)
        return context, (b, q)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        return self._advance(x, state)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = None
        contexts = []
        for xt in x.unbind(dim=1):
            context, state = self._advance(xt, state)
            contexts.append(context)
        if not contexts:
            return x.new_empty(x.size(0), 0, 60)
        return torch.stack(contexts, dim=1)
