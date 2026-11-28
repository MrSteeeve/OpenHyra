import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(input_projection(32), nn.Tanh())
        self.to_gates = nn.Linear(32, 6)          # slow/transient writes, excite, decay, reset
        self.slow = nn.Linear(32, 40)
        self.fast = nn.Linear(32, 20)
        self.gamma = nn.Parameter(torch.zeros(()))  # softplus -> decay rate of transient
        self.beta = nn.Parameter(torch.zeros(()))   # excitation gain
        self.head = nn.Linear(60, 60)

    def _step_x(self, obs):
        return self.encoder(self.raw_features(obs))

    def _advance(self, x, slow, fast):
        g = torch.sigmoid(self.to_gates(x))
        w_s, w_f, excite, reset = g[:, :1], g[:, 1:2], g[:, 2:3], g[:, 3:4]
        decay = torch.sigmoid(self.gamma)                        # in (0,1)
        exc = torch.sigmoid(self.beta) * excite                  # bounded self-excitation
        gamma_f = torch.sigmoid(g[:, 4:5])                       # per-step transient retention
        slow = reset * slow + w_s * self.slow(x)
        fast = (1.0 - exc) * gamma_f * fast + w_f * self.fast(x)
        # exponential pull-in toward slow baseline (permanent vs transient additive read-out)
        slow = slow * decay + (1.0 - decay) * slow
        ctx = torch.cat([slow, fast], dim=-1)
        ctx = self.head(ctx)
        return ctx, slow, fast

    def sequence_context(self, obs):
        x = self._step_x(obs)
        B, T, _ = x.shape
        slow = x.new_zeros((B, 40))
        fast = x.new_zeros((B, 20))
        outs = []
        for t in range(T):
            c, slow, fast = self._advance(x[:, t], slow, fast)
            outs.append(c)
        return torch.stack(outs, dim=1)

    def step_context(self, obs, state):
        x = self._step_x(obs)
        if state is None:
            slow = x.new_zeros((x.size(0), 40))
            fast = x.new_zeros((x.size(0), 20))
        else:
            slow, fast = state
        c, slow, fast = self._advance(x, slow, fast)
        return c, (slow, fast)
