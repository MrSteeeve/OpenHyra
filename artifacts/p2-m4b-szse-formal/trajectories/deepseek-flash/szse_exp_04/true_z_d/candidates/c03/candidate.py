import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # multiscale sign memory: M scales of geometric retention
        self.M = 4
        self.register_buffer("rates", torch.tensor([0.6, 0.82, 0.93, 0.985]))
        self.rate_logit = nn.Parameter(torch.zeros(self.M))
        self.vol_gate = nn.Linear(32, 1)
        self.mem_proj = nn.Linear(self.M, 60)
        self.exc = nn.Linear(32, self.M)
        self.beta_logit = nn.Parameter(torch.zeros(self.M) - 2.0)

    def _rates(self):
        r = 0.5 + 0.49 * torch.sigmoid(self.rate_logit + torch.logit(
            (self.rates - 0.5) / 0.49))
        return r

    def _mem_update(self, mem, sign_v, clock, rates, beta):
        # mem: [B,M]; sign_v [B]; clock [B]
        decay = rates.unsqueeze(0) ** clock.unsqueeze(1)
        drive = sign_v.unsqueeze(1) * beta.unsqueeze(0)
        return mem * decay + drive

    def _residual(self, x, mem, signal):
        exc = torch.sigmoid(self.exc(x)) + 1e-4          # [B,M] positive
        proj = self.mem_proj(mem * exc)                   # [B,60]
        return proj * torch.sigmoid(self.vol_gate(x))

    def sequence_context(self, obs):
        f = self.raw_features(obs)                        # [B,T,75]
        x = self.encoder(f).tanh()                        # [B,T,32]
        B, T, _ = x.shape
        h, _ = self.gru(x)                                # [B,T,60]
        sign_v = torch.sign(obs.previous_event[..., 0].clamp(-1, 1)).float()
        vol = f[..., 0:1].abs().clamp(0, 1)
        clock = 1.0 + vol.squeeze(-1)                     # [B,T] bounded
        beta = torch.sigmoid(self.beta_logit)              # [M]
        rates = self._rates()
        mem = x.new_zeros((B, self.M))
        outs = []
        for t in range(T):
            xv = x[:, t]
            before = mem
            mem = self._mem_update(mem, sign_v[:, t], clock[:, t], rates, beta)
            res = self._residual(xv, before, None)
            outs.append(h[:, t] + res)
        return torch.stack(outs, dim=1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            hprev = x.new_zeros((x.size(0), 60))
            memprev = x.new_zeros((x.size(0), self.M))
        else:
            hprev, memprev = state[0], state[1]
        _, h = self.gru(x.unsqueeze(1), hprev.unsqueeze(0))
        h = h[0]
        f = self.raw_features(obs)
        sign_v = torch.sign(obs.previous_event[:, 0].clamp(-1, 1)).float()
        vol = f[:, 0:1].abs().clamp(0, 1)
        clock = 1.0 + vol.squeeze(-1)
        beta = torch.sigmoid(self.beta_logit)
        rates = self._rates()
        mem = self._mem_update(memprev, sign_v, clock, rates, beta)
        res = self._residual(x, memprev, None)
        return (h + res), (h, mem)
