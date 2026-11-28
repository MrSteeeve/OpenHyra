import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 36, batch_first=True)
        self.ret = nn.Parameter(torch.tensor([0.55, 0.80, 0.95]))
        self.mix = nn.Linear(39 + 11, 60)

    def _slow(self, obs, init=None):
        bt = obs.book_ticks
        dk = (bt[:, :, 0, 0] - bt[:, :, 0, 1]).to(torch.float32)
        v = obs.book_shares.sum(dim=(2, 3)) / (obs.book_shares.sum(dim=(2, 3)).mean(dim=-1, keepdim=True) + 1e-3)
        sgn = torch.sign(obs.previous_event[:, :, 3])
        r = torch.clamp(self.ret, 0.5, 0.995).view(1, 1, 3)
        T = bt.shape[1]
        m = bt.new_zeros((bt.shape[0], 3))
        mem = []
        for t in range(T):
            vc = v[:, t].clamp(0, 5).unsqueeze(-1)
            m = m * r ** vc + (sgn[:, t].unsqueeze(-1) * (1 - r ** vc))
            mem.append(m)
        return torch.stack(mem, dim=1), dk

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        h, _ = self.gru(x)
        slow, _ = self._slow(obs)
        return self.mix(torch.cat([h, slow], dim=-1))

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 36)) if state is None else state[:, :36]
        slow = x.new_zeros((x.size(0), 3)) if state is None else state[:, 36:]
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h = h[0]
        v = obs.book_shares.sum(dim=(2, 3)) / (obs.book_shares.sum(dim=(2, 3)) + 1e-3)
        vc = (obs.book_shares.sum(dim=(2, 3)) / (obs.book_shares.mean(dim=(2, 3)) + 1e-3)).clamp(0, 5).unsqueeze(-1)
        sgn = torch.sign(obs.previous_event[:, 3]).unsqueeze(-1)
        r = torch.clamp(self.ret, 0.5, 0.995).view(1, 3)
        slow = slow * r ** vc + sgn * (1 - r ** vc)
        ctx = self.mix(torch.cat([h, slow], dim=-1))
        return ctx, torch.cat([h, slow], dim=-1)
