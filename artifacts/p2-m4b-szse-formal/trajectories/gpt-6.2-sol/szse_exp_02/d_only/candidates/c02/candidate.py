import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 48, batch_first=True)
        self.pressure = nn.Linear(24, 12)
        self.rate = nn.Parameter(torch.zeros(12))

    def _drive(self, obs, x):
        q = obs.book_shares.to(dtype=x.dtype).clamp_min(0).log1p()
        depth = torch.cat((q[..., 0, :], q[..., 1, :]), dim=-1)
        event = obs.previous_event.to(dtype=x.dtype).clamp(-1e6, 1e6)
        event = event.sign() * event.abs().log1p()
        return self.pressure(torch.cat((depth, event), dim=-1)).tanh()

    def _advance(self, x, drive, state):
        if state is None:
            state = x.new_zeros(x.size(0), 60)
        baseline, trace = state.split((48, 12), dim=-1)
        _, h = self.gru(x.unsqueeze(1), baseline.unsqueeze(0))
        h = h[0]
        alpha = 0.05 + 0.45 * self.rate.sigmoid()
        transient = drive - trace
        next_trace = trace + alpha * transient
        return (
            torch.cat((h, transient), dim=-1),
            torch.cat((h, next_trace), dim=-1),
        )

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        return self._advance(x, self._drive(obs, x), state)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        drive = self._drive(obs, x)
        if x.size(1) == 0:
            return x.new_empty(x.size(0), 0, 60)
        state = None
        out = []
        for t in range(x.size(1)):
            context, state = self._advance(x[:, t], drive[:, t], state)
            out.append(context)
        return torch.stack(out, dim=1)
