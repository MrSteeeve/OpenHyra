import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 48, batch_first=True)
        self.event_trace = nn.Linear(4, 4, bias=False)
        self.depth_gate = nn.Linear(2, 12)
        self.register_buffer("retention", torch.tensor([0.65, 0.90, 0.98]))

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        event = obs.previous_event.to(dtype=x.dtype).tanh()
        u = self.event_trace(event).tanh()
        depth = obs.book_shares[..., 0].to(dtype=x.dtype)
        depth = depth.clamp_min(0).log1p()
        gate = 0.5 + self.depth_gate(depth).sigmoid()
        return x, u, gate

    def _advance(self, trace, u):
        r = self.retention.to(dtype=u.dtype).view(1, 3, 1)
        return r * trace + (1 - r) * u.unsqueeze(-2)

    def sequence_context(self, obs):
        x, u, gate = self._inputs(obs)
        b, t = x.shape[:2]
        if t == 0:
            return x.new_empty(b, 0, 60)
        h, _ = self.gru(x)
        trace = x.new_zeros(b, 3, 4)
        history = []
        for j in range(t):
            trace = self._advance(trace, u[:, j])
            history.append(trace.flatten(1))
        return torch.cat((h, gate * torch.stack(history, dim=1)), dim=-1)

    def step_context(self, obs, state):
        x, u, gate = self._inputs(obs)
        b = x.size(0)
        if state is None:
            prior = x.new_zeros(b, 48)
            trace = x.new_zeros(b, 3, 4)
        else:
            prior, trace = state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        trace = self._advance(trace, u)
        context = torch.cat((h[0], gate * trace.flatten(1)), dim=-1)
        return context, (h[0], trace)
