import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 52, batch_first=True)
        self.flow = nn.Linear(5, 4)
        self.depth = nn.Linear(2, 4)
        self.decay = nn.Parameter(torch.zeros(2, 4))

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        depth = obs.book_shares[..., 0].to(x).clamp_min(0)
        log_depth = depth.log1p()
        event = obs.previous_event.to(x).clamp(-1e6, 1e6)
        event = event.sign() * event.abs().log1p()
        event = torch.cat((event, obs.is_own.to(x).unsqueeze(-1)), -1)
        gain = torch.sigmoid(self.depth(log_depth))
        scale = torch.rsqrt(1 + log_depth.mean(dim=-1, keepdim=True))
        return x, self.flow(event).tanh() * gain * scale

    def _retention(self):
        base = self.decay.new_tensor([[0.20], [0.85]])
        span = self.decay.new_tensor([[0.50], [0.14]])
        return base + span * self.decay.sigmoid()

    def _advance(self, trace, impulse, retention):
        return retention * trace + (1 - retention) * impulse.unsqueeze(-2)

    def step_context(self, obs, state):
        x, impulse = self._inputs(obs)
        if state is None:
            state = x.new_zeros(x.size(0), 60)
        slow = state[:, :52].unsqueeze(0).contiguous()
        trace = state[:, 52:].reshape(x.size(0), 2, 4)
        _, h = self.gru(x.unsqueeze(1), slow)
        trace = self._advance(trace, impulse, self._retention())
        context = torch.cat((h[0], trace.flatten(1)), -1)
        return context, context

    def sequence_context(self, obs):
        x, impulse = self._inputs(obs)
        if x.size(1) == 0:
            return x.new_zeros(x.size(0), 0, 60)
        h, _ = self.gru(x)
        trace = x.new_zeros(x.size(0), 2, 4)
        retention = self._retention()
        traces = []
        for u in impulse.unbind(dim=1):
            trace = self._advance(trace, u, retention)
            traces.append(trace.flatten(1))
        return torch.cat((h, torch.stack(traces, dim=1)), -1)
