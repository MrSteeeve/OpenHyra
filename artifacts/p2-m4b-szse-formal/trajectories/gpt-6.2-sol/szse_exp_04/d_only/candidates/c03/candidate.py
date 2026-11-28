import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 48, batch_first=True)
        self.force = nn.Linear(4, 12, bias=False)
        self.decay = nn.Parameter(torch.linspace(-2.0, 2.0, 12))
        self.event_key = nn.Linear(4, 8, bias=False)
        self.queue_key = nn.Linear(6, 8, bias=False)
        self.route = nn.Linear(8, 12, bias=False)
        nn.init.zeros_(self.route.weight)

    def _forcing(self, obs, x):
        e = obs.previous_event.to(x.dtype)
        e = e.sign() * e.abs().log1p()
        depth = obs.book_shares[..., :, :3].to(x.dtype).clamp_min(0)
        log_depth = depth.log1p()
        touch = log_depth[..., 0]
        weight = (1.0 + touch.mean(dim=-1, keepdim=True)).reciprocal()
        thinness = (1.0 + log_depth).reciprocal().flatten(-2)
        interaction = self.event_key(e).tanh() * self.queue_key(thinness).tanh()
        return weight * (self.force(e) + self.route(interaction)).tanh()

    def _retention(self):
        return 0.55 + 0.43 * self.decay.sigmoid()

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        if x.size(1) == 0:
            return x.new_zeros((x.size(0), 0, 60))
        baseline, _ = self.gru(x)
        forcing = self._forcing(obs, x)
        r = self._retention()
        q = x.new_zeros((x.size(0), 12))
        path = []
        for u in forcing.unbind(dim=1):
            q = r * q + (1.0 - r) * u
            path.append(q)
        return torch.cat((baseline, torch.stack(path, dim=1)), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        baseline, q = state.split((48, 12), dim=-1)
        _, h = self.gru(x.unsqueeze(1), baseline.contiguous().unsqueeze(0))
        r = self._retention()
        q = r * q + (1.0 - r) * self._forcing(obs, x)
        context = torch.cat((h[0], q), dim=-1)
        return context, context
