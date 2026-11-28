import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 54, batch_first=True)
        self.flow_drive = nn.Linear(4, 2)
        self.depth_load = nn.Linear(4, 4, bias=False)
        nn.init.zeros_(self.depth_load.weight)
        self.register_buffer("retention", torch.tensor([0.65, 0.93, 0.985]))
        self.register_buffer("depth_weights", torch.tensor([0.75, 0.25]))

    def _drive(self, obs, x):
        e = obs.previous_event.to(dtype=x.dtype)
        e = e.sign() * e.abs().log1p()
        q = obs.book_shares[..., :2].to(dtype=x.dtype).clamp_min(0)
        depth = (q.log1p() * self.depth_weights.to(dtype=x.dtype)).sum(-1)
        scarcity = (1 + depth).reciprocal()
        load = self.depth_load(e).unflatten(-1, (2, 2)).tanh()
        gain = 1 + 0.25 * (load * scarcity.unsqueeze(-2)).sum(-1)
        return (gain * self.flow_drive(e)).tanh()

    def _trace(self, drive, prior):
        r = self.retention.to(dtype=drive.dtype).reshape(1, 3, 1)
        return r * prior + (1 - r) * drive.unsqueeze(1)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        if x.size(1) == 0:
            return x.new_empty(x.size(0), 0, 60)
        fast, _ = self.gru(x)
        prior = x.new_zeros(x.size(0), 3, 2)
        traces = []
        for drive in self._drive(obs, x).unbind(dim=1):
            prior = self._trace(drive, prior)
            traces.append(prior.flatten(1))
        return torch.cat((fast, torch.stack(traces, dim=1)), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            state = x.new_zeros(x.size(0), 60)
        _, fast = self.gru(
            x.unsqueeze(1), state[:, :54].unsqueeze(0).contiguous()
        )
        prior = state[:, 54:].reshape(x.size(0), 3, 2)
        trace = self._trace(self._drive(obs, x), prior)
        context = torch.cat((fast[0], trace.flatten(1)), dim=-1)
        return context, context
