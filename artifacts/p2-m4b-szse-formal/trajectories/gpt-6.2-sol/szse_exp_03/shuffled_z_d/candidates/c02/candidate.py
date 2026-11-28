import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 52, batch_first=True)
        self.event_drive = nn.Linear(4, 2, bias=False)
        self.register_buffer("retention", torch.tensor(
            [0.75, 0.94, 0.982, 0.993]
        ).reshape(1, 4, 1))

    def _drive(self, obs, x):
        return self.event_drive(
            obs.previous_event.to(dtype=x.dtype)
        ).tanh().unsqueeze(-2)

    def _trace(self, prior, drive):
        r = self.retention.to(dtype=drive.dtype)
        return r * prior + (1.0 - r) * drive

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        if x.size(1) == 0:
            return x.new_empty((x.size(0), 0, 60))
        fast, _ = self.gru(x)
        trace = x.new_zeros((x.size(0), 4, 2))
        history = []
        for drive in self._drive(obs, x).unbind(dim=1):
            trace = self._trace(trace, drive)
            history.append(trace.flatten(1))
        return torch.cat((fast, torch.stack(history, dim=1)), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        _, fast = self.gru(x.unsqueeze(1), state[:, :52].unsqueeze(0))
        trace = self._trace(
            state[:, 52:].reshape(x.size(0), 4, 2), self._drive(obs, x)
        )
        context = torch.cat((fast[0], trace.flatten(1)), dim=-1)
        return context, context
