import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 54, batch_first=True)
        self.flow_drive = nn.Linear(4, 2)
        self.register_buffer("retention", torch.tensor([0.65, 0.93, 0.985]))

    def _drive(self, obs, x):
        event = obs.previous_event.to(dtype=x.dtype)
        event = event.sign() * event.abs().log1p()
        return self.flow_drive(event).tanh()

    def _trace(self, drive, prior):
        r = self.retention.to(dtype=drive.dtype).reshape(1, 3, 1)
        return r * prior + (1 - r) * drive.unsqueeze(1)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        fast = self.gru(x)[0]
        if x.size(1) == 0:
            return x.new_empty(x.size(0), 0, 60)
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
        _, fast = self.gru(x.unsqueeze(1), state[:, :54].unsqueeze(0).contiguous())
        prior = state[:, 54:].reshape(x.size(0), 3, 2)
        trace = self._trace(self._drive(obs, x), prior)
        context = torch.cat((fast[0], trace.flatten(1)), dim=-1)
        return context, context
