import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 56, batch_first=True)
        self.event_mix = nn.Linear(4, 4)
        self.register_buffer("retention", torch.tensor([0.65, 0.86, 0.96, 0.99]))

    def _drive(self, obs, x):
        event = obs.previous_event.to(dtype=x.dtype).asinh()
        return self.event_mix(event).tanh()

    def _trace(self, drive, prior):
        r = self.retention.to(dtype=drive.dtype)
        return r * prior + (1 - r) * drive

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            state = x.new_zeros(x.size(0), 60)
        h, trace = state.split((56, 4), dim=-1)
        _, h = self.gru(x.unsqueeze(1), h.contiguous().unsqueeze(0))
        trace = self._trace(self._drive(obs, x), trace)
        context = torch.cat((h[0], trace), dim=-1)
        return context, context

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        if x.size(1) == 0:
            return x.new_empty(x.size(0), 0, 60)
        hidden, _ = self.gru(x)
        drive = self._drive(obs, x)
        trace = drive.new_zeros(drive.size(0), 4)
        history = []
        for event in drive.unbind(dim=1):
            trace = self._trace(event, trace)
            history.append(trace)
        return torch.cat((hidden, torch.stack(history, dim=1)), dim=-1)
