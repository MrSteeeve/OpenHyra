import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 54, batch_first=True)
        self.flow_drive = nn.Linear(4, 2)
        self.forecast = nn.Linear(6, 2, bias=False)
        self.route = nn.Linear(2, 32, bias=False)
        self.gate = nn.Parameter(torch.full((32,), -2.0))
        self.register_buffer("retention", torch.tensor([0.65, 0.93, 0.985]))

    def _drive(self, obs, x):
        event = obs.previous_event.to(dtype=x.dtype)
        return self.flow_drive(event.sign() * event.abs().log1p()).tanh()

    def _update(self, x, drive, prior):
        expected = self.forecast(prior.flatten(1)).tanh()
        correction = self.route(drive - expected).tanh()
        x = x + self.gate.sigmoid() * correction
        r = self.retention.to(dtype=drive.dtype).reshape(1, 3, 1)
        trace = r * prior + (1 - r) * drive.unsqueeze(1)
        return x, trace

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        if x.size(1) == 0:
            return x.new_empty(x.size(0), 0, 60)
        prior = x.new_zeros(x.size(0), 3, 2)
        inputs, traces = [], []
        for xt, drive in zip(x.unbind(1), self._drive(obs, x).unbind(1)):
            xt, prior = self._update(xt, drive, prior)
            inputs.append(xt)
            traces.append(prior.flatten(1))
        fast, _ = self.gru(torch.stack(inputs, dim=1))
        return torch.cat((fast, torch.stack(traces, dim=1)), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            state = x.new_zeros(x.size(0), 60)
        prior = state[:, 54:].reshape(x.size(0), 3, 2)
        x, trace = self._update(x, self._drive(obs, x), prior)
        _, fast = self.gru(
            x.unsqueeze(1), state[:, :54].unsqueeze(0).contiguous()
        )
        context = torch.cat((fast[0], trace.flatten(1)), dim=-1)
        return context, context
