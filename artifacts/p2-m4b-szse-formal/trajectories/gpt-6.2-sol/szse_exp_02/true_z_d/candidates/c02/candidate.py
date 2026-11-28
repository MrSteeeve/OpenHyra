import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.event_embed = nn.Linear(4, 2)
        self.mix = nn.Parameter(torch.zeros(3, 2))
        self.register_buffer("retention", torch.tensor([0.80, 0.95, 0.985]))
        self.gru = nn.GRU(34, 54, batch_first=True)

    def _advance(self, x, event, state):
        if state is None:
            state = x.new_zeros(x.size(0), 60)
        fast = state[:, :54]
        traces = state[:, 54:].reshape(x.size(0), 3, 2)
        event = event.to(dtype=self.event_embed.weight.dtype)
        signal = self.event_embed(event.sign() * event.abs().log1p()).tanh()
        forecast = (traces * self.mix.softmax(dim=0)).sum(dim=1)
        innovation = signal - forecast
        r = self.retention.to(dtype=traces.dtype)[None, :, None]
        updated = r * traces + (1 - r) * signal[:, None, :]
        gate_input = torch.cat((x, innovation), dim=-1)
        _, h = self.gru(gate_input.unsqueeze(1), fast.contiguous().unsqueeze(0))
        return torch.cat((h[0], updated.flatten(1)), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        context = self._advance(x, obs.previous_event, state)
        return context, context

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        if x.size(1) == 0:
            return x.new_empty(x.size(0), 0, 60)
        state = None
        contexts = []
        for t in range(x.size(1)):
            state = self._advance(x[:, t], obs.previous_event[:, t], state)
            contexts.append(state)
        return torch.stack(contexts, dim=1)
