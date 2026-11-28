import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.flow = nn.Linear(4, 2, bias=False)
        self.mix = nn.Parameter(torch.zeros(4, 2))
        self.gru = nn.GRUCell(36, 52)
        self.register_buffer(
            "retention", torch.tensor([0.60, 0.85, 0.96, 0.99]).view(1, 4, 1)
        )

    def _update(self, x, event, own, state):
        if state is None:
            state = x.new_zeros(x.size(0), 60)
        memory = state[:, :8].reshape(x.size(0), 4, 2)
        flow = self.flow(event.to(dtype=x.dtype)).tanh()
        forecast = (memory * self.mix.softmax(dim=0)).sum(dim=1)
        background = 1 - own.to(dtype=x.dtype).unsqueeze(-1)
        innovation = flow - background * forecast
        alpha = background.unsqueeze(-1) * (1 - self.retention.to(x))
        memory = memory + alpha * (flow.unsqueeze(1) - memory)
        hidden = self.gru(
            torch.cat((x, forecast, innovation), dim=-1), state[:, 8:]
        )
        state = torch.cat((memory.flatten(1), hidden), dim=-1)
        return state, state

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        return self._update(x, obs.previous_event, obs.is_own, state)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = None
        contexts = []
        for t in range(x.size(1)):
            context, state = self._update(
                x[:, t], obs.previous_event[:, t], obs.is_own[:, t], state
            )
            contexts.append(context)
        if not contexts:
            return x.new_empty(x.size(0), 0, 60)
        return torch.stack(contexts, dim=1)
