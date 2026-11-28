import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.flow = nn.Linear(4, 1, bias=False)
        self.gru = nn.GRUCell(38, 54)
        self.register_buffer(
            "retention", torch.tensor([0.60, 0.78, 0.89, 0.95, 0.978, 0.991])
        )

    def _drive(self, previous_event, x):
        event = previous_event.to(dtype=x.dtype)
        return self.flow(event.sign() * event.abs().log1p()).tanh()

    def _update(self, x, drive, state):
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        local, memory = state.split((54, 6), dim=-1)
        retention = self.retention.to(dtype=x.dtype)
        memory = retention * memory + (1.0 - retention) * drive
        local = self.gru(torch.cat((x, memory), dim=-1), local)
        return torch.cat((local, memory), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = self._update(x, self._drive(obs.previous_event, x), state)
        return state, state

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        drive = self._drive(obs.previous_event, x)
        if x.size(1) == 0:
            return x.new_empty((x.size(0), 0, 60))
        state = None
        contexts = []
        for t in range(x.size(1)):
            state = self._update(x[:, t], drive[:, t], state)
            contexts.append(state)
        return torch.stack(contexts, dim=1)
