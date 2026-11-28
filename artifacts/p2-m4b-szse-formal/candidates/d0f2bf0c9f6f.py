import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.event_latent = nn.Linear(4, 4)
        self.predict = nn.Linear(12, 4, bias=False)
        nn.init.zeros_(self.predict.weight)
        self.fast = nn.GRUCell(36, 48)
        self.register_buffer("retention", torch.tensor([0.80, 0.95, 0.99]))

    def transition(self, x, u, state):
        if state is None:
            state = x.new_zeros(x.size(0), 60)
        fast, slow = state.split((48, 12), dim=-1)
        innovation = u - self.predict(slow).tanh()
        fast = self.fast(torch.cat((x, innovation), dim=-1), fast)
        r = self.retention.to(dtype=slow.dtype)[None, :, None]
        traces = r * slow.unflatten(-1, (3, 4)) + (1 - r) * u[:, None, :]
        return torch.cat((fast, traces.flatten(1)), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        u = self.event_latent(obs.previous_event.to(dtype=x.dtype)).tanh()
        state = self.transition(x, u, state)
        return state, state

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        u = self.event_latent(obs.previous_event.to(dtype=x.dtype)).tanh()
        if x.size(1) == 0:
            return x.new_empty(x.size(0), 0, 60)
        state = None
        contexts = []
        for xt, ut in zip(x.unbind(1), u.unbind(1)):
            state = self.transition(xt, ut, state)
            contexts.append(state)
        return torch.stack(contexts, dim=1)
