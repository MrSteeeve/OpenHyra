import torch
from torch import nn
from stochopia.neural.probe_features import (
    ProbeBase, input_projection, previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.cell = nn.GRUCell(38, 54)
        self.mix = nn.Parameter(torch.zeros(3))
        self.gate = nn.Linear(32, 3)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)

    def _advance(self, x, flow, state):
        if state is None:
            state = x.new_zeros(x.shape[0], 60)
        h, memory, trace = state.split((54, 3, 3), dim=-1)
        r = x.new_tensor((0.60, 0.88, 0.98))
        surprise = flow - (memory * self.mix.softmax(0)).sum(-1, keepdim=True)
        memory = r * memory + (1 - r) * flow
        trace = r * trace + (1 - r) * self.gate(x).sigmoid() * surprise
        h = self.cell(torch.cat((x, memory, trace), dim=-1), h)
        return torch.cat((h, memory, trace), dim=-1)

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        flow = previous_flow(obs).to(x).reshape(x.shape[:-1] + (1,)).tanh()
        return x, flow

    def step_context(self, obs, state):
        x, flow = self._inputs(obs)
        state = self._advance(x, flow, state)
        return state, state

    def sequence_context(self, obs):
        x, flow = self._inputs(obs)
        state = None
        contexts = []
        for t in range(x.size(1)):
            state = self._advance(x[:, t], flow[:, t], state)
            contexts.append(state)
        return torch.stack(contexts, dim=1) if contexts else x.new_empty(
            (x.size(0), 0, 60)
        )
