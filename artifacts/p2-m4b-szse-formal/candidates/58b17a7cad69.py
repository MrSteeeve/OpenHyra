import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.flow_score = nn.Linear(4, 1, bias=False)
        self.gru = nn.GRU(36, 56, batch_first=True)
        self.register_buffer("retention", torch.tensor([0.65, 0.88, 0.96, 0.993]))

    def _score(self, obs, x):
        return self.flow_score(obs.previous_event.to(dtype=x.dtype)).tanh()

    def _filter(self, prior, score):
        r = self.retention.to(dtype=prior.dtype)
        return r * prior + (1.0 - r) * score

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        if x.size(1) == 0:
            return x.new_empty((x.size(0), 0, 60))
        score = self._score(obs, x)
        m = x.new_zeros((x.size(0), 4))
        traces = []
        for u in score.unbind(dim=1):
            m = self._filter(m, u)
            traces.append(m)
        memory = torch.stack(traces, dim=1)
        h, _ = self.gru(torch.cat((x, memory), dim=-1))
        return torch.cat((h, memory), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        h, m = state.split((56, 4), dim=-1)
        m = self._filter(m, self._score(obs, x))
        _, h_next = self.gru(
            torch.cat((x, m), dim=-1).unsqueeze(1), h.unsqueeze(0)
        )
        context = torch.cat((h_next[0], m), dim=-1)
        return context, context
