import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.flow = nn.Linear(32, 2)
        self.forecast = nn.Linear(6, 2, bias=False)
        nn.init.zeros_(self.forecast.weight)
        self.gru = nn.GRU(40, 54, batch_first=True)
        self.register_buffer("retention", torch.tensor([0.75, 0.94, 0.986]))

    def _scan(self, x, traces):
        r = self.retention.to(x).view(1, 3, 1)
        features, history = [], []
        for xt in x.unbind(1):
            prior = traces.flatten(1)
            signal = self.flow(xt).tanh()
            innovation = signal - self.forecast(prior).tanh()
            features.append(torch.cat((xt, prior, innovation), dim=-1))
            traces = r * traces + (1 - r) * signal.unsqueeze(1)
            history.append(traces.flatten(1))
        return torch.stack(features, 1), torch.stack(history, 1), traces

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        if x.size(1) == 0:
            return x.new_zeros((x.size(0), 0, 60))
        z, slow, _ = self._scan(x, x.new_zeros((x.size(0), 3, 2)))
        fast, _ = self.gru(z)
        return torch.cat((fast, slow), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            fast = x.new_zeros((x.size(0), 54))
            traces = x.new_zeros((x.size(0), 3, 2))
        else:
            fast, traces = state
        z, slow, traces = self._scan(x.unsqueeze(1), traces)
        _, h = self.gru(z, fast.unsqueeze(0))
        return torch.cat((h[0], slow[:, 0]), dim=-1), (h[0], traces)
