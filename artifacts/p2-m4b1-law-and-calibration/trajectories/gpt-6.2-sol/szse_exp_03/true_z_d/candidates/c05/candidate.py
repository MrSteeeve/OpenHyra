import torch
from torch import nn
from torch.nn import functional as F

from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.flow_fir = nn.Linear(9, 8, bias=False)
        self.gru = nn.GRU(40, 52, batch_first=True)

    def _flow(self, obs, dtype):
        return previous_flow(obs).to(dtype=dtype).tanh()

    def sequence_context(self, obs):
        encoded = self.encoder(self.raw_features(obs)).tanh()
        flow = self._flow(obs, encoded.dtype).squeeze(-1)
        # Oldest to newest, including the previous event visible at this step.
        taps = F.pad(flow, (8, 0)).unfold(-1, 9, 1)
        filtered = self.flow_fir(taps).tanh()
        inputs = torch.cat((encoded, filtered), dim=-1)
        recurrent, _ = self.gru(inputs)
        return torch.cat((recurrent, filtered), dim=-1)

    def step_context(self, obs, state):
        encoded = self.encoder(self.raw_features(obs)).tanh()
        flow = self._flow(obs, encoded.dtype)
        if state is None:
            hidden = encoded.new_zeros((encoded.size(0), 52))
            history = encoded.new_zeros((encoded.size(0), 8))
        else:
            hidden, history = state.split((52, 8), dim=-1)

        taps = torch.cat((history, flow), dim=-1)
        filtered = self.flow_fir(taps).tanh()
        inputs = torch.cat((encoded, filtered), dim=-1)
        _, hidden_next = self.gru(inputs.unsqueeze(1), hidden.unsqueeze(0))
        hidden_next = hidden_next[0]

        context = torch.cat((hidden_next, filtered), dim=-1)
        next_state = torch.cat((hidden_next, taps[:, 1:]), dim=-1)
        return context, next_state
