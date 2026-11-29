import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.excitation = nn.Linear(32, 4)
        self.gru = nn.GRU(36, 56, batch_first=True)
        self.register_buffer(
            "retention", torch.tensor([0.25, 0.65, 0.88, 0.97])
        )

    def _drive(self, x, rate):
        return (1.0 - rate) * self.excitation(x).sigmoid()

    @staticmethod
    def _scan(drive, rate):
        # Zero-initialized affine recurrence. At each doubling, add the
        # preceding block with its contribution discounted to the current step.
        trace = drive
        span = 1
        decay = rate
        while span < drive.size(1):
            trace = torch.cat(
                (
                    trace[:, :span],
                    trace[:, span:] + decay * trace[:, :-span],
                ),
                dim=1,
            )
            span *= 2
            decay = decay.square()
        return trace

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        rate = self.retention.to(dtype=x.dtype)
        trace = self._scan(self._drive(x, rate), rate)
        readout = torch.log1p(trace)
        hidden, _ = self.gru(torch.cat((x, readout), dim=-1))
        return torch.cat((hidden, readout), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        rate = self.retention.to(dtype=x.dtype)
        if state is None:
            hidden = x.new_zeros((x.size(0), 56))
            trace = x.new_zeros((x.size(0), 4))
        else:
            hidden, trace = state.split((56, 4), dim=-1)

        trace = rate * trace + self._drive(x, rate)
        readout = torch.log1p(trace)
        gru_input = torch.cat((x, readout), dim=-1).unsqueeze(1)
        _, next_hidden = self.gru(gru_input, hidden.unsqueeze(0))
        hidden = next_hidden[0]
        context = torch.cat((hidden, readout), dim=-1)
        next_state = torch.cat((hidden, trace), dim=-1)
        return context, next_state
