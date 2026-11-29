import torch
from torch import nn

from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(36, 56, batch_first=True)
        self.register_buffer(
            "flow_retention", torch.tensor([0.82, 0.93, 0.975, 0.99])
        )
        # 23,420 trainable parameters given B0's shared ProbeBase.
        # Recurrent state: 56 GRU scalars + 4 flow scalars.

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        flow = previous_flow(obs).to(dtype=x.dtype).tanh()  # [B, T, 1]
        steps = x.size(1)
        if steps == 0:
            return x.new_empty((x.size(0), 0, 60))

        # Zero-padded linear convolution implements the zero-state
        # recurrence. Retain only the causal prefix.
        fft_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        r = self.flow_retention.to(dtype=x.dtype).to(dtype=fft_dtype)
        lag = torch.arange(steps, device=x.device, dtype=fft_dtype)
        kernel = r.unsqueeze(0).pow(lag.unsqueeze(1))
        kernel = kernel * (1.0 - r)
        n_fft = 1 << (2 * steps - 2).bit_length()
        signal_f = torch.fft.rfft(flow.to(dtype=fft_dtype), n=n_fft, dim=1)
        kernel_f = torch.fft.rfft(kernel, n=n_fft, dim=0)
        memory = torch.fft.irfft(signal_f * kernel_f, n=n_fft, dim=1)
        memory = memory[:, :steps, :].to(dtype=x.dtype)

        hidden, _ = self.gru(torch.cat((x, memory), dim=-1))
        return torch.cat((hidden, memory), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        flow = previous_flow(obs).to(dtype=x.dtype).tanh()  # [B, 1]
        if state is None:
            state = x.new_zeros((x.size(0), 60))

        prior_hidden = state[:, :56].contiguous()
        prior_memory = state[:, 56:]
        r = self.flow_retention.to(dtype=x.dtype)
        memory = r * prior_memory + (1.0 - r) * flow
        gru_input = torch.cat((x, memory), dim=-1).unsqueeze(1)
        _, hidden = self.gru(gru_input, prior_hidden.unsqueeze(0))
        context = torch.cat((hidden[0], memory), dim=-1)
        return context, context
