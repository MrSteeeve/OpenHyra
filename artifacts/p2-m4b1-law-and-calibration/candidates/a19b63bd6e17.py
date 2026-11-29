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
            "half_lives", torch.tensor([4.0, 16.0, 48.0, 96.0])
        )

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        u = previous_flow(obs).to(dtype=work_dtype).clamp(-1.0, 1.0)
        r = torch.exp2(-self.half_lives.to(dtype=work_dtype).reciprocal())
        return x, u, r

    @staticmethod
    def _sequence_flow(u, r):
        # Zero-pad so circular FFT convolution gives linear convolution.
        # Taking the first T samples keeps only present and past inputs.
        t = u.size(1)
        n_fft = 1 << (2 * t - 1).bit_length()
        lag = torch.arange(t, device=u.device, dtype=u.dtype)
        kernel = (1.0 - r) * r.pow(lag[:, None])
        signal_freq = torch.fft.rfft(u, n=n_fft, dim=1)
        kernel_freq = torch.fft.rfft(kernel, n=n_fft, dim=0)
        return torch.fft.irfft(
            signal_freq * kernel_freq.unsqueeze(0), n=n_fft, dim=1
        )[:, :t, :]

    def sequence_context(self, obs):
        x, u, r = self._inputs(obs)
        if x.size(1) == 0:
            return x.new_empty((x.size(0), 0, 60))
        flow = self._sequence_flow(u, r).to(dtype=x.dtype)
        h, _ = self.gru(torch.cat((x, flow), dim=-1))
        return torch.cat((h, flow), dim=-1)

    def step_context(self, obs, state):
        x, u, r = self._inputs(obs)
        if state is None:
            h0 = x.new_zeros((x.size(0), 56))
            flow0 = u.new_zeros((x.size(0), 4))
        else:
            h0, flow0 = state

        flow = r * flow0 + (1.0 - r) * u
        readout = flow.to(dtype=x.dtype)
        gru_input = torch.cat((x, readout), dim=-1).unsqueeze(1)
        _, h = self.gru(gru_input, h0.unsqueeze(0))
        h = h[0]
        context = torch.cat((h, readout), dim=-1)
        return context, (h, flow)
