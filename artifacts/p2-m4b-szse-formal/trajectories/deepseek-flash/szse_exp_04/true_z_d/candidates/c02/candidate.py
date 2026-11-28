import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # C03: multiscale retention rates for signed flow memory
        r = torch.tensor([0.55, 0.75, 0.88, 0.95, 0.98])
        self.register_buffer("retain", r)
        # C06: self-exciting intensity params
        self.hard = nn.Parameter(torch.tensor([-3.0]))
        self.A = nn.Parameter(torch.tensor([0.5]))
        self.B = nn.Parameter(torch.tensor([0.5]))
        self.beta = nn.Parameter(torch.tensor([0.5]))
        # small head to map 6 extra context channels (bounded)
        self.extra = nn.Linear(6, 60)
        self.extra.weight.data.mul_(0.1)
        self.extra.bias.data.zero_()

    def _slow(self, obs, sign, dt):
        # sign [B,T], dt [B,T]; compute causal multiscale EMAs and intensity
        B, T = sign.shape
        retain = self.retain.to(sign.dtype)[None, :]
        m = sign.new_zeros((B, retain.numel()))
        lam = m.new_zeros((B,))
        out = []
        a = torch.sigmoid(self.A)
        b = torch.sigmoid(self.B)
        beta = torch.nn.functional.softplus(self.beta) + 1e-3
        mu = torch.sigmoid(self.hard)
        d = dt.clamp(min=0.0)
        dec = torch.exp(-beta * d)
        for t in range(T):
            s_t = sign[:, t].clamp(-1.0, 1.0)
            m = m * retain + (1.0 - retain) * s_t.unsqueeze(1)
            lam = (mu + a * lam * dec[:, t] + b * s_t.abs()) / (1.0 + a)
            out.append(torch.cat([m, lam.unsqueeze(1)], dim=1))
        return torch.stack(out, dim=1)

    def _apply(self, obs, x):
        # obs sig for flow sign and dt for intensity
        ev = obs.previous_event
        sign = ev[..., 3].clamp(-1.0, 1.0)  # signed event direction
        dt = ev[..., 0].abs()               # waiting-time channel
        slow = self._slow(obs, sign, dt)
        return x, self.extra(slow).tanh()

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        x, e = self._apply(obs, x)
        h = self.gru(x)[0]
        return h + e

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h = h[0]
        x, e = self._apply(_as_seq(obs), x if x.dim() == 3 else x.unsqueeze(1))
        # match sequence: e is [B,1,60], squeeze
        return h + e[:, 0], h + e[:, 0]

def _as_seq(obs):
    # view a single-step observation as length-1 sequence for consistent math
    import types
    from stochopia.neural.probe_features import StepObservation
    if hasattr(obs, "previous_event") and obs.previous_event.dim() == 2:
        return StepObservation(
            book_ticks=obs.book_ticks.unsqueeze(1),
            book_shares=obs.book_shares.unsqueeze(1),
            previous_event=obs.previous_event.unsqueeze(1),
            is_own=obs.is_own.unsqueeze(1),
        )
    return obs
