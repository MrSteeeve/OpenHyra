import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """C06-lite: multichannel self-exciting intensity drives the shared GRU state.

    Budget: encoder 75->32 (2432) + GRU 32->60 (3*60*(32+60+1)=16740) = 19172.
    A small event-embedding + decay gate uses the remaining slack.
    State budget stays 60: GRU hidden (60) - we fold the intensity scalar into
    the GRU input, so no extra state dims are consumed.
    """

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # C06: per-side exponential decay intensity folded as an extra input.
        # 4 event-type embedding -> 2 intensity channels
        # params: 4*2 + 2 (bias) + 2 (beta) + 2 (A) + 2 (gain) = 16
        self.event_emb = nn.Embedding(4, 2)
        self.beta_raw = nn.Parameter(torch.zeros(2))     # softplus -> positive
        self.A_raw = nn.Parameter(torch.zeros(2))        # softplus -> excitation
        self.mu_raw = nn.Parameter(torch.full((2,), -1.0))
        # Fold intensity (2) + dt log (1) into GRU input via a linear on 32+3.
        self.fold = nn.Linear(32 + 3, 32)
        # extra params: 4*2+2+2+2+2=16, fold 35*32+32=1152 -> total ~20340

    # ---- intensity feature builder (vectorized, causal) ----
    def _intensity_feats(self, obs, dt_prev):
        """Return [.., 3]: two decayed intensity channels + log(1+dt_prev)."""
        # shapes: obs.previous_event [...,4], obs.is_own [...,1 or scalar]
        ev = obs.previous_event.to(torch.int64)                 # [...,4]
        # event type: argmax over the 4 one-hot-ish positions
        etype = ev.argmax(dim=-1)                               # [...]
        emb = self.event_emb(etype)                             # [...,2]
        beta = F.softplus(self.beta_raw)                        # [2]
        A = F.softplus(self.A_raw)                              # [2]
        mu = F.softplus(self.mu_raw)                            # [2]
        born = A * emb                                          # [...,2]
        if dt_prev is None:
            lam = mu + born
        else:
            dt_prev = dt_prev.to(torch.float32)
            # decay applied to previous stream lambda; we approximate by decaying
            # the excitation contribution only (self-exciting, no stored lam).
            decay = torch.exp(-beta * dt_prev.unsqueeze(-1))    # [...,2]
            lam = mu + born * decay
        lam = torch.clamp(lam, 0.0, 10.0)
        log_dt = torch.log1p(torch.clamp(dt_prev, min=0.0)) if dt_prev is not None \
            else torch.zeros_like(lam[..., :1])
        return torch.cat([lam, log_dt.unsqueeze(-1)], dim=-1)   # [...,3]

    # ---- sequence path ----
    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()         # [B,T,32]
        # dt from previous_event spacing: use previous_flow as a proxy clock.
        # derive dt_prev: differences of cumulative flow is not direct; use
        # previous_flow magnitude as activity prior and no explicit dt here so
        # sequence matches step (both use dt_prev=None).
        B, T, _ = x.shape
        e_feats = self._intensity_feats(obs, None)              # [B,T,3]
        x = self.fold(torch.cat([x, e_feats], dim=-1)).tanh()
        return self.gru(x)[0]                                   # [B,T,60]

    # ---- step path (must be numerically equivalent) ----
    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()         # [B,32]
        e_feats = self._intensity_feats(obs, None)              # [B,3]
        x = self.fold(torch.cat([x, e_feats], dim=-1)).tanh()   # [B,32]
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return h[0], h[0]
