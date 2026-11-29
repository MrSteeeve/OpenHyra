import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """B0 + scalar self-exciting intensity memory appended to the 60-d GRU context.

    State budget: GRU hidden 60 + 1 intensity scalar = 61 (real scalars per sample).
    Parameter delta vs B0 (24244): +2 for A,B scalars, +1 for mu, +1 for beta (via softplus) -> well under 28000.
    Actually we pack (mu_raw, logA_raw, logB_raw, beta_raw) into a single nn.Parameter(4) => +4 params.
    """

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # self-exciting intensity parameters (C06): lambda_t = mu + A*lambda_{t-1}*exp(-beta) + B*phi(e_t)
        # bounded via softplus / sigmoid so subcriticality and positivity are automatic.
        self.exc = nn.Parameter(torch.tensor([0.0, -1.0, -1.0, 0.0]))  # mu_raw, logA_raw, logB_raw, beta_raw

    def _exc_params(self, ref):
        mu = F.softplus(self.exc[0].to(ref.dtype)) * 0.5 + 0.05
        A = torch.sigmoid(self.exc[1].to(ref.dtype)) * 0.7      # A in (0, 0.7) -> subcritical with decay
        B = torch.sigmoid(self.exc[2].to(ref.dtype)) * 0.5      # B in (0, 0.5)
        beta = F.softplus(self.exc[3].to(ref.dtype)) * 0.5 + 0.05
        return mu, A, B, beta

    def _event_drive(self, obs):
        # phi(e_t): bounded nonnegative drive from previous event flow magnitude.
        # previous_flow gives [...,1] in [-1,1]-ish; use abs as excitation magnitude.
        phi = torch.abs(self.previous_flow(obs)).clamp(max=1.0)   # [...,1]
        return phi

    def _intensity_out(self, lam):
        # bounded positive transform -> [B,1]
        return F.softplus(lam).clamp(max=8.0)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()          # [B,T,32]
        hseq = self.gru(x)[0]                                    # [B,T,60]
        B, T, _ = hseq.shape
        ref = hseq
        mu, A, Bc, beta = self._exc_params(ref)
        # per-step decay factor; treat unit-step clock as exponential retention
        decay = torch.exp(-beta)                                 # scalar
        phi = self._event_drive(obs).squeeze(-1)                 # [B,T]
        lam = hseq.new_zeros((B,))
        outs = []
        for t in range(T):
            lam = mu + A * lam * decay + Bc * phi[:, t]
            outs.append(lam)
        lam_seq = torch.stack(outs, dim=1)                       # [B,T]
        inten = self._intensity_out(lam_seq).unsqueeze(-1)       # [B,T,1]
        return torch.cat([hseq, inten], dim=-1)                  # [B,T,61]

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()          # [B,32]
        B = x.size(0)
        if state is None:
            h_prev = x.new_zeros((B, 60))
            lam_prev = x.new_zeros((B,))
        else:
            h_prev = state[:, :60]
            lam_prev = state[:, 60]
        _, h = self.gru(x.unsqueeze(1), h_prev.unsqueeze(0))
        h = h[0]                                                 # [B,60]
        ref = h
        mu, A, Bc, beta = self._exc_params(ref)
        decay = torch.exp(-beta)
        phi = self._event_drive(obs).squeeze(-1)                 # [B]
        lam = mu + A * lam_prev * decay + Bc * phi
        inten = self._intensity_out(lam).unsqueeze(-1)           # [B,1]
        ctx = torch.cat([h, inten], dim=-1)                      # [B,61]
        return ctx, ctx
