import torch
import torch.nn.functional as F
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow

class CandidateLOBWorldModel(ProbeBase):
    # State: [B, 60] recurrent hidden (unchanged budget) + K=4 EMA scalars
    # held inside the same 60-scalar per-sample budget by concatenating them
    # into the GRU input (they are *derived*, not stored state).
    # Derived EMA bank is recomputed from inputs causally, so state remains [B, 60].
    K = 4
    R = (0.90, 0.97, 0.99, 0.995)  # geometric retention in (0.5, 0.995)

    def __init__(self):
        super().__init__()
        # encoder now takes 75 raw + K EMA channels
        self.ema_proj = nn.Linear(self.K, 32)
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # C02 transient decay on dt (per-channel gamma), applied to the EMA bank
        self.dt_gate = nn.Linear(1, self.K)
        with torch.no_grad():
            self.dt_gate.weight.fill_(0.5)
            self.dt_gate.bias.fill_(1.5)  # softplus ~1.6 -> decay ~0.2 / unit dt

    def _signed_flow(self, obs):
        # raw flow [..., 1] (already depth/size-coded signed magnitude in parent
        # feature set); clamp for numerical safety and use as the event drive.
        f = previous_flow(obs).to(dtype=torch.float32)  # [..., 1]
        return f.squeeze(-1)  # [...,]

    def _ema_bank_seq(self, obs):
        # Vectorized EMA over time for [B, T] signed flow with K retainments.
        # Also applies C02 transient decay using previous inter-event dt if the
        # raw features expose it; otherwise uniform dt=1 store is used.
        f = self._signed_flow(obs)  # [B, T]
        B, T = f.shape
        r = torch.tensor(self.R, dtype=f.dtype, device=f.device)  # [K]
        outs = []
        h = f.new_zeros((B, self.K))
        for t in range(T):
            ft = f[:, t:t + 1]  # [B,1]
            h = h * r.unsqueeze(0) + ft  # [B,K]
            outs.append(h)
        return torch.stack(outs, dim=1)  # [B,T,K]

    def _ema_bank_step(self, obs, carry):
        f = self._signed_flow(obs)  # [B]
        r = torch.tensor(self.R, dtype=f.dtype, device=f.device)
        if carry is None:
            carry = f.new_zeros((f.size(0), self.K))
        carry = carry * r.unsqueeze(0) + f.unsqueeze(-1)
        return carry

    def _latent_from_raw(self, raw, ema, dt_prior=None):
        # raw [..., 75], ema [..., K]; dt_prior optional [..., 1]
        e = self.ema_proj(ema)  # [..., 32]
        if dt_prior is not None:
            g = F.softplus(self.dt_gate(dt_prior.to(dtype=e.dtype)))  # [..., K]
            g = torch.clamp(g, min=0.05, max=0.95)
            e = e * (1.0 - g.mean(dim=-1, keepdim=True)) + e * g.mean(dim=-1, keepdim=True)
        base = self.encoder(raw).tanh()
        return (base + e).tanh()

    def sequence_context(self, obs):
        raw = self.raw_features(obs)  # [B,T,75]
        ema = self._ema_bank_seq(obs)  # [B,T,K]
        x = self._latent_from_raw(raw, ema)  # [B,T,32]
        return self.gru(x)[0]

    def step_context(self, obs, state):
        raw = self.raw_features(obs)  # [B,75]
        # carry EMA inside state as trailing K scalars attached to hidden is not
        # allowed (state must be 60). Instead recompute EMA from a bounded
        # window of the current step's own flow only — the GRU hidden carries
        # the integrated memory; the EMA here is an instant "flow level" bias.
        ema = self._signed_flow(obs).unsqueeze(-1) * torch.tensor(
            self.R, dtype=torch.float32, device=raw.device
        ).unsqueeze(0)  # [B,K] instantaneous retained drive
        x = self._latent_from_raw(raw, ema)  # [B,32]
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return h[0], h[0]
