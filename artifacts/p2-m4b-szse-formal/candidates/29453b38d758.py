import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(60)
        self.head = nn.Linear(60, 60)
        # multiscale retention scales for signed-flow bank (C03)
        self.register_buffer("rates", torch.tensor([0.5, 0.7, 0.85, 0.95]))
        self.w = nn.Parameter(torch.zeros(4))

    def _memory_step(self, x, prev, sign, volclk):
        # scaled retention r^volclk; rolling bank over 4 scales
        r = self.rates
        decay = (r ** volclk).unsqueeze(-1) if False else (r.unsqueeze(0) ** volclk.unsqueeze(-1))
        bank = prev * decay
        bank = bank + sign.unsqueeze(-1) * self.w.softmax(0) * volclk.unsqueeze(-1)
        return bank

    def _features(self, obs):
        raw = self.raw_features(obs)
        b = raw.shape[0]
        sign = obs.previous_event[..., 2].clamp(-1, 1) if obs.previous_event.shape[-1] > 2 else raw[:, :1]
        return raw, sign

    def _compute(self, obs):
        raw, sign = self._features(obs)
        return raw, sign

    def _step(self, obs, prev_bank):
        raw, sign = self._compute(obs)
        # volume clock from previous_event size column; bounded
        volclk = (0.5 + torch.sigmoid(obs.previous_event[..., 3] / 10.0)).clamp(0.5, 0.995)
        # if prev_bank None (first step) start at zero
        prev_bank = prev_bank if prev_bank is not None else raw.new_zeros((raw.shape[0], 4))
        bank = self._memory_step(raw, prev_bank, sign, volclk)
        # causal readout: project raw features, add bank + depth-normalized imbalance (C01)
        q = obs.book_shares
        bid = q[:, :, 0, :].sum(1) if q.dim() == 4 else q[:, 0, :].sum(1)
        ask = q[:, :, 1, :].sum(1) if q.dim() == 4 else q[:, 1, :].sum(1)
        # handle optional time dim by using last step per sample
        if q.dim() == 5:
            bid = q[:, -1, 0, :].sum(1)
            ask = q[:, -1, 1, :].sum(1)
        imb = (bid - ask) / (bid + ask + 1e-3)
        mix = torch.cat([raw, bank, imb.unsqueeze(-1)], dim=-1)
        ctx = self.head(torch.tanh(mix[:, :60]))
        return ctx, bank

    def step_context(self, obs, state):
        ctx, bank = self._step(obs, state)
        return ctx, bank

    def sequence_context(self, obs):
        raw, sign = self._compute(obs)
        B, T = raw.shape[0], raw.shape[1]
        prev_bank = raw.new_zeros((B, 4))
        out = torch.zeros((B, T, 60), device=raw.device)
        for t in range(T):
            # slice obs fields per step: raw features recomputed via step
            prev_bank = None if t == 0 else prev_bank
            # recompute per-step context using step_context on sliced obs
            sliced = _slice_obs(obs, t)
            ctx, prev_bank = self.step_context(sliced, prev_bank)
            out[:, t] = ctx
        return out


def _slice_obs(obs, t):
    """Return a StepObservation-like view at time t.

    ProbeBase.raw_features accepts a StepObservation; slicing keeps the
    full tensor layout so [B,2,10] book tensors are never collapsed.
    """
    class _S:
        pass
    s = _S()
    s.book_ticks = obs.book_ticks[:, t]
    s.book_shares = obs.book_shares[:, t]
    s.previous_event = obs.previous_event[:, t]
    s.is_own = obs.is_own[:, t]
    return s
