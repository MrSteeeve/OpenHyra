from torch import nn
import torch
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(30)
        # 4 geometric memory routes appended to the 60-dim recurrent state
        rhos = torch.tensor([0.0, 0.5, 0.85, 0.97])  # halflives ~ 0, 1, 4.5, 23 events
        self.register_buffer("rhos", rhos)
        self.gru = nn.GRU(30 + 4, 56, batch_first=True)

    def _step_feat(self, obs, prev_mem):
        f = self.raw_features(obs)                      # [..., 75]
        x = self.encoder(f).tanh()                      # [..., 30]
        # signed aggression from previous_event: buy(+1)/sell(-1) magnitude proxy
        pe = obs.previous_event                             # [..., 4]
        sign = torch.sign(pe[..., 0]).to(x.dtype)         # [..., ] signed event
        dt = pe[..., 1].clamp_min(0.0) if pe.size(-1) > 1 else torch.zeros_like(sign)
        decay = torch.exp(-dt.unsqueeze(-1) * 0.1)         # bounded volume-clock-ish
        mem = prev_mem * self.rhos * decay + (1.0 - self.rhos) * sign.unsqueeze(-1)
        return torch.cat([x, mem], dim=-1), mem           # [..., 34], [..., 4]

    def sequence_context(self, obs):
        B, T = obs.previous_event.shape[0], obs.previous_event.shape[1]
        mem = obs.previous_event.new_zeros((B, 4))
        outs = []
        for t in range(T):
            sub = type(obs)(
                book_ticks=obs.book_ticks[:, t],
                book_shares=obs.book_shares[:, t],
                previous_event=obs.previous_event[:, t],
                is_own=obs.is_own[:, t],
            ) if False else _slice(obs, t)
            x, mem = self._step_feat(sub, mem)
            outs.append(x)
        X = torch.stack(outs, dim=1)                       # [B, T, 34]
        H = self.gru(X)[0]                                 # [B, T, 56]
        return torch.cat([H, mem_series(obs, self)], dim=-1).reshape(B, T, 60)

    def step_context(self, obs, state):
        mem = obs.previous_event.new_zeros((obs.previous_event.size(0), 4)) if state is None else state
        x, mem2 = self._step_feat(obs, mem)
        prior = x.new_zeros((x.size(0), 56)) if state is None else None
        # use a zero prior hidden per step for simplicity (memory is carried explicitly)
        _, h = self.gru(x.unsqueeze(1))
        return torch.cat([h[0], mem2], dim=-1), mem2

def _slice(obs, t):
    return type(obs)(
        book_ticks=obs.book_ticks[:, t],
        book_shares=obs.book_shares[:, t],
        previous_event=obs.previous_event[:, t],
        is_own=obs.is_own[:, t],
    )

def mem_series(obs, model):
    B, T = obs.previous_event.shape[0], obs.previous_event.shape[1]
    mem = obs.previous_event.new_zeros((B, 4))
    out = []
    for t in range(T):
        sign = torch.sign(obs.previous_event[:, t, 0]).to(mem.dtype)
        dt = obs.previous_event[:, t, 1].clamp_min(0.0)
        decay = torch.exp(-dt.unsqueeze(-1) * 0.1)
        mem = mem * model.rhos * decay + (1.0 - model.rhos) * sign.unsqueeze(-1)
        out.append(mem)
    return torch.stack(out, dim=1)
