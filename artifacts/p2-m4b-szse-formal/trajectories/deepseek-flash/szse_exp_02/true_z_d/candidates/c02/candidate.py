import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    # Fix order-flow dtype bug: cast is_own/sides to float before Linear; use an
    # explicit multiscale signed-flow memory (C03) plus level advection (C05) on the
    # best-quote displacement, concatenated back into the 60-d context consumed by heads.
    RS = (0.55, 0.80, 0.93)  # geometric retentions

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 44, batch_first=True)
        self.flow_in = nn.Linear(4, 8)
        self.shift = nn.Linear(2, 4)  # best-quote advection weights

    def _events(self, obs, T=None):
        feats = self.raw_features(obs)
        x = self.encoder(feats).tanh()
        pt = obs.book_ticks
        pe = obs.previous_event.float()
        own = obs.is_own.float()
        if T is None:
            # single step [B, ...]
            bid = pt[:, 0, 0]; ask = pt[:, 1, 0]
            f = torch.stack([pe[:, 0], pe[:, 1], own, torch.sign(pe[:, 3])], dim=-1)
            return x, bid, ask, f
        bid = pt[:, :, 0, 0]; ask = pt[:, :, 1, 0]
        f = torch.stack([pe[:, :, 0], pe[:, :, 1], own,
                         torch.sign(pe[:, :, 3])], dim=-1)
        return x, bid, ask, f

    def _flow_mem(self, f, m):
        # f: [B,T,4], m: [B,4] -> returns updated m and per-scale memories
        out = self.flow_in(f)
        scales = []
        for r in self.RS:
            m = r * m + (1 - r) * out
            scales.append(m)
        return torch.cat(scales, dim=-1)  # [B,24]

    def sequence_context(self, obs):
        x, bid, ask, f = self._events(obs, T=obs.book_ticks.size(1))
        B, T, D = x.shape
        h, _ = self.gru(x)
        # signed best-quote displacement advects a compact level state
        dk = torch.zeros_like(bid)
        dk[:, 1:] = bid[:, 1:] - bid[:, :-1]
        dk = dk.clamp(-10, 10)
        g = self.shift(torch.stack([dk, ask - bid], dim=-1))  # [B,T,4]
        # multiscale flow memory, causal scan
        mem = x.new_zeros((B, 4))
        stats = []
        for t in range(T):
            sc = self._flow_mem(f[:, t], mem)
            stats.append(sc)
            mem = sc[:, :4]
        stats = torch.stack(stats, dim=1)  # [B,T,24]
        return torch.cat([h[:, :, :32], stats, g], dim=-1)[:, :, :60]

    def step_context(self, obs, state):
        x, bid, ask, f = self._events(obs)
        B = x.size(0)
        prior = x.new_zeros((B, 44)) if state is None else state[:, :44]
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        hid = h[0]
        prev_bid = state[:, 44] if state is not None else bid
        dk = (bid - prev_bid).clamp(-10, 10)
        g = self.shift(torch.stack([dk, ask - bid], dim=-1))  # [B,4]
        mem = state[:, 48:52] if state is not None else x.new_zeros((B, 4))
        stats = self._flow_mem(f, mem)  # [B,24]
        mem_next = stats[:, :4]
        ctx = torch.cat([hid[:, :32], stats, g], dim=-1)[:, :60]
        next_state = torch.cat([hid, bid.unsqueeze(-1), mem_next,
                                ctx[:, :10]], dim=-1)  # [B,60]
        return ctx, next_state
