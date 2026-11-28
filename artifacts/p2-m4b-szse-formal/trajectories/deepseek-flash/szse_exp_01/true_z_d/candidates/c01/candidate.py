from torch import nn
import torch
from stochopia.neural.probe_features import (
    ProbeBase, input_projection, level_inputs, advect_level_state, volume_clock,
)

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.fast_enc = input_projection(32)
        self.slow_enc = input_projection(32)
        self.fast_gru = nn.GRU(32, 30, batch_first=True)
        self.to_level = nn.Linear(30, 10)
        self.slow_w = nn.Parameter(torch.tensor([0.8, 0.93, 0.98]))
        self.slow_mix = nn.Linear(30 + 10 + 3, 30)
        self.level_read = nn.Linear(10, 10)

    def _split(self, obs):
        xf = self.fast_enc(self.raw_features(obs)).tanh()
        xs = self.slow_enc(self.raw_features(obs)).tanh()
        return xf, xs

    def _slow_step(self, hs, xs, lvl, dk, vol):
        # C03 slow memory via per-scale exponents on retained flow sign
        flow = xs[:, :3]
        r = self.slow_w.clamp(0.5, 0.995)
        r = r.pow(vol.clamp(min=0.1).unsqueeze(-1))
        mem = hs * r + (1 - r) * torch.tanh(flow)
        # C05 advection of leveled queue state by best-quote displacement
        lvl = advect_level_state(lvl, dk, fill=0.0)
        ls = self.level_read(lvl).tanh()
        upd = self.slow_mix(torch.cat([xs, ls, mem], dim=-1)).tanh()
        hs_new = (0.7 * hs + 0.3 * upd)
        lvl = (0.5 * lvl + 0.5 * torch.tanh(self.to_level(xs)))
        return hs_new, lvl

    def sequence_context(self, obs, state=None):
        B, T = obs.book_ticks.shape[0], obs.book_ticks.shape[1]
        xf, xs = self._split(obs)
        fast = self.fast_gru(xf)[0]  # [B,T,30]
        lvl_in = level_inputs(obs)  # [B,T,2,10] side-level queue features
        lvl = lvl_in.new_zeros((B, 10))
        hs = xs.new_zeros((B, 30))
        ctxs = []
        for t in range(T):
            lvl = lvl_in[:, t].mean(dim=1) if lvl_in.dim() == 4 else lvl
            bt = obs.book_ticks[:, t]
            dk = (bt[:, 0, 0] - bt[:, 1, 0]).clamp(-10, 10).float()
            vol = volume_clock(obs.book_shares[:, t].mean(dim=(1, 2)))
            hs, lvl = self._slow_step(hs, xs[:, t], lvl, dk, vol)
            ctxs.append(torch.cat([fast[:, t], hs], dim=-1))
        return torch.stack(ctxs, dim=1)

    def step_context(self, obs, state):
        xf, xs = self._split(obs)
        prior = state if state is not None else (
            xf.new_zeros((xf.size(0), 30)), xs.new_zeros((xs.size(0), 30)),
            xs.new_zeros((xs.size(0), 10)))
        hf, hs, lvl = prior
        _, h = self.fast_gru(xf.unsqueeze(1), hf.unsqueeze(0))
        hf = h[0]
        bt = obs.book_ticks
        dk = (bt[:, 0, 0] - bt[:, 1, 0]).clamp(-10, 10).float()
        vol = volume_clock(obs.book_shares.mean(dim=(1, 2)))
        hs, lvl = self._slow_step(hs, xs, lvl, dk, vol)
        ctx = torch.cat([hf, hs], dim=-1)
        return ctx, (hf, hs, lvl)
