import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, level_inputs

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        # +0.5 of GRU size, restoc to 60 context. Recurrent state = GRU 44 + q_t (1,2,5)=10 -> 54, head bias uses context 60.
        self.gru = nn.GRU(32, 44, batch_first=True)
        self.dep = nn.Linear(2 * 10, 2 * 5)          # per-side depletion injection from level updates
        self.dep_scale = nn.Parameter(torch.zeros(10))
        self.gamma_raw = nn.Parameter(torch.tensor(-2.0))  # softplus -> ~0.13
        self.q_decay_log = nn.Parameter(torch.tensor(-1.5))
        self.readout = nn.Linear(44 + 10, 60)
        self.register_buffer("lev_sel", torch.arange(10, dtype=torch.int64))

    def _lev_inject(self, obs):
        B = obs.book_ticks.shape[0]
        bt = obs.book_ticks.reshape(B, 20)
        bs = obs.book_shares.reshape(B, 20).clamp_min(0.0)
        eps = 1.0
        # depth-normalized signed change proxy: use current share balance per level across both sides
        den = bs + eps
        x = (bt / 100.0) * torch.log1p(den)
        x = x.tanh()
        y = self.dep(x)                              # [B,10]
        y = y * self.dep_scale.tanh().unsqueeze(0)
        return y

    def _decay(self, obs):
        B = obs.book_ticks.shape[0]
        # dt proxy from previous_event[:,0] (wait) when present
        dt = obs.previous_event[:, 0].clamp_min(0.0)
        g = torch.nn.functional.softplus(self.gamma_raw)
        return torch.exp(-g * dt).unsqueeze(-1)     # [B,1]

    def _step(self, obs, q_prev):
        x = self.encoder(self.raw_features(obs)).tanh()
        return x, self._lev_inject(obs)

    def sequence_context(self, obs):
        B, T = obs.book_ticks.shape[0], obs.book_ticks.shape[1]
        outs = []
        h = None
        q = None
        for t in range(T):
            o = type(obs)(book_ticks=obs.book_ticks[:, t], book_shares=obs.book_shares[:, t],
                          previous_event=obs.previous_event[:, t], is_own=obs.is_own[:, t])
            out, h, q = self._one(o, h, q)
            outs.append(out)
        return torch.stack(outs, dim=1)

    def _one(self, obs, h, q):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 44)) if h is None else h
        _, hh = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h_new = hh[0]
        if q is None:
            q = x.new_zeros((x.size(0), 10))
        q = self._decay(obs) * q + self._lev_inject(obs)
        ctx = self.readout(torch.cat([h_new, q.tanh()], dim=-1))
        return ctx, h_new, q

    def step_context(self, obs, state):
        if state is None:
            h, q = None, None
        elif isinstance(state, tuple):
            h, q = state
        else:
            h = state[:, :44]
            q = state[:, 44:]
        ctx, h_new, q_new = self._one(obs, h, q)
        return ctx, (h_new, q_new)
