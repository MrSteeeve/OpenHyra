import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    # 60-scalar state = 10 retained-mode cells (5 levels per side-independent)
    # Each mode: retention r_m, volume clock, combined into context.
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        # 10 geometric retention modes: r_m in (0.55, 0.985)
        r_init = torch.linspace(0.55, 0.985, 10)
        r_logit = torch.log(r_init / (1 - r_init))
        self.r_logit = nn.Parameter(r_logit)  # [10]
        self.w = nn.Parameter(torch.ones(10) / 10.0)  # [10]
        # fast 30-dim compress to keep params low
        self.compress = nn.Linear(32 + 10, 30)
        self.readout = nn.Linear(30, 60)

    def _features(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()  # [..., 32]
        # volume clock proxy: normalized log(1+shares) mean over book, bounded
        sh = obs.book_shares
        vol = torch.log1p(sh.clamp(min=0)).mean(dim=(-1, -2))  # [..., ]
        vclock = (vol / (1.0 + vol)).clamp(0.0, 1.0)  # in [0,1]
        return x, vclock

    def _advance(self, modes, x, vclock):
        # modes: [B,10]; update each with retention r_m and driven by signed flow
        r = torch.sigmoid(self.r_logit)  # [10]
        # signed flow summary from previous_event (col 0 = signed event)
        ev = obs_sign = x.new_zeros(x.shape[:-1])  # placeholder to be filled by caller
        return modes, r

    def _step_inner(self, x, vclock, modes):
        r = torch.sigmoid(self.r_logit)  # [10]
        # drive: signed last-trade sign from previous_event is embedded in x via encoder;
        # use first two dims of x as proxy signed-flow driver
        drive = x[..., 0] * 1.0  # signed scalar per sample
        modes = modes * r + drive.unsqueeze(-1) * (1 - r) * vclock.unsqueeze(-1)
        return modes, r

    def sequence_context(self, obs):
        x, vclock = self._features(obs)  # [B,T,32], [B,T]
        B, T, _ = x.shape
        modes = x.new_zeros((B, 10))
        outs = []
        for t in range(T):
            modes, _ = self._step_inner(x[:, t], vclock[:, t], modes)
            z = torch.cat([x[:, t], modes], dim=-1)
            outs.append(torch.tanh(self.compress(z)))
        h = torch.stack(outs, dim=1)  # [B,T,30]
        return self.readout(h)

    def step_context(self, obs, state):
        x, vclock = self._features(obs)
        modes = x.new_zeros((x.size(0), 10)) if state is None else state
        modes, _ = self._step_inner(x, vclock, modes)
        z = torch.cat([x, modes], dim=-1)
        h = torch.tanh(self.compress(z))
        ctx = self.readout(h)
        return ctx, modes
