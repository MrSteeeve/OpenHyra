import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 44, batch_first=True)
        self.echo_logit = nn.Parameter(torch.zeros(2))
        self.mix = nn.Linear(44 + 16, 60)
        self.r = (0.62, 0.94)

    def _echo(self, x, e):
        # x: [B,T,32] raw-encoded pressure; e: [B,T,4] previous_event
        B, T, _ = x.shape
        s = torch.sign(e[..., 0]).unsqueeze(-1)  # [B,T,1]
        own = torch.sign(e[..., 3]).unsqueeze(-1)
        press = x[..., :16].mean(dim=-1, keepdim=True)  # [B,T,1]
        src = s + 0.25 * own + 0.25 * press
        _, hg = self.gru(x)
        chans = []
        w = torch.softmax(self.echo_logit, dim=0)
        for k, r in enumerate(self.r):
            acc = x.new_zeros((B, 1))
            outs = []
            for t in range(T):
                acc = r * acc + src[:, t:t+1]
                outs.append(acc)
            chans.append(torch.cat(outs, dim=1))
        echo = torch.cat(chans, dim=-1)  # [B,T,2]
        # broadcast to 16-side concatenation of slow channels
        echo16 = torch.cat([echo.expand(-1, -1, 8), echo.expand(-1, -1, 8)], dim=-1)
        feat = torch.cat([hg[0], echo16], dim=-1)  # [B,T,60]
        return feat, hg[0], echo

    def _step_echo(self, x, e, e_state):
        B = x.size(0)
        s = torch.sign(e[:, 0]).unsqueeze(-1)
        own = torch.sign(e[:, 3]).unsqueeze(-1)
        press = x[..., :16].mean(dim=-1, keepdim=True)
        src = s + 0.25 * own + 0.25 * press
        prev = x.new_zeros((B, 2)) if e_state is None else e_state
        new = torch.stack([self.r[k] * prev[:, k:k+1] + src for k in range(2)], dim=1)[:, :, 0]
        return new

    def sequence_context(self, obs):
        raw = self.raw_features(obs)
        x = self.encoder(raw).tanh()
        feat, _, _ = self._echo(x, obs.previous_event)
        return self.mix(feat)

    def step_context(self, obs, state):
        raw = self.raw_features(obs)
        x = self.encoder(raw).tanh()
        if state is None:
            prior = x.new_zeros((x.size(0), 44))
            echo_prior = None
        else:
            prior, echo_prior = state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        echo = self._step_echo(x, obs.previous_event, echo_prior)
        echo16 = torch.cat([echo.expand(-1, 8), echo.expand(-1, 8)], dim=-1)
        feat = torch.cat([h[0], echo16], dim=-1)
        ctx = self.mix(feat)
        return ctx, (h[0], echo.detach())
