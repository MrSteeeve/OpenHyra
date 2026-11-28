import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        # 75 raw -> 32
        self.encoder = input_projection(32)
        # multiscale flow memory: 4 decay scales, state 4 scalars
        self.register_buffer("r", torch.tensor([0.70, 0.85, 0.94, 0.98]))
        # GRU input = 32 enc + 4 flow memory
        self.gru = nn.GRU(32 + 4, 60, batch_first=True)
        self._flow_init = nn.Parameter(torch.zeros(4))

    def _features(self, obs):
        # raw features [.., 75]
        f = self.raw_features(obs)
        # signed net touch flow from shares [..,2,10] and prev event sign
        sh = obs.book_shares  # [...,2,10]
        dsh_bid = sh[..., 0, :].sum(-1)
        dsh_ask = sh[..., 1, :].sum(-1)
        eps = 1e-3
        flow = (dsh_bid - dsh_ask) / (dsh_bid.abs() + dsh_ask.abs() + eps)
        # previous event signed direction: use first col if int, else magnitude
        pe = obs.previous_event.float()
        sign_in = torch.tanh(pe[..., 0] + pe[..., 1] - pe[..., 2] - pe[..., 3])
        own = obs.is_own.float()
        drive = (flow + 0.5 * sign_in) * (1.0 - 0.5 * own.clamp(0, 1))
        return f, drive

    def _step_x(self, obs, mem):
        f, drive = self._features(obs)
        x = self.encoder(f).tanh()
        r = self.r.to(x.dtype)
        # mem [B,4]; drive [B]
        new_mem = mem * r + drive.unsqueeze(-1) * (1.0 - r).unsqueeze(0)
        if new_mem.shape[-1] == 4 and new_mem.dim() == 2:
            g = torch.cat([x, new_mem], dim=-1)
        else:
            g = torch.cat([x, mem], dim=-1)
        return g, new_mem

    def step_context(self, obs, state):
        if state is None:
            mem = self._flow_init.unsqueeze(0).expand(obs.is_own.size(0), 4).contiguous()
            prior = torch.zeros(obs.is_own.size(0), 60, device=obs.is_own.device)
        else:
            prior, mem = state
        g, mem = self._step_x(obs, mem)
        _, h = self.gru(g.unsqueeze(1), prior.unsqueeze(0))
        h = h[0]
        return h, (h, mem)

    def sequence_context(self, obs):
        B, T = obs.is_own.shape
        f, drive = self._features_seq(obs)
        x = self.encoder(f).tanh()  # [B,T,32]
        r = self.r.to(x.dtype).view(1, 1, 4)
        # geometric filter
        mem = torch.empty(B, T, 4, device=x.device, dtype=x.dtype)
        cur = self._flow_init.unsqueeze(0).expand(B, 4).contiguous()
        drive = drive  # [B,T]
        for t in range(T):
            cur = cur * r.view(4) + drive[:, t:t+1] * (1.0 - r.view(4))
            mem[:, t] = cur
        g = torch.cat([x, mem], dim=-1)
        return self.gru(g)[0]

    def _features_seq(self, obs):
        sh = obs.book_shares  # [B,T,2,10]
        dsh_bid = sh[..., 0, :].sum(-1)
        dsh_ask = sh[..., 1, :].sum(-1)
        eps = 1e-3
        flow = (dsh_bid - dsh_ask) / (dsh_bid.abs() + dsh_ask.abs() + eps)
        pe = obs.previous_event.float()
        sign_in = torch.tanh(pe[..., 0] + pe[..., 1] - pe[..., 2] - pe[..., 3])
        own = obs.is_own.float()
        drive = (flow + 0.5 * sign_in) * (1.0 - 0.5 * own.clamp(0, 1))
        f = self.raw_features(obs)
        return f, drive
