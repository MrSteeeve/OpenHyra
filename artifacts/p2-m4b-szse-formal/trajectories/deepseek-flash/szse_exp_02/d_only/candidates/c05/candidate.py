import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow, volume_clock

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 32, batch_first=True)
        # 3 geometric retention scales for signed flow memory
        self.register_buffer("ret", torch.tensor([0.75, 0.92, 0.985]))
        self.to_ctx = nn.Linear(32 + 6 + 3, 60)

    def _flow_signal(self, book_ticks, book_shares, prev_ev, is_own):
        # depth-normalized signed net queue change at touch, shape [..., 2] (bid,ask)
        # bid shift -> +, ask shift -> -
        dt = book_ticks[..., :, 0]      # [..., 2]
        ds = book_shares[..., :, 0]     # [..., 2]
        eps = 1.0
        depth = book_shares[..., :, 0] + book_shares[..., :, 1] + eps  # [..., 2]
        # signed signed volume change proxy from prev event (signed trade)
        trade = prev_ev[..., 0] * prev_ev[..., 2]
        side = is_own.to(book_ticks.dtype) if hasattr(is_own, "to") else is_own
        # bounded signal
        sig = (trade - 0.5 * (ds[..., 0] - ds[..., 1]) / (depth.mean(-1) + eps))
        sig = torch.tanh(sig) * (1.0 - 0.5 * side)
        return sig  # [...]

    def _mem_update(self, mem, sig):
        # mem [..., 3], sig [...]
        keep = self.ret.to(mem.dtype).view(*([1] * sig.dim()), 3)
        new = keep * mem + (1.0 - keep) * sig.unsqueeze(-1)
        return new

    def _mem_features(self, mem):
        # normalize to keep bounded
        return torch.tanh(mem)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,T,32]
        sig = self._flow_signal(obs.book_ticks, obs.book_shares, obs.previous_event, obs.is_own)  # [B,T]
        vol = volume_clock(obs.book_shares)  # [B,T]
        # volume-clock-signal
        v = torch.sigmoid(vol).to(sig.dtype)
        sig = sig * v
        B, T = sig.shape
        mem = sig.new_zeros((B, 3))
        mems = []
        for t in range(T):
            mem = self._mem_update(mem, sig[:, t])
            mems.append(mem)
        mem_seq = torch.stack(mems, dim=1)  # [B,T,3]
        memf = self._mem_features(mem_seq)   # [B,T,3]
        # innovation as residual to a linear read of the signal
        innov = (sig - torch.cat([sig[:, :1], sig[:, :-1]], dim=1)).unsqueeze(-1)
        feats = torch.cat([x, memf, memf * innov], dim=-1)
        ctx = self.to_ctx(feats)
        return ctx

    def step_context(self, obs, state):
        mem = torch.zeros((obs.book_ticks.size(0), 3), dtype=obs.book_ticks.dtype) if state is None else state
        x = self.encoder(self.raw_features(obs)).tanh()
        sig = self._flow_signal(obs.book_ticks, obs.book_shares, obs.previous_event, obs.is_own)
        v = torch.sigmoid(volume_clock(obs.book_shares)).to(sig.dtype)
        sig = sig * v
        new_mem = self._mem_update(mem, sig)
        memf = self._mem_features(new_mem)
        innov = (sig - 0.0).unsqueeze(-1)
        feats = torch.cat([x, memf, memf * innov], dim=-1)
        ctx = self.to_ctx(feats)
        return ctx, new_mem
