import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    # C06 multichannel self-exciting intensity grafted onto a GRU context.
    # K=4 channels derived from (book, event) via small linear reads; state = 4 lambdas.
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 40, batch_first=True)
        self.K = 4
        self.mu = nn.Parameter(torch.full((self.K,), -1.0))
        self.beta = nn.Parameter(torch.full((self.K,), -1.0))
        self.exc = nn.Linear(4 + 20, self.K)  # phi(e_prev) from signed book summary
        self.exc_gain = nn.Parameter(torch.zeros(self.K))
        self.readout = nn.Linear(self.K, 20)
        self.prior = nn.Linear(40, 20)

    def _phi(self, obs):
        # near-causal summary from current books + previous_event (no future)
        bt = obs.book_ticks  # [..,2,10]
        bs = obs.book_shares
        pe = obs.previous_event
        depth = (bs.sum(dim=(-1, -2), keepdim=False).clamp_min(1.0)).log()
        spread = (bt[..., 1, 0] - bt[..., 0, 0]).unsqueeze(-1)
        return torch.cat([pe, depth.unsqueeze(-1), spread], dim=-1)  # [.., 4+1+1] -> padded below

    def _phi_padded(self, obs):
        bt = obs.book_ticks
        bs = obs.book_shares
        pe = obs.previous_event
        depth = bs.sum(dim=(-1, -2)).clamp_min(1.0).log().unsqueeze(-1)
        spread = (bt[..., 1, 0] - bt[..., 0, 0]).unsqueeze(-1)
        ob = bs[..., 0, 0] - bs[..., 1, 0]
        obn = ob / (bs.sum(dim=(-1, -2)).clamp_min(1.0))
        return torch.cat([pe, depth, spread, obn.unsqueeze(-1)], dim=-1)  # 4+1+1+1=7

    def _exc_pad(self, feats, K):
        return feats
    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,T,32]
        h = self.gru(x)[0]  # [B,T,40]
        phi = self._phi_padded(obs)  # [B,T,7]
        # augment phi channel to 24 input for exc by tiling with event
        phi_in = torch.cat([phi, phi], dim=-1)[..., :24]
        B, T, _ = h.shape
        lam = torch.full((B, self.K), 0.5, device=h.device, dtype=h.dtype)
        log_sig = []
        mu = torch.nn.functional.softplus(self.mu)  # >0
        beta = torch.nn.functional.softplus(self.beta)  # >0
        dt_prev = phi[..., 3].clone()  # use book depth proxy if no explicit dt; fallback small
        # No explicit dt in StepObservation; use bounded positive surrogate from |event|
        dsz = phi[..., :4].abs().sum(-1).clamp_min(1e-3)  # positive pseudo-dt
        for t in range(T):
            decay = torch.exp(-beta.unsqueeze(0) * dsz[:, t:t+1].clamp(0, 5))
            exc_in = self.exc(phi_in[:, t])
            exc = torch.nn.functional.softplus(exc_in) * self.exc_gain.sigmoid()
            lam = mu.unsqueeze(0) + lam * decay + exc
            lam = lam.clamp_min(1e-3)
            log_sig.append(lam.log())
        ls = torch.stack(log_sig, dim=1)  # [B,T,K]
        r = self.readout(ls).tanh()  # [B,T,20]
        c = torch.cat([h, r], dim=-1)  # [B,T,60]
        return c

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,32]
        h_in = x.new_zeros((x.size(0), 40)) if state is None else state[:, :40]
        _, hn = self.gru(x.unsqueeze(1), h_in.unsqueeze(0))
        h = hn[0]  # [B,40]
        phi = self._phi_padded(obs)  # [B,7]
        phi_in = torch.cat([phi, phi], dim=-1)[..., :24]
        if state is None or state.size(-1) < 60:
            lam = h.new_full((x.size(0), self.K), 0.5)
        else:
            lam = state[:, 40:44].exp()  # previous lambdas stored as log
        mu = torch.nn.functional.softplus(self.mu)
        beta = torch.nn.functional.softplus(self.beta)
        dsz = phi[..., :4].abs().sum(-1).clamp_min(1e-3)
        decay = torch.exp(-beta.unsqueeze(0) * dsz.unsqueeze(-1).clamp(0, 5))
        exc_in = self.exc(phi_in)
        exc = torch.nn.functional.softplus(exc_in) * self.exc_gain.sigmoid()
        lam = (mu.unsqueeze(0) + lam * decay + exc).clamp_min(1e-3)
        r = self.readout(lam.log()).tanh()  # [B,20]
        ctx = torch.cat([h, r], dim=-1)  # [B,60]
        next_state = torch.cat([h, lam.log().detach() * 0.0 + lam.log()], dim=-1)  # [B,44] stored
        # pad to 60 for uniform contract
        pad = next_state.new_zeros((next_state.size(0), 16))
        return ctx, torch.cat([next_state, pad], dim=-1)
