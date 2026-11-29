import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 24, batch_first=True)
        # persistence-channel projection: signed flow feature from raw_features
        # raw_features is [..., 75]; use a small projection to 12 signed channels
        self.persist_proj = nn.Linear(75, 12)
        # retention rates per channel (M=3 scales x 12 channels = 36)
        init_logit = torch.tensor([0.0, 1.5, 3.0]).repeat_interleave(12).view(3, 12)
        self.retention_logit = nn.Parameter(init_logit)
        # gate combining gru (24) and persistence (36) into 60-d context
        self.mix = nn.Linear(24 + 36, 60)
        self.mix_gate = nn.Linear(24 + 36, 60)
        nn.init.zeros_(self.mix_gate.weight)
        nn.init.constant_(self.mix_gate.bias, -1.0)

    def _split_gru_state(self, state):
        if state is None:
            return None, None
        return state[:, :24], state[:, 24:60]

    def _persistence_update(self, p_feat, persist_state, clock):
        # p_feat: [B, 12], persist_state: [B, 3, 12], clock: [B, 1]
        r = torch.sigmoid(self.retention_logit)  # [3, 12] in (0.5, 0.995) approx
        r = r.clamp(0.5 + 1e-3, 0.995)
        # decay factor per-step bounded by volume clock
        c = clock.clamp(0.0, 4.0)
        decay = torch.exp(-c.view(-1, 1, 1) * (-torch.log(r)).view(1, 3, 12))
        new_state = persist_state * decay + p_feat.unsqueeze(1)
        return new_state

    def _persist_features(self, obs):
        return self.persist_proj(self.raw_features(obs).to(torch.float32))

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,T,32]
        gru_out, _ = self.gru(x)  # [B,T,24]
        B, T, _ = gru_out.shape
        p_feat = self._persist_features(obs)  # [B,T,12]
        clk = self.volume_clock(obs).to(torch.float32)  # [B,T,1]
        persist = gru_out.new_zeros((B, 3, 12))
        outs = []
        # vectorized over T via loop on time but over dense tensors; T<=256 fast
        for t in range(T):
            persist = self._persistence_update(p_feat[:, t], persist, clk[:, t])
            outs.append(persist.reshape(B, 36))
        persist_seq = torch.stack(outs, dim=1)  # [B,T,36]
        z = torch.cat([gru_out, persist_seq], dim=-1)  # [B,T,60]
        g = torch.sigmoid(self.mix_gate(z))
        return g * torch.tanh(self.mix(z)) + (1 - g) * z[:, :, :60]

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,32]
        h_gru_prev, persist_prev = self._split_gru_state(state)
        prior = x.new_zeros((x.size(0), 24)) if h_gru_prev is None else h_gru_prev
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h_gru = h[0]  # [B,24]
        p_feat = self._persist_features(obs)  # [B,12]
        clk = self.volume_clock(obs).to(torch.float32)  # [B,1]
        persist_prev = p_feat.new_zeros((p_feat.size(0), 3, 12)) if persist_prev is None else persist_prev
        persist = self._persistence_update(p_feat, persist_prev, clk)  # [B,3,12]
        z = torch.cat([h_gru, persist.reshape(p_feat.size(0), 36)], dim=-1)
        g = torch.sigmoid(self.mix_gate(z))
        ctx = g * torch.tanh(self.mix(z)) + (1 - g) * z
        next_state = torch.cat([h_gru, persist.reshape(p_feat.size(0), 36)], dim=-1)
        return ctx, next_state
