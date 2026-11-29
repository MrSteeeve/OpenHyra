import torch
import torch.nn.functional as F
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """B0 GRU parent + C08 innovation-filter post-correction on the hidden state.

    h_t = A * h_prev + K_t * nu_t,  nu_t = phi(e_t) - phi_hat(h_{t-1})
    where phi(e_t) is a learned scalar projection of the next observed signed-flow
    feature, and phi_hat(h) is a tiny linear prediction of it from the previous
    GRU context. K_t = sigmoid(gate(h_prev, nu_t)) with gate bias -2 so the
    correction starts inert and only opens when the innovation carries signal.
    """
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # phi_hat(h_prev) -> scalar expectation of phi(e_t). Small, causal.
        self.phi_hat = nn.Linear(60, 1)
        # phi(e_t) -> scalar. Consumes 1 prior-flow scalar + bias.
        self.phi_e = nn.Linear(1, 1)
        # Gate: sigmoid(Linear([h_prev, nu]) + (-2))
        self.gate = nn.Linear(61, 1)
        # Retention A: diagonal-ish scalar per hidden dim.
        self.a_logit = nn.Parameter(torch.zeros(60))
        with torch.no_grad():
            self.gate.bias.fill_(-2.0)
            self.phi_hat.weight.mul_(0.01)
            self.phi_e.weight.mul_(0.01)

    @staticmethod
    def _signed_flow_feat(obs):
        # previous_flow(obs) -> [...,1] in {+1,-1}; use -1/0/1 sign of net touch.
        f = previous_flow_feat = None
        # placeholder to appease linters; real call below
        from stochopia.neural.probe_features import previous_flow  # local import
        return previous_flow(obs).float()

    def _phi_e(self, obs_flow_feat):
        # obs_flow_feat: [...,1]
        return self.phi_e(obs_flow_feat)  # [...,1]

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        H = self.gru(x)[0]  # [B,T,60]
        from stochopia.neural.probe_features import previous_flow
        flow_feat = previous_flow(obs).float()  # [B,T,1]
        phi_e = self.phi_e(flow_feat)          # [B,T,1]
        return self._innovation_filter_seq(H, phi_e)

    def _innovation_filter_seq(self, H, phi_e):
        B, T, D = H.shape
        # phi_hat from h_{t-1}: shift by one step, first step uses zero prior.
        h_prev = torch.zeros_like(H)
        h_prev[:, 1:, :] = H[:, :-1, :]
        phi_hat = self.phi_hat(h_prev)          # [B,T,1]
        nu = phi_e - phi_hat                    # [B,T,1]
        gate_in = torch.cat([h_prev, nu], dim=-1)  # [B,T,61]
        K = torch.sigmoid(self.gate(gate_in))   # [B,T,1]
        A = torch.sigmoid(self.a_logit)         # [D]
        out = H.new_zeros(B, T, D)
        h = H.new_zeros(B, D)
        for t in range(T):
            h = A * h + K[:, t, :] * nu[:, t, :]
            out[:, t, :] = h
        return out

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h_now = h[0]                                        # [B,60]
        from stochopia.neural.probe_features import previous_flow
        flow_feat = previous_flow(obs).float()              # [B,1]
        phi_e = self.phi_e(flow_feat)                       # [B,1]
        phi_hat = self.phi_hat(prior)                       # [B,1]
        nu = phi_e - phi_hat                                # [B,1]
        gate_in = torch.cat([prior, nu], dim=-1)            # [B,61]
        K = torch.sigmoid(self.gate(gate_in))               # [B,1]
        A = torch.sigmoid(self.a_logit)                     # [60]
        h_out = A * prior + K * nu
        return h_out, h_out
