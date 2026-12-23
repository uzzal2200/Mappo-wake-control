"""Actor, centralised critic and attention-based communication module (paper Table 3, Eq. 11 and 19)."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(d_in, d_hid, d_out, n_hidden, act=nn.ReLU):
    layers, d = [], d_in
    for _ in range(n_hidden):
        layers += [nn.Linear(d, d_hid), act()]
        d = d_hid
    return nn.Sequential(*layers, nn.Linear(d, d_out)) if d_out else nn.Sequential(*layers)


class AttentionComm(nn.Module):
    """m_i = sum_j alpha_ij (h_j W_V); queries/keys from raw observations, values from the MLP embedding."""

    def __init__(self, d_s, d=64, mean_field_above=25):
        super().__init__()
        self.mf_above = mean_field_above                      # N > 25 -> parameter-free mean-field pooling (Sec. 5.1)
        self.embed = nn.Sequential(nn.Linear(d_s, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.wq, self.wk = nn.Linear(d_s, d, bias=False), nn.Linear(d_s, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.d = d

    def forward(self, obs, nidx, nmask):
        B, N, ds = obs.shape
        K = nidx.shape[-1]
        h = self.embed(obs)
        flat = nidx.reshape(B, N * K, 1)
        nobs = torch.gather(obs, 1, flat.expand(-1, -1, ds)).view(B, N, K, ds)
        nh = torch.gather(h, 1, flat.expand(-1, -1, self.d)).view(B, N, K, self.d)
        score = (self.wq(obs).unsqueeze(2) * self.wk(nobs)).sum(-1) / math.sqrt(self.d)
        if N > self.mf_above:                                  # m_i = |N_i|^-1 sum_j h_j
            alpha = nmask / nmask.sum(-1, keepdim=True).clamp(min=1)
            return (alpha.unsqueeze(-1) * nh).sum(2), alpha
        alpha = F.softmax(score.masked_fill(~nmask, -1e9), -1) * nmask       # zero message when no neighbour
        return (alpha.unsqueeze(-1) * self.wv(nh)).sum(2), alpha


class Actor(nn.Module):
    """Parameter-shared Gaussian policy; means are tanh-bounded, std from a softplus head (normalised action space)."""

    def __init__(self, d_in, hidden=256):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.body = mlp(d_in, hidden, 0, 3)
        self.mu, self.sigma = nn.Linear(hidden, 2), nn.Linear(hidden, 2)
        nn.init.constant_(self.sigma.bias, -0.43)             # softplus(-0.43) ~ 0.5
        nn.init.orthogonal_(self.mu.weight, 0.01)

    def forward(self, x):
        h = F.relu(self.body(self.norm(x)))
        return torch.tanh(self.mu(h)), F.softplus(self.sigma(h)) + 1e-3


class CentralCritic(nn.Module):
    """Permutation-invariant critic: mean-pooled 64-D turbine encodings + [U_inf, phi_wind, t] -> 67-D (Eq. 11)."""

    def __init__(self, d_s, hidden=512, d_enc=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_s, d_enc), nn.ReLU(), nn.Linear(d_enc, d_enc), nn.ReLU())
        self.norm = nn.LayerNorm(d_enc + 3)
        self.body, self.head = mlp(d_enc + 3, hidden, 0, 4), nn.Linear(hidden, 1)

    def forward(self, obs, gctx):
        z = torch.cat([self.enc(obs).mean(1), gctx], -1)
        return self.head(F.relu(self.body(self.norm(z)))).squeeze(-1)           # (B,)


class LocalCritic(nn.Module):
    """IPPO critic: value from the agent's own observation only -> (B, N)."""

    def __init__(self, d_s, hidden=512):
        super().__init__()
        self.body, self.head = mlp(d_s, hidden, 0, 4), nn.Linear(hidden, 1)

    def forward(self, obs, gctx=None):
        return self.head(F.relu(self.body(obs))).squeeze(-1)
