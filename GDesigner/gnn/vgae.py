import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

def normalize_adj_dense(adj: torch.Tensor) -> torch.Tensor:
    n = adj.size(0)
    adj_sym = torch.maximum(adj, adj.t())
    adj_hat = adj_sym + torch.eye(n, device=adj.device, dtype=adj.dtype)
    deg = adj_hat.sum(dim=1).clamp(min=1e-6)
    deg_inv_sqrt = deg.pow(-0.5)
    return deg_inv_sqrt.unsqueeze(1) * adj_hat * deg_inv_sqrt.unsqueeze(0)

class DenseGCNLayer(nn.Module):

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def reset_parameters(self) -> None:
        self.linear.reset_parameters()

    def forward(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        return norm_adj @ self.linear(x)

class VGAEEncoder(nn.Module):

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        latent_dim: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.conv1 = DenseGCNLayer(in_dim, hidden_dim)
        self.conv_mu = DenseGCNLayer(hidden_dim, latent_dim)
        self.conv_logvar = DenseGCNLayer(hidden_dim, latent_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj: torch.Tensor):
        norm_adj = normalize_adj_dense(adj)
        h = F.relu(self.conv1(x, norm_adj))
        h = F.dropout(h, p=self.dropout, training=self.training)
        mu = self.conv_mu(h, norm_adj)
        logvar = self.conv_logvar(h, norm_adj).clamp(min=-10.0, max=4.0)
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu
        kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
        return z, mu, logvar, kl_loss

class AsymmetricEdgeDecoder(nn.Module):

    def __init__(self, latent_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.ln_agent = nn.LayerNorm(latent_dim)
        self.ln_task = nn.LayerNorm(latent_dim)
        self.fc1 = nn.Linear(latent_dim * 5, hidden_dim)
        self.ln_h = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        h_agents: torch.Tensor,
        h_task: torch.Tensor,
        a_anchor: Optional[torch.Tensor] = None,
        use_anchor: bool = True,
        tau: float = 0.5,
    ):
        n, d = h_agents.shape
        device = h_agents.device
        dtype = h_agents.dtype

        ha = self.ln_agent(h_agents)
        if torch.any(h_task != 0):
            ht_vec = self.ln_task(h_task)
        else:
            ht_vec = h_task

        hi = ha.unsqueeze(1).expand(n, n, d)
        hj = ha.unsqueeze(0).expand(n, n, d)
        ht = ht_vec.view(1, 1, d).expand(n, n, d)
        pair_feat = torch.cat([hi, hj, hi * ht, hj * ht, ht], dim=-1)
        raw_varpi = self.fc2(F.gelu(self.ln_h(self.fc1(pair_feat)))).squeeze(-1)

        off_diag = 1.0 - torch.eye(n, device=device, dtype=dtype)
        off_bool = off_diag.bool()
        if n > 1:
            v_off = raw_varpi[off_bool]
            varpi = (raw_varpi - v_off.mean()) / (v_off.std(unbiased=False) + 1e-5) * 0.85
        else:
            varpi = raw_varpi

        if use_anchor and a_anchor is not None and n > 1:
            non_anc_bias = -1.05 - 0.35 * math.log2(max(1.0, n / 5.0))
            varpi = varpi + 0.95 * a_anchor + non_anc_bias * (1.0 - a_anchor)
        elif n > 1:
            varpi = varpi - 0.10 - 0.25 * math.log2(max(1.0, n / 5.0))

        if self.training:
            eps = torch.empty_like(varpi).uniform_(1e-6, 1.0 - 1e-6)
            gumbel_noise = torch.log(eps) - torch.log(1.0 - eps)
            eff_tau = max(tau, 0.25)
            s_full = torch.sigmoid((gumbel_noise + varpi) / eff_tau)
        else:
            s_full = torch.sigmoid(varpi)

        return s_full, varpi

class RefinementDecoder(nn.Module):

    def __init__(self, num_nodes: int, rank: Optional[int] = None):
        super().__init__()
        self.num_nodes = num_nodes
        if num_nodes <= 1:
            self.rank = 1
        elif rank is None:
            self.rank = min(num_nodes, max(2, math.ceil(0.6 * num_nodes)))
        else:
            self.rank = min(max(1, rank), num_nodes)

        diag_vals = torch.linspace(0.95, 1.05, self.rank)
        self.W = nn.Parameter(torch.diag(diag_vals))

    def forward(
        self,
        s_mat: torch.Tensor,
        a_anchor: torch.Tensor,
        zeta: float = 0.1,
        use_anchor: bool = True,
        use_sr: bool = True,
        normalize_frobenius: bool = True,
    ):
        n = s_mat.size(0)
        device = s_mat.device
        dtype = s_mat.dtype

        if n <= 1:
            zero = torch.tensor(0.0, device=device, dtype=dtype)
            tilde_s = torch.zeros((n, n), device=device, dtype=dtype)
            probs = torch.zeros((n, n), device=device, dtype=dtype)
            return tilde_s, probs, zero, zero

        off_diag = 1.0 - torch.eye(n, device=device, dtype=dtype)
        off_bool = off_diag.bool()

        idx = torch.arange(n * n, device=device, dtype=dtype).view(n, n)
        jitter = 1e-5 * ((idx + 1.0) / (n * n))
        s_det = s_mat.detach()
        u_mat, s_vals, vh_mat = torch.linalg.svd(s_det + jitter, full_matrices=False)
        r = min(self.rank, u_mat.size(1))
        u_r = u_mat[:, :r]
        sigma_r = s_vals[:r]
        vh_r = vh_mat[:r, :]
        w_mat = self.W[:r, :r]

        low_rank = (u_r * sigma_r.unsqueeze(0)) @ w_mat @ vh_r
        tilde_s = (0.35 * s_mat + 0.65 * low_rank) * off_diag

        low_rank_off = low_rank * off_diag
        s_off_det = s_det * off_diag
        a_anchor_off = a_anchor * off_diag
        frob_s = 0.5 * torch.linalg.norm(low_rank_off - s_off_det, ord="fro").pow(2)
        if use_anchor:
            if normalize_frobenius:
                pos_mask = (a_anchor > 0.5) & off_bool
                neg_mask = (a_anchor <= 0.5) & off_bool
                frob_pos = (
                    0.5 * torch.linalg.norm((low_rank_off - a_anchor_off) * pos_mask, ord="fro").pow(2) / pos_mask.sum()
                    if pos_mask.any()
                    else torch.tensor(0.0, device=device, dtype=dtype)
                )
                frob_neg = (
                    0.5 * torch.linalg.norm((low_rank_off - a_anchor_off) * neg_mask, ord="fro").pow(2) / neg_mask.sum()
                    if neg_mask.any()
                    else torch.tensor(0.0, device=device, dtype=dtype)
                )
                frob_a = 0.5 * (frob_pos + frob_neg)
            else:
                frob_a = 0.5 * torch.linalg.norm(low_rank_off - a_anchor_off, ord="fro").pow(2)
        else:
            frob_a = torch.tensor(0.0, device=device, dtype=dtype)

        if normalize_frobenius:
            loss_anchor = 0.5 * (frob_s / off_bool.sum().clamp(min=1)) + (0.5 * frob_a if use_anchor else 0.0)
        else:
            loss_anchor = frob_s + frob_a

        if use_sr and zeta > 0.0:
            w_jitter = 1e-6 * torch.diag(torch.linspace(1.0, 2.0, r, device=device, dtype=dtype))
            loss_sparse = (zeta * 3.0 / max(1, r)) * torch.linalg.matrix_norm(w_mat + w_jitter, ord="nuc")
        else:
            loss_sparse = torch.tensor(0.0, device=device, dtype=dtype)

        probs = torch.clamp(tilde_s, 1e-4, 1.0 - 1e-4) * off_diag
        return tilde_s, probs, loss_anchor, loss_sparse

@dataclass
class GDesignerForwardOutput:
    probs: torch.Tensor
    tilde_s: torch.Tensor
    s_sketch: torch.Tensor
    varpi: torch.Tensor
    kl_loss: torch.Tensor
    anchor_loss: torch.Tensor
    sparse_loss: torch.Tensor

class GDesignerModel(nn.Module):

    def __init__(
        self,
        num_nodes: int,
        in_dim: int = 384,
        hidden_dim: int = 64,
        latent_dim: int = 32,
        svd_rank: Optional[int] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.vgae = VGAEEncoder(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            dropout=dropout,
        )
        self.edge_decoder = AsymmetricEdgeDecoder(latent_dim=latent_dim, hidden_dim=hidden_dim)
        self.refinement = RefinementDecoder(num_nodes=num_nodes, rank=svd_rank)
        self.task_skip_proj = nn.Linear(in_dim, latent_dim)

    def build_augmented_graph(
        self,
        agent_features: torch.Tensor,
        task_feature: torch.Tensor,
        anchor_adj: torch.Tensor,
    ):
        n = self.num_nodes
        device = agent_features.device
        dtype = agent_features.dtype

        x_agents = agent_features
        x_task = task_feature.view(1, -1)
        base_adj = anchor_adj.to(device=device, dtype=dtype)

        x_aug = torch.cat([x_agents, x_task], dim=0)
        adj_aug = torch.zeros((n + 1, n + 1), device=device, dtype=dtype)
        adj_aug[:n, :n] = base_adj
        adj_aug[:n, n] = 1.0
        adj_aug[n, :n] = 1.0
        return x_aug, adj_aug

    def forward(
        self,
        agent_features: torch.Tensor,
        task_feature: torch.Tensor,
        anchor_adj: torch.Tensor,
        tau: float = 0.5,
        beta_kl: float = 0.01,
        zeta: float = 0.1,
        normalize_frobenius: bool = True,
    ) -> GDesignerForwardOutput:
        x_in, adj_in = self.build_augmented_graph(agent_features, task_feature, anchor_adj)
        z, _, _, raw_kl = self.vgae(x_in, adj_in)

        h_agents = z[: self.num_nodes]
        raw_task_feat = x_in[self.num_nodes]
        h_task = z[self.num_nodes] + self.task_skip_proj(raw_task_feat)

        a_anc_dev = anchor_adj.to(device=h_agents.device, dtype=h_agents.dtype)
        s_sketch, varpi = self.edge_decoder(
            h_agents,
            h_task,
            a_anchor=a_anc_dev,
            use_anchor=True,
            tau=tau,
        )

        tilde_s, probs, anchor_loss, sparse_loss = self.refinement(
            s_mat=s_sketch,
            a_anchor=a_anc_dev,
            zeta=zeta,
            use_anchor=True,
            use_sr=True,
            normalize_frobenius=normalize_frobenius,
        )
        kl_loss = beta_kl * raw_kl

        return GDesignerForwardOutput(
            probs=probs,
            tilde_s=tilde_s,
            s_sketch=s_sketch,
            varpi=varpi,
            kl_loss=kl_loss,
            anchor_loss=anchor_loss,
            sparse_loss=sparse_loss,
        )
