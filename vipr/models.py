from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

def recent_velocity(obs_rel: Tensor, obs_mask: Optional[Tensor] = None, n: int = 3) -> Tensor:
    rel = obs_rel[:, -n:, :]
    if obs_mask is None:
        return rel.mean(dim=1)
    started = torch.cummax(obs_mask, dim=1).values
    valid = torch.zeros_like(started)
    valid[:, 1:] = started[:, :-1]
    valid = valid[:, -n:].unsqueeze(-1)
    return (rel * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

def scene_padding(seq_start: Tensor, n_total: int) -> tuple[Tensor, Tensor]:
    counts = seq_start[1:] - seq_start[:-1]
    n_max = int(counts.max().item())
    offsets = torch.arange(n_max, device=seq_start.device)
    valid = offsets.unsqueeze(0) < counts.unsqueeze(1)
    idx = (seq_start[:-1].unsqueeze(1) + offsets.unsqueeze(0)).clamp(max=n_total - 1)
    return torch.where(valid, idx, torch.zeros_like(idx)), valid

def encoder_input(
    rel: Tensor,
    obs_mask: Optional[Tensor],
    obs_sigma: Optional[Tensor],
    use_mask: bool,
    use_sigma: bool,
) -> Tensor:
    parts = [rel]
    if use_mask:
        parts.append((obs_mask if obs_mask is not None else torch.ones_like(rel[..., 0])).unsqueeze(-1))
    if use_sigma:
        parts.append(obs_sigma if obs_sigma is not None else torch.zeros_like(rel))
    return torch.cat(parts, dim=-1)

class ConstantVelocityBaseline(nn.Module):

    def __init__(self, pred_len: int = 12) -> None:
        super().__init__()
        self.pred_len = pred_len

    def forward(
        self,
        obs_rel: Tensor,
        obs_abs: Tensor,
        seq_start: Optional[Tensor] = None,
        scale: Optional[Tensor] = None,
        obs_mask: Optional[Tensor] = None,
        obs_sigma: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        n_avg = min(3, obs_rel.size(1))
        velocity = recent_velocity(obs_rel, obs_mask, n_avg).unsqueeze(1)

        pred_rel = velocity.expand(-1, self.pred_len, -1)
        last_pos = obs_abs[:, -1:, :]
        steps = torch.arange(1, self.pred_len + 1, device=obs_abs.device, dtype=obs_abs.dtype)
        pred_abs = last_pos + velocity * steps.view(1, -1, 1)

        return pred_rel.clone(), pred_abs

class GraphAttentionLayer(nn.Module):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dropout: float = 0.1,
        alpha: float = 0.2,
    ) -> None:
        super().__init__()
        self.W = nn.Linear(in_features, out_features, bias=False)
        self.a_src = nn.Parameter(torch.empty(out_features))
        self.a_dst = nn.Parameter(torch.empty(out_features))
        self.leaky_relu = nn.LeakyReLU(alpha)
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.W.weight)
        nn.init.normal_(self.a_src, std=0.02)
        nn.init.normal_(self.a_dst, std=0.02)

    def forward(self, h: Tensor, adj: Tensor) -> Tensor:
        Wh = self.W(h)
        e_src = (Wh * self.a_src).sum(dim=-1, keepdim=True)
        e_dst = (Wh * self.a_dst).sum(dim=-1, keepdim=True)
        e = self.leaky_relu(e_src + e_dst.T)

        e = e.masked_fill(adj == 0, float("-inf"))
        attention = F.softmax(e, dim=-1)
        attention = attention.nan_to_num(0.0)
        attention = self.dropout(attention)

        h_prime = torch.matmul(attention, Wh)
        return F.elu(h_prime)

class MultiHeadGAT(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        n_heads: int = 2,
        dropout: float = 0.1,
        concat: bool = True,
    ) -> None:
        super().__init__()
        self.concat = concat
        head_dim = out_features // n_heads if concat else out_features
        self.heads = nn.ModuleList([
            GraphAttentionLayer(in_features, head_dim, dropout)
            for _ in range(n_heads)
        ])

    def forward(self, h: Tensor, adj: Tensor) -> Tensor:
        head_outputs = [head(h, adj) for head in self.heads]
        if self.concat:
            return torch.cat(head_outputs, dim=-1)
        else:
            return torch.stack(head_outputs).mean(dim=0)

class STGATLite(nn.Module):

    def __init__(
        self,
        obs_len: int = 8,
        pred_len: int = 12,
        emb_dim: int = 32,
        hidden_dim: int = 48,
        n_heads: int = 2,
        social_radius: float = 200.0,
        dropout: float = 0.1,
        use_mask: bool = False,
        use_sigma: bool = False,
    ) -> None:
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.social_radius = social_radius
        self.hidden_dim = hidden_dim
        self.use_mask = use_mask
        self.use_sigma = use_sigma

        self.input_emb = nn.Linear(2 + use_mask + 2 * use_sigma, emb_dim)
        self.encoder = nn.LSTM(emb_dim, hidden_dim, num_layers=1, batch_first=True)
        self.gat = MultiHeadGAT(
            hidden_dim, hidden_dim, n_heads=n_heads, dropout=dropout
        )
        self.decoder = nn.LSTM(emb_dim, hidden_dim, num_layers=1, batch_first=True)
        self.decoder_input_emb = nn.Linear(2, emb_dim)
        self.output_proj = nn.Linear(hidden_dim, 2)
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name and param.dim() == 1:
                nn.init.zeros_(param)

    def _build_adjacency(self, obs_abs: Tensor, seq_start: Tensor) -> Tensor:
        N = obs_abs.size(0)
        last_pos = obs_abs[:, -1, :]
        dist = torch.cdist(last_pos.unsqueeze(0), last_pos.unsqueeze(0)).squeeze(0)

        scene_mask = torch.zeros(N, N, device=obs_abs.device, dtype=torch.bool)
        for b in range(seq_start.size(0) - 1):
            s, e = seq_start[b].item(), seq_start[b + 1].item()
            scene_mask[s:e, s:e] = True

        adj = (dist < self.social_radius) & scene_mask
        return adj.float()

    def forward(
        self,
        obs_rel: Tensor,
        obs_abs: Tensor,
        seq_start: Optional[Tensor] = None,
        scale: Optional[Tensor] = None,
        obs_mask: Optional[Tensor] = None,
        obs_sigma: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        N = obs_rel.size(0)
        x = encoder_input(obs_rel, obs_mask, obs_sigma, self.use_mask, self.use_sigma)
        emb = self.dropout(F.relu(self.input_emb(x)))
        _, (h_enc, c_enc) = self.encoder(emb)

        if seq_start is not None and N > 1:
            adj = self._build_adjacency(obs_abs, seq_start)
            h_social = self.gat(h_enc.squeeze(0), adj)
            h_dec = (h_enc.squeeze(0) + h_social).unsqueeze(0)
        else:
            h_dec = h_enc

        c_dec = c_enc.clone()
        decoder_input = obs_rel[:, -1:, :]
        pred_displacements = []

        for _ in range(self.pred_len):
            dec_emb = self.dropout(F.relu(self.decoder_input_emb(decoder_input)))
            output, (h_dec, c_dec) = self.decoder(dec_emb, (h_dec, c_dec))
            displacement = self.output_proj(output.squeeze(1))
            pred_displacements.append(displacement)
            decoder_input = displacement.unsqueeze(1)

        pred_rel = torch.stack(pred_displacements, dim=1)
        last_pos = obs_abs[:, -1:, :]
        pred_abs = last_pos + torch.cumsum(pred_rel, dim=1)
        return pred_rel, pred_abs

class AnisotropicSocialGAT(nn.Module):

    def __init__(
        self,
        node_dim: int,
        out_dim: int,
        edge_feat_dim: int = 7,
        edge_emb_dim: int = 16,
        alpha: float = 0.2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.node_proj = nn.Linear(node_dim, out_dim, bias=False)
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_feat_dim, edge_emb_dim),
            nn.ReLU(),
            nn.Linear(edge_emb_dim, out_dim),
        )

        self.a_src = nn.Parameter(torch.empty(out_dim))
        self.a_dst = nn.Parameter(torch.empty(out_dim))
        self.a_edge = nn.Parameter(torch.empty(out_dim))
        self.leaky_relu = nn.LeakyReLU(alpha)
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.node_proj.weight)
        nn.init.normal_(self.a_src, std=0.02)
        nn.init.normal_(self.a_dst, std=0.02)
        nn.init.normal_(self.a_edge, std=0.02)

    def forward(
        self,
        h: Tensor,
        edge_feats: Tensor,
        adj_mask: Tensor,
    ) -> Tensor:
        Wh = self.node_proj(h)
        We = self.edge_proj(edge_feats)

        e_src = (Wh * self.a_src).sum(dim=-1, keepdim=True)
        e_dst = (Wh * self.a_dst).sum(dim=-1, keepdim=True)
        e_edge = (We * self.a_edge).sum(dim=-1)

        e = self.leaky_relu(e_src + e_dst.transpose(-1, -2) + e_edge)
        e = e.masked_fill(adj_mask == 0, float("-inf"))

        attention = F.softmax(e, dim=-1)
        attention = attention.nan_to_num(0.0)
        attention = self.dropout(attention)

        messages = Wh.unsqueeze(-3) + We
        h_out = (attention.unsqueeze(-1) * messages).sum(dim=-2)
        return F.elu(h_out)

class STGATPro(nn.Module):

    def __init__(
        self,
        obs_len: int = 8,
        pred_len: int = 12,
        k_modes: int = 3,
        emb_dim: int = 32,
        hidden_dim: int = 64,
        social_radius: float = 300.0,
        dropout: float = 0.1,
        vel_norm: float = 50.0,
        use_mask: bool = False,
        use_sigma: bool = False,
    ) -> None:
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.k_modes = k_modes
        self.hidden_dim = hidden_dim
        self.social_radius = social_radius
        self.vel_norm = vel_norm
        self.use_mask = use_mask
        self.use_sigma = use_sigma

        self.input_emb = nn.Linear(2 + use_mask + 2 * use_sigma, emb_dim)
        self.encoder = nn.LSTM(emb_dim, hidden_dim, num_layers=1, batch_first=True)

        self.social_gat = AnisotropicSocialGAT(
            node_dim=hidden_dim,
            out_dim=hidden_dim,
            edge_feat_dim=7,
            edge_emb_dim=16,
            dropout=dropout,
        )

        self.mode_embeddings = nn.Parameter(torch.randn(k_modes, 16))
        self.mode_adapt = nn.Linear(hidden_dim + 16, hidden_dim)

        self.decoder = nn.LSTM(emb_dim, hidden_dim, num_layers=1, batch_first=True)
        self.decoder_emb = nn.Linear(2, emb_dim)
        self.output_proj = nn.Linear(hidden_dim, 2)

        self.prob_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, k_modes),
        )

        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name and param.dim() == 1:
                nn.init.zeros_(param)
        nn.init.normal_(self.mode_embeddings, std=0.2)

    def _compute_edge_features(
        self,
        pos: Tensor,
        vel: Tensor,
        valid: Tensor,
    ) -> tuple[Tensor, Tensor]:
        speed = torch.norm(vel, p=2, dim=-1, keepdim=True) + 1e-6
        heading = vel / speed

        diff = pos.unsqueeze(-3) - pos.unsqueeze(-2)
        dist = torch.norm(diff, p=2, dim=-1, keepdim=True) + 1e-6
        dir_unit = diff / dist

        cos_bearing = (heading.unsqueeze(-2) * dir_unit).sum(dim=-1, keepdim=True)

        vel_diff = vel.unsqueeze(-3) - vel.unsqueeze(-2)

        closing_speed = -(dir_unit * vel_diff).sum(dim=-1, keepdim=True)

        edge_feats = torch.cat([
            diff / self.social_radius,
            dist / self.social_radius,
            cos_bearing,
            vel_diff / self.vel_norm,
            closing_speed / self.vel_norm,
        ], dim=-1)

        pair_valid = valid.unsqueeze(-1) & valid.unsqueeze(-2)
        adj_mask = ((dist.squeeze(-1) < self.social_radius) & pair_valid).float()
        return edge_feats, adj_mask

    def forward(
        self,
        obs_rel: Tensor,
        obs_abs: Tensor,
        seq_start: Optional[Tensor] = None,
        scale: Optional[Tensor] = None,
        obs_mask: Optional[Tensor] = None,
        obs_sigma: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        N = obs_rel.size(0)
        device = obs_rel.device

        if scale is not None:
            s_exp = scale.unsqueeze(1)
            norm_rel = obs_rel / s_exp
            norm_abs = obs_abs / s_exp
        else:
            norm_rel = obs_rel
            norm_abs = obs_abs

        norm_sigma = obs_sigma
        if obs_sigma is not None and scale is not None:
            norm_sigma = obs_sigma / scale.unsqueeze(1)
        x = encoder_input(norm_rel, obs_mask, norm_sigma, self.use_mask, self.use_sigma)
        emb = self.dropout(F.relu(self.input_emb(x)))
        _, (h_enc, c_enc) = self.encoder(emb)
        h_node = h_enc.squeeze(0)

        if seq_start is not None and N > 1:

            idx, valid = scene_padding(seq_start, N)
            vel = recent_velocity(norm_rel, obs_mask)
            edge_feats, adj_mask = self._compute_edge_features(
                norm_abs[:, -1, :][idx], vel[idx], valid,
            )
            h_social = self.social_gat(h_node[idx], edge_feats, adj_mask)[valid]
            h_fused = h_node + h_social
        else:
            h_fused = h_node

        prob_logits = self.prob_head(h_fused)

        K = self.k_modes
        mode_vec = self.mode_embeddings.unsqueeze(1).expand(K, N, -1)
        h_dec = F.relu(self.mode_adapt(torch.cat([h_fused.expand(K, N, -1), mode_vec], dim=-1)))
        h_dec = h_dec.reshape(1, K * N, -1)
        c_dec = c_enc.repeat(1, K, 1)
        dec_input = norm_rel[:, -1:, :].repeat(K, 1, 1)

        displacements = []
        for _ in range(self.pred_len):
            d_emb = self.dropout(F.relu(self.decoder_emb(dec_input)))
            out, (h_dec, c_dec) = self.decoder(d_emb, (h_dec, c_dec))
            disp = self.output_proj(out.squeeze(1))
            displacements.append(disp)
            dec_input = disp.unsqueeze(1)

        preds_rel = torch.stack(displacements, dim=1).reshape(K, N, self.pred_len, 2).transpose(0, 1)
        preds_abs = norm_abs[:, -1:, :].unsqueeze(1) + torch.cumsum(preds_rel, dim=2)

        if scale is not None:
            preds_rel = preds_rel * scale.view(N, 1, 1, 1)
            preds_abs = preds_abs * scale.view(N, 1, 1, 1)

        return preds_rel, preds_abs, prob_logits

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
