from __future__ import annotations

import torch
from torch import Tensor

def ade(pred: Tensor, target: Tensor) -> Tensor:
    displacement = torch.norm(pred - target, p=2, dim=-1)
    return displacement.mean()

def fde(pred: Tensor, target: Tensor) -> Tensor:
    final_displacement = torch.norm(pred[:, -1] - target[:, -1], p=2, dim=-1)
    return final_displacement.mean()

def min_ade(preds: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:

    tgt = target.unsqueeze(1)

    disp = torch.norm(preds - tgt, p=2, dim=-1)

    ade_per_mode = disp.mean(dim=-1)
    best_ade, best_idx = ade_per_mode.min(dim=-1)
    return best_ade.mean(), best_idx

def min_fde(preds: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    tgt_final = target[:, -1:, :]
    preds_final = preds[:, :, -1, :]
    fde_per_mode = torch.norm(preds_final - tgt_final, p=2, dim=-1)
    best_fde, best_idx = fde_per_mode.min(dim=-1)
    return best_fde.mean(), best_idx

def variety_loss(
    preds_rel: Tensor,
    preds_abs: Tensor,
    target_rel: Tensor,
    target_abs: Tensor,
    prob_logits: Tensor | None = None,
    fde_weight: float = 0.5,
    prob_weight: float = 0.2,
) -> tuple[Tensor, dict[str, float]]:
    B, K, T, _ = preds_rel.shape
    tgt_abs_exp = target_abs.unsqueeze(1)

    with torch.no_grad():
        disp_abs = torch.norm(preds_abs - tgt_abs_exp, p=2, dim=-1)
        ade_per_mode = disp_abs.mean(dim=-1)
        best_mode_idx = ade_per_mode.argmin(dim=-1)

    batch_idx = torch.arange(B, device=preds_rel.device)
    best_pred_rel = preds_rel[batch_idx, best_mode_idx]
    best_pred_abs = preds_abs[batch_idx, best_mode_idx]

    rel_loss = torch.nn.functional.mse_loss(best_pred_rel, target_rel)

    fde_loss = torch.norm(best_pred_abs[:, -1] - target_abs[:, -1], p=2, dim=-1).mean()

    best_ade = torch.norm(best_pred_abs - target_abs, p=2, dim=-1).mean()

    total_loss = rel_loss + fde_weight * fde_loss

    cls_loss_val = 0.0
    if prob_logits is not None:
        cls_loss = torch.nn.functional.cross_entropy(prob_logits, best_mode_idx)
        total_loss = total_loss + prob_weight * cls_loss
        cls_loss_val = cls_loss.item()

    metrics = {
        "loss": total_loss.item(),
        "best_ade": best_ade.item(),
        "best_fde": fde_loss.item(),
        "cls_loss": cls_loss_val,
    }
    return total_loss, metrics

class MetricAccumulator:

    def __init__(self, horizons: tuple[int, ...] = (3, 6, 9, 12),
                 collision_threshold: float | None = None) -> None:
        self.horizons = horizons
        self.collision_threshold = collision_threshold
        self._sums: dict[str, float] = {}
        self.n_peds = 0

    def _add(self, key: str, values: Tensor) -> None:
        self._sums[key] = self._sums.get(key, 0.0) + values.sum().item()

    @torch.no_grad()
    def update(
        self,
        preds: Tensor,
        target: Tensor,
        prob_logits: Tensor | None = None,
        seq_start: Tensor | None = None,
    ) -> None:
        if preds.dim() == 3:
            preds = preds.unsqueeze(1)
        N, K, T, _ = preds.shape
        disp = torch.norm(preds - target.unsqueeze(1), p=2, dim=-1)
        ade_k = disp.mean(dim=-1)
        fde_k = disp[:, :, -1]

        top1 = prob_logits.argmax(dim=-1) if prob_logits is not None else torch.zeros(
            N, dtype=torch.long, device=preds.device)
        idx = torch.arange(N, device=preds.device)
        top1_disp = disp[idx, top1]

        self._add("ade", ade_k[idx, top1])
        self._add("fde", fde_k[idx, top1])
        self._add("min_ade", ade_k.min(dim=-1).values)
        self._add("min_fde", fde_k.min(dim=-1).values)
        self._add("mode_acc", (top1 == ade_k.argmin(dim=-1)).float())
        for h in self.horizons:
            if h <= T:
                self._add(f"ade_at_{h}", top1_disp[:, :h].mean(dim=-1))
                self._add(f"fde_at_{h}", top1_disp[:, h - 1])

        if self.collision_threshold is not None and seq_start is not None:
            top1_paths = preds[idx, top1]
            self._add("collision_rate", self._colliding(top1_paths, seq_start))
            self._add("gt_collision_rate", self._colliding(target, seq_start))

        self.n_peds += N

    def _colliding(self, paths: Tensor, seq_start: Tensor) -> Tensor:
        out = torch.zeros(paths.size(0), device=paths.device)
        for b in range(seq_start.size(0) - 1):
            s, e = seq_start[b].item(), seq_start[b + 1].item()
            if e - s < 2:
                continue
            p = paths[s:e].transpose(0, 1)
            d = torch.cdist(p, p)
            d = d + torch.eye(e - s, device=paths.device) * 1e9
            out[s:e] = (d.min(dim=-1).values < self.collision_threshold).any(dim=0).float()
        return out

    def result(self) -> dict[str, float]:
        out = {k: v / max(self.n_peds, 1) for k, v in self._sums.items()}
        out["n_peds"] = self.n_peds
        return out

def collision_rate(
    pred: Tensor,
    all_preds: list[Tensor],
    threshold: float = 10.0,
) -> float:
    if len(all_preds) <= 1:
        return 0.0
    collisions = 0
    total = 0
    for other in all_preds:
        if other is pred:
            continue
        dist = torch.norm(pred - other, p=2, dim=-1)
        collisions += (dist < threshold).sum().item()
        total += dist.numel()
    return collisions / max(total, 1)
