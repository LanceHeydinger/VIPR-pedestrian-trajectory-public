from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from vipr.data import (
    DATASET_UNITS, DEFAULT_TARGET_FPS, ETHUCY_SCENES, TRAIN_SEQS, UNIT_DEFAULTS, VAL_SEQS,
    NoiseModel, build_dataset, check_splits, collate_trajectories,
)
from vipr.metrics import MetricAccumulator, min_ade, min_fde, variety_loss
from vipr.models import STGATPro, count_parameters
from vipr.utils import run_metadata

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train STGAT-Pro multimodal trajectory predictor.")
    p.add_argument("--dataset", choices=sorted(DATASET_UNITS), default="mot17")
    p.add_argument("--data", type=Path, required=True,
                   help="Dataset root (MOT17/MOT17 or data/ethucy).")
    p.add_argument("--scene", choices=ETHUCY_SCENES, default=None,
                   help="ETH/UCY held-out scene (leave-one-out).")
    p.add_argument("--output", type=Path, default=Path("checkpoints_pro"),
                   help="Directory for checkpoints and training logs.")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--obs-len", type=int, default=8)
    p.add_argument("--pred-len", type=int, default=12)
    p.add_argument("--k-modes", type=int, default=3,
                   help="Number of diverse future modes to predict per pedestrian.")
    p.add_argument("--target-fps", type=float, default=DEFAULT_TARGET_FPS,
                   help="Effective frame rate; frame skip is derived per sequence.")
    p.add_argument("--emb-dim", type=int, default=32)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--social-radius", type=float, default=None,
                   help="Neighbour radius in data units (default depends on units).")
    p.add_argument("--vel-norm", type=float, default=None,
                   help="Velocity scale for edge features, data units per step (default depends on units).")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=18)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--history-dropout", type=float, default=0.0,
                   help="Per-pedestrian probability of training on a shortened history.")
    p.add_argument("--gap-prob", type=float, default=0.0,
                   help="Per-pedestrian probability of an interpolated 1-2 step gap.")
    p.add_argument("--use-mask", action="store_true",
                   help="Feed the observation mask to the model as an extra input channel.")
    p.add_argument("--obs-noise", default="",
                   help="Localization noise on observed positions (train and val), e.g. "
                        "\"sigma0=0.1,k_range=0.05,across_ratio=0.3,rho=0.8\" (see vipr.data.NoiseModel).")
    p.add_argument("--use-sigma", action="store_true",
                   help="Feed the noise standard deviations to the model as extra input channels.")
    p.add_argument("--select-on", choices=["min_ade", "top1_ade"], default="min_ade",
                   help="Validation metric for LR scheduling and checkpoint selection: "
                        "best-of-K (min_ade) or the confidence head's pick (top1_ade).")
    p.add_argument("--train-seqs", nargs="*", default=TRAIN_SEQS)
    p.add_argument("--val-seqs", nargs="*", default=VAL_SEQS,
                   help="Used for LR scheduling and checkpoint selection. "
                        "Must not include the held-out test sequences.")
    args = p.parse_args()

    args.units = DATASET_UNITS[args.dataset]
    defaults = UNIT_DEFAULTS[args.units]
    if args.social_radius is None:
        args.social_radius = defaults["social_radius_pro"]
    if args.vel_norm is None:
        args.vel_norm = defaults["vel_norm"]
    if args.dataset == "ethucy" and args.scene is None:
        p.error("--dataset ethucy needs --scene")
    return args

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_min_ade = 0.0
    total_min_fde = 0.0
    n_batches = 0

    for batch in loader:
        obs_rel = batch["obs_rel"].to(device)
        obs_abs = batch["obs"].to(device)
        pred_gt = batch["pred"].to(device)
        pred_rel_gt = batch["pred_rel"].to(device)
        scale = batch["scale"].to(device)
        seq_start = batch["seq_start"].to(device)
        obs_mask = batch["obs_mask"].to(device)

        optimizer.zero_grad()
        preds_rel, preds_abs, prob_logits = model(
            obs_rel=obs_rel,
            obs_abs=obs_abs,
            seq_start=seq_start,
            scale=scale,
            obs_mask=obs_mask,
            obs_sigma=batch["obs_sigma"].to(device),
        )

        loss, m = variety_loss(
            preds_rel=preds_rel,
            preds_abs=preds_abs,
            target_rel=pred_rel_gt,
            target_abs=pred_gt,
            prob_logits=prob_logits,
        )

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=4.0)
        optimizer.step()

        b_min_ade, _ = min_ade(preds_abs, pred_gt)
        b_min_fde, _ = min_fde(preds_abs, pred_gt)

        total_loss += loss.item()
        total_min_ade += b_min_ade.item()
        total_min_fde += b_min_fde.item()
        n_batches += 1

    return {
        "loss": total_loss / max(n_batches, 1),
        "min_ade": total_min_ade / max(n_batches, 1),
        "min_fde": total_min_fde / max(n_batches, 1),
    }

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    acc = MetricAccumulator()

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        _, preds_abs, prob_logits = model(
            obs_rel=batch["obs_rel"],
            obs_abs=batch["obs"],
            seq_start=batch["seq_start"],
            scale=batch["scale"],
            obs_mask=batch["obs_mask"],
            obs_sigma=batch["obs_sigma"],
        )
        acc.update(preds_abs, batch["pred"], prob_logits)

    m = acc.result()
    return {
        "min_ade": m["min_ade"],
        "min_fde": m["min_fde"],

        "top1_ade": m["ade"],
        "top1_fde": m["fde"],
        "mode_acc": m["mode_acc"],
    }

def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    meta = run_metadata()
    if meta["git_dirty"]:
        print("WARNING: uncommitted code changes; commit before runs that go in the paper.")
    print(f"Dataset: {args.dataset} ({args.units})")
    if args.dataset == "mot17":
        check_splits(args.train_seqs, args.val_seqs)
        print(f"Train sequences: {args.train_seqs}")
        print(f"Val sequences:   {args.val_seqs}")
    else:
        print(f"Held-out scene: {args.scene}")

    common = dict(
        obs_len=args.obs_len, pred_len=args.pred_len, target_fps=args.target_fps, scene=args.scene,
        noise=NoiseModel.parse(args.obs_noise) if args.obs_noise else None,
    )

    train_ds = build_dataset(
        args.dataset, args.data, "train", augment=True,
        history_dropout=args.history_dropout, gap_prob=args.gap_prob,
        sequences=args.train_seqs if args.dataset == "mot17" else None, **common,
    )

    val_ds = build_dataset(
        args.dataset, args.data, "val", augment=False,
        sequences=args.val_seqs if args.dataset == "mot17" else None, **common,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_trajectories, num_workers=0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_trajectories, num_workers=0,
    )

    model = STGATPro(
        obs_len=args.obs_len,
        pred_len=args.pred_len,
        k_modes=args.k_modes,
        emb_dim=args.emb_dim,
        hidden_dim=args.hidden_dim,
        social_radius=args.social_radius,
        dropout=args.dropout,
        vel_norm=args.vel_norm,
        use_mask=args.use_mask,
        use_sigma=args.use_sigma,
    ).to(device)

    n_params = count_parameters(model)
    print(f"\n=== STGAT-Pro ===")
    print(f"  Modes (K):     {args.k_modes}")
    print(f"  Parameters:    {n_params:,} ({n_params * 4 / 1024:.1f} KB as float32)")

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    args.output.mkdir(parents=True, exist_ok=True)
    best_score = float("inf")
    patience_counter = 0
    log: list[dict] = []

    print(f"\nTraining STGAT-Pro for up to {args.epochs} epochs "
          f"(patience={args.patience}, selecting on val {args.select_on})...\n")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_m = train_one_epoch(model, train_loader, optimizer, device)
        val_m = evaluate(model, val_loader, device)
        scheduler.step(val_m[args.select_on])

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        entry = {
            "epoch": epoch,
            "train_loss": round(train_m["loss"], 5),
            "train_min_ade": round(train_m["min_ade"], 4),
            "val_min_ade": round(val_m["min_ade"], 4),
            "val_min_fde": round(val_m["min_fde"], 4),
            "val_top1_ade": round(val_m["top1_ade"], 4),
            "val_top1_fde": round(val_m["top1_fde"], 4),
            "val_mode_acc": round(val_m["mode_acc"], 4),
            "lr": lr,
            "time_s": round(elapsed, 2),
        }
        log.append(entry)

        improved = ""
        if val_m[args.select_on] < best_score:
            best_score = val_m[args.select_on]
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_min_ade": val_m["min_ade"],
                "val_min_fde": val_m["min_fde"],
                "val_top1_ade": val_m["top1_ade"],
                "val_top1_fde": val_m["top1_fde"],
                "args": vars(args),
                "meta": meta,
            }, args.output / "best_stgat_pro.pt")
            improved = " * saved"
        else:
            patience_counter += 1

        print(
            f"Epoch {epoch:3d}/{args.epochs}  "
            f"loss={train_m['loss']:.4f}  "
            f"val minADE={val_m['min_ade']:.3f}  "
            f"val minFDE={val_m['min_fde']:.3f}  "
            f"top1 ADE={val_m['top1_ade']:.3f}  "
            f"mode acc={val_m['mode_acc']:.2f}  "
            f"lr={lr:.1e}  ({elapsed:.1f}s){improved}"
        )

        if patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch} (no improvement for {args.patience} epochs).")
            break

    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time:.0f}s.")
    print(f"Best validation {args.select_on}: {best_score:.3f} {args.units}")

    log_path = args.output / "training_log_pro.json"
    with log_path.open("w", encoding="utf-8") as f:
        json.dump({
            "meta": meta,
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "params": n_params,
            "best_val_score": best_score,
            "train_time_s": round(total_time, 1),
            "epochs": log,
        }, f, indent=2)
    print(f"Log saved: {log_path}")
    print(f"Best checkpoint: {args.output / 'best_stgat_pro.pt'}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
