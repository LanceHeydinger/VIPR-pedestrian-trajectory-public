from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from vipr.data import (
    DATASET_UNITS, DEFAULT_TARGET_FPS, ETHUCY_SCENES, TRAIN_SEQS, UNIT_DEFAULTS, VAL_SEQS,
    NoiseModel, build_dataset, check_splits, collate_trajectories,
)
from vipr.metrics import MetricAccumulator, ade, fde
from vipr.models import STGATLite, ConstantVelocityBaseline, count_parameters
from vipr.utils import run_metadata

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train STGAT-lite on MOT17 or ETH/UCY.")
    p.add_argument("--dataset", choices=sorted(DATASET_UNITS), default="mot17")
    p.add_argument(
        "--data", type=Path, required=True,
        help="Dataset root (MOT17/MOT17 or data/ethucy).",
    )
    p.add_argument("--scene", choices=ETHUCY_SCENES, default=None,
                   help="ETH/UCY held-out scene (leave-one-out).")
    p.add_argument("--output", type=Path, default=Path("checkpoints"),
                   help="Directory for checkpoints and logs.")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--obs-len", type=int, default=8)
    p.add_argument("--pred-len", type=int, default=12)
    p.add_argument("--target-fps", type=float, default=DEFAULT_TARGET_FPS,
                   help="Effective frame rate; frame skip is derived per sequence.")
    p.add_argument("--emb-dim", type=int, default=32)
    p.add_argument("--hidden-dim", type=int, default=48)
    p.add_argument("--n-heads", type=int, default=2)
    p.add_argument("--social-radius", type=float, default=None,
                   help="Neighbour radius in data units (default depends on units).")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=15,
                   help="Early stopping patience (epochs without improvement).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True,
                   help="Rotation/flip/speed-jitter augmentation, as STGAT-Pro uses "
                        "(--no-augment reproduces runs before this option existed).")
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
    p.add_argument("--train-seqs", nargs="*", default=TRAIN_SEQS)
    p.add_argument("--val-seqs", nargs="*", default=VAL_SEQS,
                   help="Used for LR scheduling and checkpoint selection. "
                        "Must not include the held-out test sequences.")
    args = p.parse_args()

    args.units = DATASET_UNITS[args.dataset]
    if args.social_radius is None:
        args.social_radius = UNIT_DEFAULTS[args.units]["social_radius_lite"]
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
    total_ade = 0.0
    total_fde = 0.0
    n_batches = 0

    for batch in loader:
        obs_rel = batch["obs_rel"].to(device)
        obs_abs = batch["obs"].to(device)
        pred_gt = batch["pred"].to(device)
        pred_rel_gt = batch["pred_rel"].to(device)
        seq_start = batch["seq_start"].to(device)
        obs_mask = batch["obs_mask"].to(device)

        optimizer.zero_grad()
        pred_rel, pred_abs = model(obs_rel, obs_abs, seq_start, obs_mask=obs_mask,
                                 obs_sigma=batch["obs_sigma"].to(device))

        loss = nn.functional.mse_loss(pred_rel, pred_rel_gt)
        loss.backward()

        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()
        total_ade += ade(pred_abs, pred_gt).item()
        total_fde += fde(pred_abs, pred_gt).item()
        n_batches += 1

    return {
        "loss": total_loss / max(n_batches, 1),
        "ade": total_ade / max(n_batches, 1),
        "fde": total_fde / max(n_batches, 1),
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
        _, pred_abs = model(batch["obs_rel"], batch["obs"], batch["seq_start"],
                            obs_mask=batch["obs_mask"], obs_sigma=batch["obs_sigma"])
        acc.update(pred_abs, batch["pred"])

    m = acc.result()
    return {"ade": m["ade"], "fde": m["fde"]}

def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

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
        args.dataset, args.data, "train", augment=args.augment,
        history_dropout=args.history_dropout, gap_prob=args.gap_prob,
        sequences=args.train_seqs if args.dataset == "mot17" else None, **common,
    )
    val_ds = build_dataset(
        args.dataset, args.data, "val",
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

    cv_baseline = ConstantVelocityBaseline(pred_len=args.pred_len)
    cv_metrics = evaluate(cv_baseline, val_loader, device)
    print(f"\n=== Constant-velocity baseline ===")
    print(f"  Val ADE: {cv_metrics['ade']:.3f}   Val FDE: {cv_metrics['fde']:.3f} ({args.units})")

    model = STGATLite(
        obs_len=args.obs_len,
        pred_len=args.pred_len,
        emb_dim=args.emb_dim,
        hidden_dim=args.hidden_dim,
        n_heads=args.n_heads,
        social_radius=args.social_radius,
        dropout=args.dropout,
        use_mask=args.use_mask,
        use_sigma=args.use_sigma,
    ).to(device)

    n_params = count_parameters(model)
    print(f"\n=== STGAT-lite ===")
    print(f"  Parameters: {n_params:,} ({n_params * 4 / 1024:.1f} KB as float32)")

    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    args.output.mkdir(parents=True, exist_ok=True)
    best_ade = float("inf")
    patience_counter = 0
    log: list[dict] = []

    print(f"\nTraining for up to {args.epochs} epochs (patience={args.patience})...\n")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(model, train_loader, optimizer, device)
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step(val_metrics["ade"])

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        entry = {
            "epoch": epoch,
            "train_loss": round(train_metrics["loss"], 6),
            "train_ade": round(train_metrics["ade"], 4),
            "train_fde": round(train_metrics["fde"], 4),
            "val_ade": round(val_metrics["ade"], 4),
            "val_fde": round(val_metrics["fde"], 4),
            "lr": lr,
            "time_s": round(elapsed, 2),
        }
        log.append(entry)

        improved = ""
        if val_metrics["ade"] < best_ade:
            best_ade = val_metrics["ade"]
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_ade": best_ade,
                "val_fde": val_metrics["fde"],
                "cv_ade": cv_metrics["ade"],
                "cv_fde": cv_metrics["fde"],
                "args": vars(args),
                "meta": meta,
            }, args.output / "best_stgat_lite.pt")
            improved = " * saved"
        else:
            patience_counter += 1

        print(
            f"Epoch {epoch:3d}/{args.epochs}  "
            f"loss={train_metrics['loss']:.5f}  "
            f"train ADE={train_metrics['ade']:.1f}  "
            f"val ADE={val_metrics['ade']:.1f}  val FDE={val_metrics['fde']:.1f}  "
            f"lr={lr:.1e}  ({elapsed:.1f}s){improved}"
        )

        if patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch} (no improvement for {args.patience} epochs).")
            break

    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time:.0f}s.")
    print(f"Best validation ADE: {best_ade:.3f} {args.units}")
    print(f"Constant-velocity baseline ADE: {cv_metrics['ade']:.3f} {args.units}")
    improvement = (1 - best_ade / cv_metrics["ade"]) * 100 if cv_metrics["ade"] > 0 else 0
    print(f"Improvement over baseline: {improvement:+.1f}%")

    log_path = args.output / "training_log.json"
    with log_path.open("w", encoding="utf-8") as f:
        json.dump({
            "meta": meta,
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "params": n_params,
            "best_val_ade": best_ade,
            "val_cv_ade": cv_metrics["ade"],
            "val_cv_fde": cv_metrics["fde"],
            "train_time_s": round(total_time, 1),
            "epochs": log,
        }, f, indent=2)
    print(f"\nTraining log: {log_path}")
    print(f"Best checkpoint: {args.output / 'best_stgat_lite.pt'}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
