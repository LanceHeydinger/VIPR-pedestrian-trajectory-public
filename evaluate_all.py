from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from vipr.data import (
    DATASET_UNITS, DEFAULT_TARGET_FPS, ETHUCY_SCENES, TEST_SEQS, UNIT_DEFAULTS,
    NoiseModel, build_dataset, collate_trajectories, test_seqs_seen_by,
)
from vipr.metrics import MetricAccumulator
from vipr.models import STGATLite, STGATPro, ConstantVelocityBaseline, count_parameters
from vipr.utils import run_metadata

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate and compare trajectory models.")
    p.add_argument("--dataset", choices=sorted(DATASET_UNITS), default="mot17")
    p.add_argument("--data", type=Path, required=True,
                   help="Dataset root (MOT17/MOT17 or data/ethucy).")
    p.add_argument("--scene", choices=ETHUCY_SCENES, default=None,
                   help="ETH/UCY held-out scene to evaluate on.")
    p.add_argument("--ckpt-lite", type=Path, default=Path("checkpoints/best_stgat_lite.pt"))
    p.add_argument("--ckpt-pro", type=Path, default=Path("checkpoints_pro/best_stgat_pro.pt"))
    p.add_argument("--sequences", nargs="*", default=TEST_SEQS,
                   help="MOT17 sequences to evaluate on (default: held-out test set).")
    p.add_argument("--target-fps", type=float, default=DEFAULT_TARGET_FPS)
    p.add_argument("--output", type=Path, default=Path("benchmark_results.json"))
    p.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available).")
    p.add_argument("--obs-keep", type=int, default=None,
                   help="Evaluate with only the last N observed steps (short-history robustness).")
    p.add_argument("--eval-noise", default="",
                   help="Localization noise on observed test positions (see vipr.data.NoiseModel).")
    p.add_argument("--noise-scale", type=float, default=1.0,
                   help="Multiply every --eval-noise standard deviation (for degradation curves).")
    args = p.parse_args()
    if args.dataset == "ethucy" and args.scene is None:
        p.error("--dataset ethucy needs --scene")
    return args

def load_checkpoint(ckpt_path: Path, eval_args: argparse.Namespace, device: torch.device) -> dict | None:
    if not ckpt_path.is_file():
        return None
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt.get("args", {})
    trained_on = args.get("dataset", "mot17")
    if DATASET_UNITS[trained_on] != DATASET_UNITS[eval_args.dataset]:
        raise SystemExit(
            f"{ckpt_path} was trained on {trained_on} ({DATASET_UNITS[trained_on]}); "
            f"cannot evaluate on {eval_args.dataset} ({DATASET_UNITS[eval_args.dataset]})."
        )
    if eval_args.dataset == "ethucy" and args.get("scene") != eval_args.scene:
        raise SystemExit(
            f"{ckpt_path} held out scene {args.get('scene')!r}, not {eval_args.scene!r}; "
            "its training data includes the scene you are testing on."
        )
    return ckpt

@torch.no_grad()
def score(predict, loader: DataLoader, device: torch.device, units: str) -> dict:
    acc = MetricAccumulator(collision_threshold=UNIT_DEFAULTS[units]["collision_threshold"])
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        preds_abs, prob_logits = predict(batch)
        acc.update(preds_abs, batch["pred"], prob_logits, batch["seq_start"])
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in acc.result().items()}

def evaluate_baseline(loader: DataLoader, device: torch.device, units: str, pred_len: int = 12) -> dict:
    model = ConstantVelocityBaseline(pred_len=pred_len).to(device).eval()
    metrics = score(
        lambda b: (model(b["obs_rel"], b["obs"], obs_mask=b["obs_mask"])[1], None), loader, device, units,
    )
    return {"model": "Constant Velocity", "params": 0, **metrics}

def evaluate_lite(ckpt: dict | None, loader: DataLoader, device: torch.device, units: str) -> dict | None:
    if ckpt is None:
        return None
    args = ckpt.get("args", {})

    model = STGATLite(
        obs_len=args.get("obs_len", 8),
        pred_len=args.get("pred_len", 12),
        emb_dim=args.get("emb_dim", 32),
        hidden_dim=args.get("hidden_dim", 48),
        n_heads=args.get("n_heads", 2),
        social_radius=args.get("social_radius", UNIT_DEFAULTS["pixels"]["social_radius_lite"]),
        dropout=0.0,
        use_mask=args.get("use_mask", False),
        use_sigma=args.get("use_sigma", False),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    metrics = score(
        lambda b: (model(b["obs_rel"], b["obs"], b["seq_start"], obs_mask=b["obs_mask"],
                           obs_sigma=b["obs_sigma"])[1], None),
        loader, device, units,
    )
    return {
        "model": "STGAT-lite",
        "params": count_parameters(model),
        "test_seqs_seen_in_training": test_seqs_seen_by(args) if args.get("dataset", "mot17") == "mot17" else [],
        "train_meta": ckpt.get("meta"),
        **metrics,
    }

def evaluate_pro(ckpt: dict | None, loader: DataLoader, device: torch.device, units: str) -> dict | None:
    if ckpt is None:
        return None
    args = ckpt.get("args", {})

    model = STGATPro(
        obs_len=args.get("obs_len", 8),
        pred_len=args.get("pred_len", 12),
        k_modes=args.get("k_modes", 3),
        emb_dim=args.get("emb_dim", 32),
        hidden_dim=args.get("hidden_dim", 64),
        social_radius=args.get("social_radius", UNIT_DEFAULTS["pixels"]["social_radius_pro"]),
        dropout=0.0,
        vel_norm=args.get("vel_norm", UNIT_DEFAULTS["pixels"]["vel_norm"]),
        use_mask=args.get("use_mask", False),
        use_sigma=args.get("use_sigma", False),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    def predict(b):
        _, preds_abs, prob_logits = model(
            obs_rel=b["obs_rel"], obs_abs=b["obs"], seq_start=b["seq_start"], scale=b["scale"],
            obs_mask=b["obs_mask"], obs_sigma=b["obs_sigma"],
        )
        return preds_abs, prob_logits

    return {
        "model": f"STGAT-Pro (Anisotropic + K={args.get('k_modes', 3)})",
        "params": count_parameters(model),
        "test_seqs_seen_in_training": test_seqs_seen_by(args) if args.get("dataset", "mot17") == "mot17" else [],
        "train_meta": ckpt.get("meta"),
        **score(predict, loader, device, units),
    }

def main() -> int:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    units = DATASET_UNITS[args.dataset]
    print(f"Device: {device}")
    if args.dataset == "mot17":
        print(f"Evaluation sequences: {args.sequences}\n")
    else:
        print(f"Evaluation scene: {args.scene} (test split)\n")

    ds = build_dataset(
        args.dataset, args.data, "test", obs_len=8, pred_len=12, target_fps=args.target_fps,
        sequences=args.sequences if args.dataset == "mot17" else None, scene=args.scene,
        obs_keep=args.obs_keep,
        noise=NoiseModel.parse(args.eval_noise).scaled(args.noise_scale) if args.eval_noise else None,
    )
    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate_trajectories)

    results = []

    res_cv = evaluate_baseline(loader, device, units)
    results.append(res_cv)

    res_lite = evaluate_lite(load_checkpoint(args.ckpt_lite, args, device), loader, device, units)
    if res_lite:
        results.append(res_lite)

    res_pro = evaluate_pro(load_checkpoint(args.ckpt_pro, args, device), loader, device, units)
    if res_pro:
        results.append(res_pro)

    print("\n" + "=" * 92)
    print(f"{'Model':35s} | {'Params':>8s} | {'ADE':>9s} | {'FDE':>9s} | {'minADE':>8s} | {'minFDE':>8s} | {'mode acc':>8s}   ({units})")
    print("-" * 92)
    for r in results:
        print(f"{r['model']:35s} | {r['params']:8,d} | {r['ade']:9.3f} | {r['fde']:9.3f} | "
              f"{r['min_ade']:8.3f} | {r['min_fde']:8.3f} | {r['mode_acc']:8.2f}")
    print("=" * 92)
    print(f"Per-pedestrian means over {results[0]['n_peds']} pedestrians in {len(ds)} windows.")
    if "collision_rate" in results[0]:
        print("Collision rate (top-1): " + ", ".join(
            f"{r['model']} {r['collision_rate']:.3f}" for r in results)
            + f" | ground truth {results[0]['gt_collision_rate']:.3f}")
    print()
    for r in results:
        seen = sorted(set(r.get("test_seqs_seen_in_training", [])).intersection(args.sequences))
        if args.dataset == "mot17" and seen:
            print(f"WARNING: {r['model']} was trained or selected on {seen}; its numbers are not held-out.")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump({
                "meta": run_metadata(),
                "dataset": args.dataset,
                "units": units,
                "split": args.sequences if args.dataset == "mot17" else f"{args.scene or args.dataset}/test",
                "obs_keep": args.obs_keep,
                "eval_noise": args.eval_noise,
                "noise_scale": args.noise_scale,
                "n_windows": len(ds),
                "checkpoints": {"lite": str(args.ckpt_lite), "pro": str(args.ckpt_pro)},
                "results": results,
            }, f, indent=2)
        print(f"Saved benchmark results to {args.output}")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
