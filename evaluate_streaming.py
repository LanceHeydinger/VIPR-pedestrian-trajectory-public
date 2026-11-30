from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from vipr.data import ETHUCY_SCENES, UNIT_DEFAULTS, load_ethucy_file
from vipr.models import ConstantVelocityBaseline, STGATLite, STGATPro
from vipr.streaming import COMPENSATIONS, evaluate_sequence, summarise, torch_predictor
from vipr.utils import run_metadata

ETHUCY_STEP_S = 0.4

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Latency-charged evaluation of trajectory forecasts.")
    p.add_argument("--data", type=Path, required=True, help="ETH/UCY root (data/ethucy).")
    p.add_argument("--scene", choices=ETHUCY_SCENES, required=True)
    p.add_argument("--ckpt-lite", type=Path, default=None)
    p.add_argument("--ckpt-pro", type=Path, default=None)
    p.add_argument("--latencies", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.4, 0.8],
                   help="End-to-end latencies in seconds (capture to usable forecast).")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()

def load_model(path: Path, kind: str, scene: str, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    a = ckpt.get("args", {})
    if a.get("dataset") != "ethucy" or a.get("scene") != scene:
        raise SystemExit(f"{path} is not an ETH/UCY model that held out {scene!r}.")
    common = dict(obs_len=a.get("obs_len", 8), pred_len=a.get("pred_len", 12),
                  emb_dim=a.get("emb_dim", 32), social_radius=a["social_radius"], dropout=0.0,
                  use_mask=a.get("use_mask", False), use_sigma=a.get("use_sigma", False))
    if kind == "pro":
        model = STGATPro(k_modes=a.get("k_modes", 3), hidden_dim=a.get("hidden_dim", 64),
                         vel_norm=a.get("vel_norm", UNIT_DEFAULTS["meters"]["vel_norm"]), **common)
    else:
        model = STGATLite(hidden_dim=a.get("hidden_dim", 48), n_heads=a.get("n_heads", 2), **common)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()

def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    models = {"Constant Velocity": torch_predictor(ConstantVelocityBaseline().to(device), device, "cv")}
    if args.ckpt_lite:
        models["STGAT-lite"] = torch_predictor(load_model(args.ckpt_lite, "lite", args.scene, device), device, "lite")
    if args.ckpt_pro:
        models["STGAT-Pro"] = torch_predictor(load_model(args.ckpt_pro, "pro", args.scene, device), device, "pro")

    files = sorted((args.data / args.scene / "test").glob("*.txt"))
    sequences = [load_ethucy_file(f) for f in files]

    results = []
    for latency in args.latencies:
        for name, predictor in models.items():
            merged: dict[str, list[np.ndarray]] = {}
            for positions in sequences:
                for comp, errs in evaluate_sequence(positions, predictor, latency, ETHUCY_STEP_S).items():
                    merged.setdefault(comp, []).extend(errs)
            summary = summarise(merged)
            results.append({"model": name, "latency_s": latency, **summary})
            row = "  ".join(f"{c} {summary[c]['ade']:.3f}/{summary[c]['fde']:.3f}"
                            for c in ("offline", *COMPENSATIONS) if c in summary)
            print(f"latency {latency:4.2f}s  {name:18s} {row}  (ADE/FDE m, n={summary['offline']['n']})")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "meta": run_metadata(), "scene": args.scene, "step_s": ETHUCY_STEP_S,
            "checkpoints": {"lite": str(args.ckpt_lite), "pro": str(args.ckpt_pro)},
            "results": results,
        }, indent=2), encoding="utf-8")
        print(f"Saved {args.output}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
