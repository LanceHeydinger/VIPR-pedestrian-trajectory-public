from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from vipr.models import ConstantVelocityBaseline, STGATLite, STGATPro, count_parameters
from vipr.utils import run_metadata

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CPU latency benchmark for trajectory predictors.")
    p.add_argument("--ckpt-lite", type=Path, default=None)
    p.add_argument("--ckpt-pro", type=Path, default=None)
    p.add_argument("--people", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()

def build(kind: str, path: Path | None) -> torch.nn.Module:
    if kind == "cv":
        return ConstantVelocityBaseline().eval()
    a = torch.load(path, map_location="cpu", weights_only=False).get("args", {})
    common = dict(obs_len=a.get("obs_len", 8), pred_len=a.get("pred_len", 12), emb_dim=a.get("emb_dim", 32),
                  social_radius=a.get("social_radius", 3.0), dropout=0.0,
                  use_mask=a.get("use_mask", False), use_sigma=a.get("use_sigma", False))
    if kind == "pro":
        m = STGATPro(k_modes=a.get("k_modes", 3), hidden_dim=a.get("hidden_dim", 64),
                     vel_norm=a.get("vel_norm", 0.5), **common)
    else:
        m = STGATLite(hidden_dim=a.get("hidden_dim", 48), n_heads=a.get("n_heads", 2), **common)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"])
    return m.eval()

def scene(n: int, rng: np.random.Generator) -> tuple[torch.Tensor, ...]:
    steps = rng.normal(0.0, 0.3, size=(n, 8, 2)).astype(np.float32)
    obs = torch.from_numpy(np.cumsum(steps, axis=1) + rng.uniform(-5, 5, size=(n, 1, 2)).astype(np.float32))
    rel = torch.zeros_like(obs)
    rel[:, 1:] = obs[:, 1:] - obs[:, :-1]
    return rel, obs, torch.tensor([0, n]), torch.ones(n, 1)

@torch.no_grad()
def time_model(model: torch.nn.Module, kind: str, n: int, warmup: int, iters: int) -> dict:
    rel, obs, seq_start, scale = scene(n, np.random.default_rng(n))
    if kind == "pro":
        call = lambda: model(rel, obs, seq_start, scale)
    elif kind == "lite":
        call = lambda: model(rel, obs, seq_start)
    else:
        call = lambda: model(rel, obs)
    for _ in range(warmup):
        call()
    times = np.empty(iters)
    for i in range(iters):
        t0 = time.perf_counter()
        call()
        times[i] = (time.perf_counter() - t0) * 1000.0
    return {"people": n, "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)), "mean_ms": float(times.mean())}

def main() -> int:
    args = parse_args()
    torch.set_num_threads(args.threads)
    kinds = [("Constant Velocity", "cv", None)]
    if args.ckpt_lite:
        kinds.append(("STGAT-lite", "lite", args.ckpt_lite))
    if args.ckpt_pro:
        kinds.append(("STGAT-Pro", "pro", args.ckpt_pro))

    results = []
    print(f"{platform.processor() or platform.machine()} | torch {torch.__version__} | {args.threads} threads")
    for name, kind, path in kinds:
        model = build(kind, path)
        for n in args.people:
            r = time_model(model, kind, n, args.warmup, args.iters)
            results.append({"model": name, "params": count_parameters(model), **r})
            print(f"  {name:18s} N={n:3d}  p50 {r['p50_ms']:7.2f}  p95 {r['p95_ms']:7.2f}  p99 {r['p99_ms']:7.2f} ms")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "meta": run_metadata(), "cpu": platform.processor() or platform.machine(),
            "threads": args.threads, "warmup": args.warmup, "iters": args.iters, "results": results,
        }, indent=2), encoding="utf-8")
        print(f"Saved {args.output}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
