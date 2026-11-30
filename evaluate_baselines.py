from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from vipr.data import ETHUCY_SCENES, UNIT_DEFAULTS
from vipr.metrics import MetricAccumulator
from vipr.utils import run_metadata

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Social-STGCNN pretrained models.")
    p.add_argument("--repo", type=Path, required=True, help="Path to the Social-STGCNN repository.")
    p.add_argument("--scenes", nargs="*", default=ETHUCY_SCENES)
    p.add_argument("--ks", type=int, nargs="+", default=[3, 20])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()

def rel_to_abs(rel: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
    return torch.cumsum(rel, dim=0) + start.unsqueeze(0)

@torch.no_grad()
def evaluate_scene(repo: Path, scene: str, ks: list[int], device: torch.device) -> dict:
    import networkx as nx
    if not hasattr(nx, "from_numpy_matrix"):
        nx.from_numpy_matrix = nx.from_numpy_array
    sys.path.insert(0, str(repo))
    from model import social_stgcnn
    from utils import TrajectoryDataset

    ckpt_dir = repo / "checkpoint" / f"social-stgcnn-{scene}"
    with open(ckpt_dir / "args.pkl", "rb") as f:
        a = pickle.load(f)
    model = social_stgcnn(n_stgcnn=a.n_stgcnn, n_txpcnn=a.n_txpcnn, output_feat=a.output_size,
                          seq_len=a.obs_seq_len, kernel_size=a.kernel_size,
                          pred_seq_len=a.pred_seq_len).to(device)
    model.load_state_dict(torch.load(ckpt_dir / "val_best.pth", map_location=device))
    model.eval()

    ds = TrajectoryDataset(str(repo / "datasets" / scene / "test") + "/", obs_len=a.obs_seq_len,
                           pred_len=a.pred_seq_len, skip=1, norm_lap_matr=True)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    thr = UNIT_DEFAULTS["meters"]["collision_threshold"]
    accs = {"top1": MetricAccumulator(collision_threshold=thr)}
    accs.update({f"best_of_{k}": MetricAccumulator(collision_threshold=thr) for k in ks})

    for batch in loader:
        obs_traj, pred_traj_gt, _, _, _, _, V_obs, A_obs, _, _ = [t.to(device) for t in batch]
        n = obs_traj.shape[1]
        V_pred, _ = model(V_obs.permute(0, 3, 1, 2), A_obs.squeeze(0))
        V_pred = V_pred.permute(0, 2, 3, 1).squeeze(0)[:, :n, :]

        mean = V_pred[..., 0:2]
        sx, sy, corr = torch.exp(V_pred[..., 2]), torch.exp(V_pred[..., 3]), torch.tanh(V_pred[..., 4])
        cov = torch.stack([torch.stack([sx * sx, corr * sx * sy], -1),
                           torch.stack([corr * sx * sy, sy * sy], -1)], -2)
        dist = torch.distributions.MultivariateNormal(mean, cov)

        last = obs_traj[0, :, :, -1]
        target = pred_traj_gt[0].permute(0, 2, 1)
        seq_start = torch.tensor([0, n], device=device)

        top1 = rel_to_abs(mean, last).permute(1, 0, 2)
        accs["top1"].update(top1, target, seq_start=seq_start)
        for k in ks:
            samples = torch.stack([rel_to_abs(dist.sample(), last) for _ in range(k)])
            accs[f"best_of_{k}"].update(samples.permute(2, 0, 1, 3), target, seq_start=seq_start)

    sys.path.remove(str(repo))
    for mod in ("model", "utils", "metrics"):
        sys.modules.pop(mod, None)
    return {name: acc.result() for name, acc in accs.items()}

def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    results = {}
    for scene in args.scenes:
        results[scene] = evaluate_scene(args.repo, scene, args.ks, device)
        r = results[scene]
        print(f"{scene:6s} top-1 {r['top1']['ade']:.3f}/{r['top1']['fde']:.3f}  "
              + "  ".join(f"best-of-{k} {r[f'best_of_{k}']['min_ade']:.3f}/{r[f'best_of_{k}']['min_fde']:.3f}"
                          for k in args.ks)
              + f"  (n={r['top1']['n_peds']})")
    for variant in ["top1"] + [f"best_of_{k}" for k in args.ks]:
        a, f = ("ade", "fde") if variant == "top1" else ("min_ade", "min_fde")
        ade = np.mean([results[s][variant][a] for s in args.scenes])
        fde = np.mean([results[s][variant][f] for s in args.scenes])
        print(f"AVG {variant:10s} {ade:.3f}/{fde:.3f}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "meta": run_metadata(), "model": "Social-STGCNN (official pretrained)",
            "repo": str(args.repo), "seed": args.seed, "results": results,
        }, indent=2), encoding="utf-8")
        print(f"Saved {args.output}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
