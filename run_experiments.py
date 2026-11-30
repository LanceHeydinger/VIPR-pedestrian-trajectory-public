from __future__ import annotations

import argparse
import json
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

from vipr.data import DATASET_UNITS, ETHUCY_SCENES
from vipr.utils import run_metadata

MODELS = {

    "lite": ("train.py", "best_stgat_lite.pt", "training_log.json"),
    "pro": ("train_pro.py", "best_stgat_pro.pt", "training_log_pro.json"),
}

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run multi-seed experiments and summarise them.")
    p.add_argument("dataset", choices=sorted(DATASET_UNITS))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    p.add_argument("--scenes", nargs="*", default=ETHUCY_SCENES, help="ETH/UCY scenes.")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--name", default=None, help="Experiment folder name (default: dataset).")
    p.add_argument("--models", nargs="+", choices=sorted(MODELS), default=sorted(MODELS),
                   help="Models to train (others are skipped and not evaluated).")
    p.add_argument("--lite-args", default="", help='Extra train.py options, e.g. "--no-augment".')
    p.add_argument("--pro-args", default="", help='Extra train_pro.py options, e.g. "--select-on top1_ade".')
    p.add_argument("--eval-args", default="",
                   help='Extra evaluate_all.py options, e.g. "--eval-noise sigma0=0.15 --obs-keep 3".')
    p.add_argument("--eval-tag", default="",
                   help="Suffix for eval/summary files, to score one set of models several ways.")
    p.add_argument("--allow-dirty", action="store_true",
                   help="Run even with uncommitted changes (results not reproducible).")
    p.add_argument("--summary-only", action="store_true", help="Only rebuild the summary.")
    return p.parse_args()

def run(cmd: list[str], log_path: Path) -> None:
    print("$", " ".join(cmd), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise SystemExit(f"Command failed (exit {result.returncode}); see {log_path}")

def mean_std(values: list[float]) -> dict:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n": len(values),
    }

def summarise(root: Path, scenes: list[str | None], seeds: list[int], units: str, tag: str = "") -> None:
    metrics = ("ade", "fde", "min_ade", "min_fde", "mode_acc", "collision_rate")
    per: dict[tuple[str, str], dict[str, list[float]]] = {}
    for scene in scenes:
        for seed in seeds:
            path = root / f"eval_{scene or 'test'}_s{seed}{tag}.json"
            if not path.is_file():
                continue
            for r in json.loads(path.read_text(encoding="utf-8"))["results"]:
                vals = per.setdefault((r["model"], scene or "test"), {m: [] for m in metrics})
                for m in metrics:
                    if m in r:
                        vals[m].append(r[m])

    table = {f"{model} | {scene}": {m: mean_std(v) for m, v in vals.items() if v}
             for (model, scene), vals in per.items()}

    if len(scenes) > 1:
        for model in sorted({m for m, _ in per}):
            scene_means = {
                m: [statistics.fmean(per[(model, s)][m]) for s in scenes
                    if (model, s) in per and per[(model, s)][m]]
                for m in metrics
            }
            if len(scene_means["ade"]) == len(scenes):
                table[f"{model} | AVG"] = {
                    m: {"mean": statistics.fmean(v), "std": None, "n": len(v)}
                    for m, v in scene_means.items() if len(v) == len(scenes)
                }

    (root / f"summary{tag}.json").write_text(
        json.dumps({"meta": run_metadata(), "units": units, "seeds": seeds, "table": table}, indent=2),
        encoding="utf-8",
    )
    lines = [
        f"# {root.name}{tag} summary ({units}; mean ± std over seeds {seeds})",
        "",
        "Per-pedestrian means. ADE/FDE are top-1 (the confidence head's chosen mode for STGAT-Pro); "
        "minADE/minFDE are best-of-K. AVG rows average the per-scene means.",
        "",
        "| Model | Split | ADE | FDE | minADE | minFDE | Mode acc | Collisions |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, row in table.items():
        model, scene = key.split(" | ")
        cells = []
        for m in metrics:
            s = row.get(m)
            cells.append("" if s is None else (
                f"{s['mean']:.3f}" if s["std"] is None else f"{s['mean']:.3f} ± {s['std']:.3f}"
            ))
        lines.append(f"| {model} | {scene} | " + " | ".join(cells) + " |")
    (root / f"summary{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

def main() -> int:
    args = parse_args()
    root = Path("runs") / (args.name or args.dataset)
    root.mkdir(parents=True, exist_ok=True)
    scenes: list[str | None] = args.scenes if args.dataset == "ethucy" else [None]
    units = DATASET_UNITS[args.dataset]

    if not args.summary_only:
        meta = run_metadata()
        if meta["git_dirty"] and not args.allow_dirty:
            raise SystemExit("Uncommitted code changes: commit first (or pass --allow-dirty).")
        print(f"Code version: {meta['git_commit']}  dirty={meta['git_dirty']}")

        for scene in scenes:
            tag = scene or "test"
            for seed in args.seeds:
                ckpts = {"lite": Path("none"), "pro": Path("none")}
                for model, (script, ckpt_name, log_name) in MODELS.items():
                    if model not in args.models:
                        continue
                    out = root / f"{model}_{tag}_s{seed}"
                    ckpts[model] = out / ckpt_name
                    if (out / log_name).is_file():
                        print(f"skip {out} (already trained)")
                        continue
                    out.mkdir(parents=True, exist_ok=True)
                    cmd = [sys.executable, script, "--dataset", args.dataset, "--data", str(args.data),
                           "--seed", str(seed), "--epochs", str(args.epochs), "--output", str(out)]
                    if scene:
                        cmd += ["--scene", scene]
                    cmd += shlex.split(args.lite_args if model == "lite" else args.pro_args)
                    run(cmd, out / "stdout.txt")

                eval_path = root / f"eval_{tag}_s{seed}{args.eval_tag}.json"
                cmd = [sys.executable, "evaluate_all.py", "--dataset", args.dataset, "--data", str(args.data),
                       "--ckpt-lite", str(ckpts["lite"]), "--ckpt-pro", str(ckpts["pro"]),
                       "--output", str(eval_path)]
                if scene:
                    cmd += ["--scene", scene]
                cmd += shlex.split(args.eval_args)
                run(cmd, root / f"eval_{tag}_s{seed}{args.eval_tag}.stdout.txt")

    summarise(root, scenes, args.seeds, units, args.eval_tag)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
