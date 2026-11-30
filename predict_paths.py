from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from vipr.data import DEFAULT_TARGET_FPS, skip_for_fps
from vipr.models import STGATLite, STGATPro, ConstantVelocityBaseline
from vipr.utils import read_seqinfo

_PALETTE = [
    (0, 255, 0),
    (255, 120, 0),
    (0, 220, 255),
    (255, 0, 255),
    (0, 255, 255),
    (255, 80, 80),
    (128, 255, 0),
    (255, 128, 200),
    (0, 140, 255),
    (200, 220, 0),
]

def _color_for(track_id: int) -> tuple[int, int, int]:
    return _PALETTE[track_id % len(_PALETTE)]

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict and visualize pedestrian paths.")
    p.add_argument("video", type=Path, help="Input video file or MOT17 sequence directory.")
    p.add_argument("--checkpoint", type=Path, default=None,
                   help="Path to trained STGAT-lite or STGAT-Pro checkpoint.")
    p.add_argument("--baseline", action="store_true",
                   help="Use constant-velocity baseline.")
    p.add_argument("--output", type=Path, default=None,
                   help="Output annotated video file.")
    p.add_argument("--jsonl", type=Path, default=None,
                   help="Optional per-frame JSONL output.")
    p.add_argument("--model-yolo", default="yolo11n-pose.pt",
                   help="YOLO model.")
    p.add_argument("--confidence", type=float, default=0.35,
                   help="YOLO detection confidence threshold.")
    p.add_argument("--show", action="store_true",
                   help="Display annotated video while processing.")
    p.add_argument("--obs-len", type=int, default=8)
    p.add_argument("--pred-len", type=int, default=12)
    p.add_argument("--target-fps", type=float, default=DEFAULT_TARGET_FPS,
                   help="Effective frame rate the model was trained at; frame skip is derived from the video's fps.")
    p.add_argument("--max-frames", type=int, default=None,
                   help="Maximum frames to process.")
    return p.parse_args()

def load_predictor(args: argparse.Namespace, device: torch.device):
    if args.baseline or args.checkpoint is None:
        print("Using constant-velocity baseline.")
        return ConstantVelocityBaseline(pred_len=args.pred_len).to(device), {}

    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved = ckpt.get("args", {})
    if saved.get("units", "pixels") != "pixels":
        raise SystemExit(
            f"{args.checkpoint} predicts in {saved['units']}, but this script works in image pixels. "
            "This demo supports pixel-space (MOT17) checkpoints only."
        )

    if "k_modes" in saved:
        print(f"Detected STGAT-Pro (K={saved.get('k_modes', 3)} multimodal paths)")
        model = STGATPro(
            obs_len=saved.get("obs_len", args.obs_len),
            pred_len=saved.get("pred_len", args.pred_len),
            k_modes=saved.get("k_modes", 3),
            emb_dim=saved.get("emb_dim", 32),
            hidden_dim=saved.get("hidden_dim", 64),
            social_radius=saved.get("social_radius", 300.0),
            dropout=0.0,
            vel_norm=saved.get("vel_norm", 50.0),
            use_mask=saved.get("use_mask", False),
            use_sigma=saved.get("use_sigma", False),
        ).to(device)
    else:
        print("Detected STGAT-lite")
        model = STGATLite(
            obs_len=saved.get("obs_len", args.obs_len),
            pred_len=saved.get("pred_len", args.pred_len),
            emb_dim=saved.get("emb_dim", 32),
            hidden_dim=saved.get("hidden_dim", 48),
            n_heads=saved.get("n_heads", 2),
            social_radius=saved.get("social_radius", 200.0),
            use_mask=saved.get("use_mask", False),
            use_sigma=saved.get("use_sigma", False),
            dropout=0.0,
        ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  Loaded model from epoch {ckpt.get('epoch', '?')}")
    return model, saved

def resolve_video_source(source_path: Path) -> tuple[str, float, int, int]:

    if source_path.is_dir():
        if (source_path / "seqinfo.ini").is_file():
            meta = read_seqinfo(source_path)
            pattern = str(source_path / "img1" / "%06d.jpg")
            return pattern, float(meta["fps"]), meta["im_width"], meta["im_height"]
        elif (source_path.parent / "seqinfo.ini").is_file():
            meta = read_seqinfo(source_path.parent)
            pattern = str(source_path / "%06d.jpg")
            return pattern, float(meta["fps"]), meta["im_width"], meta["im_height"]
        else:
            pattern = str(source_path / "%06d.jpg")
            return pattern, 30.0, 1920, 1080

    if source_path.is_file():
        cap = cv2.VideoCapture(str(source_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if (math.isfinite(fps) and fps > 0) else 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return str(source_path), fps, w, h

    return str(source_path), 30.0, 1920, 1080

def main() -> int:
    args = parse_args()
    video_src, fps, width, height = resolve_video_source(args.video)
    print(f"Input source: {video_src} ({width}x{height} @ {fps:.1f} fps)")
    args.skip = skip_for_fps(fps, args.target_fps)
    print(f"Frame skip: {args.skip} ({fps / args.skip:.2f} fps effective)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    predictor, _ = load_predictor(args, device)
    is_pro = isinstance(predictor, STGATPro)

    yolo = YOLO(args.model_yolo)

    cap = cv2.VideoCapture(video_src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {args.video}")

    writer = None
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
    json_file = args.jsonl.open("w", encoding="utf-8") if args.jsonl else None

    histories: dict[int, deque] = defaultdict(lambda: deque(maxlen=500))

    ema_centroids: dict[int, tuple[float, float]] = {}

    predicted_paths: dict[int, tuple[np.ndarray, list[np.ndarray]]] = {}
    last_prediction_frame = -args.skip
    frame_idx = 0

    try:
        while True:
            if args.max_frames is not None and frame_idx >= args.max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break

            result = yolo.track(
                frame, persist=True, classes=[0], conf=args.confidence,
                tracker="bytetrack.yaml", verbose=False, device=str(device),
            )[0]

            current_detections: dict[int, tuple[float, float, float, tuple[int, int, int, int]]] = {}
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().tolist()
                ids = result.boxes.id
                track_ids = (
                    ids.int().cpu().tolist() if ids is not None
                    else list(range(len(boxes)))
                )
                for box, tid in zip(boxes, track_ids):
                    x1, y1, x2, y2 = map(int, box)
                    raw_cx = (x1 + x2) / 2.0
                    raw_cy = (y1 + y2) / 2.0
                    bh = max(y2 - y1, 20.0)

                    if tid in ema_centroids:
                        prev_cx, prev_cy = ema_centroids[tid]
                        cx = 0.65 * raw_cx + 0.35 * prev_cx
                        cy = 0.65 * raw_cy + 0.35 * prev_cy
                    else:
                        cx, cy = raw_cx, raw_cy
                    ema_centroids[tid] = (cx, cy)

                    current_detections[tid] = (cx, cy, bh, (x1, y1, x2, y2))
                    histories[tid].append((frame_idx, cx, cy, bh))

            run_prediction = (
                frame_idx - last_prediction_frame >= args.skip
                and len(current_detections) > 0
            )

            if run_prediction:
                last_prediction_frame = frame_idx
                active_ids = []
                obs_list = []
                scale_list = []

                for tid in current_detections:
                    hist = histories[tid]
                    subsampled = []
                    for i in range(len(hist) - 1, -1, -1):
                        if len(subsampled) == 0 or (subsampled[-1][0] - hist[i][0]) >= args.skip:
                            subsampled.append(hist[i])
                            if len(subsampled) >= args.obs_len:
                                break
                    subsampled.reverse()

                    if len(subsampled) >= 3:

                        while len(subsampled) < args.obs_len:

                            vx = subsampled[1][1] - subsampled[0][1]
                            vy = subsampled[1][2] - subsampled[0][2]
                            prev_t = subsampled[0][0] - args.skip
                            prev_cx = subsampled[0][1] - vx
                            prev_cy = subsampled[0][2] - vy
                            prev_h = subsampled[0][3]
                            subsampled.insert(0, (prev_t, prev_cx, prev_cy, prev_h))

                        positions = np.array([[s[1], s[2]] for s in subsampled], dtype=np.float32)
                        obs_list.append(positions)
                        scale_list.append([subsampled[-1][3] / 200.0])
                        active_ids.append(tid)

                if len(active_ids) > 0:
                    obs_abs = torch.tensor(np.stack(obs_list), dtype=torch.float32, device=device)
                    obs_rel = torch.zeros_like(obs_abs)
                    obs_rel[:, 1:, :] = obs_abs[:, 1:, :] - obs_abs[:, :-1, :]
                    scale_t = torch.tensor(scale_list, dtype=torch.float32, device=device)
                    seq_start = torch.tensor([0, len(active_ids)], dtype=torch.long, device=device)

                    with torch.no_grad():
                        if is_pro:
                            _, preds_abs, prob_logits = predictor(
                                obs_rel, obs_abs, seq_start, scale=scale_t
                            )
                            top1_idx = prob_logits.argmax(dim=-1).cpu().numpy()
                            preds_np = preds_abs.cpu().numpy()

                            for i, tid in enumerate(active_ids):
                                primary = preds_np[i, top1_idx[i]]
                                alt_modes = [
                                    preds_np[i, k] for k in range(preds_np.shape[1])
                                    if k != top1_idx[i]
                                ]

                                if tid in predicted_paths:
                                    prev_primary = predicted_paths[tid][0]
                                    primary = 0.75 * primary + 0.25 * prev_primary

                                predicted_paths[tid] = (primary, alt_modes)
                        else:
                            _, pred_abs = predictor(obs_rel, obs_abs, seq_start)
                            preds_np = pred_abs.cpu().numpy()

                            for i, tid in enumerate(active_ids):
                                primary = preds_np[i]
                                if tid in predicted_paths:
                                    primary = 0.75 * primary + 0.25 * predicted_paths[tid][0]
                                predicted_paths[tid] = (primary, [])

            for tid, (cx, cy, _, (x1, y1, x2, y2)) in current_detections.items():
                color = _color_for(tid)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"ID {tid}"
                cv2.putText(frame, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
                cv2.circle(frame, (round(cx), round(cy)), 5, color, -1)

                if tid in predicted_paths:
                    primary_path, alt_modes = predicted_paths[tid]

                    for alt in alt_modes:
                        alt_pts = [(round(cx), round(cy))]
                        for t in range(len(alt)):
                            px = max(0, min(width - 1, alt[t, 0]))
                            py = max(0, min(height - 1, alt[t, 1]))
                            alt_pts.append((round(px), round(py)))
                        for i in range(len(alt_pts) - 1):
                            cv2.line(frame, alt_pts[i], alt_pts[i + 1], (200, 200, 200), 1, cv2.LINE_AA)

                    pts = [(round(cx), round(cy))]
                    for t in range(len(primary_path)):
                        px = max(0, min(width - 1, primary_path[t, 0]))
                        py = max(0, min(height - 1, primary_path[t, 1]))
                        pts.append((round(px), round(py)))

                    for i in range(len(pts) - 1):
                        thickness = max(1, 4 - i // 4)
                        cv2.line(frame, pts[i], pts[i + 1], color, thickness, cv2.LINE_AA)

                    if len(pts) >= 2:
                        cv2.arrowedLine(frame, pts[-2], pts[-1], color, 2, tipLength=0.35)

                    pred_time = args.pred_len * args.skip / fps
                    end_label = f"+{pred_time:.1f}s"
                    cv2.putText(frame, end_label, (pts[-1][0] + 6, pts[-1][1] - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(frame, end_label, (pts[-1][0] + 6, pts[-1][1] - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

            if json_file:
                for tid in current_detections:
                    record: dict[str, Any] = {
                        "frame": frame_idx,
                        "track_id": tid,
                        "center_px": list(current_detections[tid][:2]),
                    }
                    if tid in predicted_paths:
                        record["predicted_path"] = predicted_paths[tid][0].tolist()
                    json_file.write(json.dumps(record) + "\n")

            if writer:
                writer.write(frame)
            if args.show:
                cv2.imshow("VIPR Path Prediction (q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1

    finally:
        cap.release()
        if writer:
            writer.release()
        if json_file:
            json_file.close()
        if args.show:
            cv2.destroyAllWindows()

    print(f"Processed {frame_idx} frames.")
    if args.output:
        print(f"Output video: {args.output}")
    if args.jsonl:
        print(f"Predictions JSONL: {args.jsonl}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
