from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .utils import read_seqinfo

TRAIN_SEQS = ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-13"]
VAL_SEQS = ["MOT17-11"]
TEST_SEQS = ["MOT17-09", "MOT17-10"]

DEFAULT_TARGET_FPS = 5.0

DATASET_UNITS = {"mot17": "pixels", "ethucy": "meters", "tbd": "meters"}
UNIT_DEFAULTS = {

    "pixels": {"social_radius_lite": 200.0, "social_radius_pro": 300.0, "vel_norm": 50.0,
               "collision_threshold": None},

    "meters": {"social_radius_lite": 2.0, "social_radius_pro": 3.0, "vel_norm": 0.5,
               "collision_threshold": 0.2},
}

def skip_for_fps(fps: float, target_fps: float = DEFAULT_TARGET_FPS) -> int:
    return max(1, round(fps / target_fps))

def check_splits(train_seqs: list[str], val_seqs: list[str]) -> None:
    test = set(TEST_SEQS)
    for name, seqs in (("train", train_seqs), ("val", val_seqs)):
        leaked = test.intersection(seqs)
        if leaked:
            raise ValueError(
                f"{name} sequences include held-out test sequences {sorted(leaked)}; "
                f"test sequences ({TEST_SEQS}) are reserved for final evaluation."
            )
    overlap = set(train_seqs).intersection(val_seqs)
    if overlap:
        raise ValueError(f"Sequences {sorted(overlap)} are in both train and val.")

def test_seqs_seen_by(checkpoint_args: dict) -> list[str]:
    if "train_seqs" not in checkpoint_args:
        return list(TEST_SEQS)
    seen = set(checkpoint_args["train_seqs"]) | set(checkpoint_args.get("val_seqs", []))
    return sorted(seen.intersection(TEST_SEQS))

def _parse_gt(gt_path: Path) -> dict[int, dict[int, tuple[float, float, float, float]]]:
    tracks: dict[int, dict[int, tuple[float, float, float, float]]] = defaultdict(dict)
    with gt_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if len(row) < 9:
                continue
            frame = int(row[0])
            track_id = int(row[1])
            bb_left = float(row[2])
            bb_top = float(row[3])
            bb_width = float(row[4])
            bb_height = float(row[5])
            conf = int(row[6])
            cls = int(row[7])

            if conf != 1 or cls != 1:
                continue

            cx = bb_left + bb_width / 2.0
            cy = bb_top + bb_height / 2.0
            tracks[track_id][frame] = (cx, cy, bb_width, bb_height)
    return dict(tracks)

def load_sequence_trajectories(
    seq_dir: Path,
    target_fps: float = DEFAULT_TARGET_FPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    meta = read_seqinfo(seq_dir)
    skip = skip_for_fps(meta["fps"], target_fps)
    gt_path = seq_dir / "gt" / "gt.txt"
    raw_tracks = _parse_gt(gt_path)

    all_frames = sorted(
        {f for positions in raw_tracks.values() for f in positions}
    )
    if not all_frames:
        return np.array([], dtype=np.int64), np.zeros((0, 0, 2)), np.zeros((0, 0, 2)), meta["fps"]

    sampled_frames = all_frames[::skip]
    frame_to_idx = {f: i for i, f in enumerate(sampled_frames)}
    n_frames = len(sampled_frames)

    sorted_ids = sorted(raw_tracks.keys())
    n_tracks = len(sorted_ids)

    positions = np.full((n_tracks, n_frames, 2), np.nan, dtype=np.float64)
    scales = np.full((n_tracks, n_frames, 2), np.nan, dtype=np.float64)

    for tid_idx, tid in enumerate(sorted_ids):
        for frame, (cx, cy, w, h) in raw_tracks[tid].items():
            if frame in frame_to_idx:
                f_idx = frame_to_idx[frame]
                positions[tid_idx, f_idx] = [cx, cy]
                scales[tid_idx, f_idx] = [w, h]

    return np.array(sampled_frames, dtype=np.int64), positions, scales, meta["fps"]

def _extract_windows(
    positions: np.ndarray,
    scales: Optional[np.ndarray],
    obs_len: int,
    pred_len: int,
    min_pedestrians: int = 2,
) -> list[dict]:
    n_tracks, total_time, _ = positions.shape
    window = obs_len + pred_len
    if total_time < window:
        return []

    samples: list[dict] = []
    for t_start in range(total_time - window + 1):
        t_end = t_start + window
        pos_chunk = positions[:, t_start:t_end, :]

        valid = ~np.isnan(pos_chunk).any(axis=(1, 2))

        if valid.sum() < min_pedestrians:
            continue

        obs = pos_chunk[valid, :obs_len, :]
        pred = pos_chunk[valid, obs_len:, :]
        if scales is None:
            scale = np.ones(int(valid.sum()), dtype=np.float32)
        else:

            obs_h = scales[valid, t_start + obs_len - 1, 1]
            obs_h = np.maximum(obs_h, 20.0)
            scale = obs_h / 200.0

        samples.append({
            "obs": obs.astype(np.float32),
            "pred": pred.astype(np.float32),
            "scale": scale.astype(np.float32),
        })

    return samples

def _unique_sequences(mot17_dir: Path, split: str) -> list[Path]:
    split_dir = mot17_dir / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    seen_seqs: dict[str, Path] = {}
    for d in sorted(split_dir.iterdir()):
        if not d.is_dir():
            continue
        parts = d.name.split("-")
        if len(parts) >= 2:
            seq_key = "-".join(parts[:2])
            if seq_key not in seen_seqs:
                seen_seqs[seq_key] = d
    return list(seen_seqs.values())

class TrajectoryDataset(Dataset):

    obs_keep: Optional[int] = None
    history_dropout: float = 0.0
    gap_prob: float = 0.0

    noise: Optional["NoiseModel"] = None

    def __init__(
        self,
        mot17_dir: Path | str,
        split: str = "train",
        obs_len: int = 8,
        pred_len: int = 12,
        target_fps: float = DEFAULT_TARGET_FPS,
        min_pedestrians: int = 2,
        sequences: Optional[list[str]] = None,
        augment: bool = False,
    ) -> None:
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.augment = augment

        mot17_dir = Path(mot17_dir)
        seq_dirs = _unique_sequences(mot17_dir, split)

        if sequences is not None:
            seq_set = set(sequences)
            seq_dirs = [
                d for d in seq_dirs
                if "-".join(d.name.split("-")[:2]) in seq_set
            ]
            found = {"-".join(d.name.split("-")[:2]) for d in seq_dirs}
            missing = seq_set - found
            if missing:
                raise FileNotFoundError(f"Sequences not found under {mot17_dir / split}: {sorted(missing)}")

        self.samples: list[dict] = []
        for seq_dir in seq_dirs:
            _, positions, scales, fps = load_sequence_trajectories(seq_dir, target_fps=target_fps)
            windows = _extract_windows(positions, scales, obs_len, pred_len, min_pedestrians)
            self.samples.extend(windows)
            skip = skip_for_fps(fps, target_fps)
            print(
                f"  {seq_dir.name}: {fps} fps, skip {skip} -> {fps / skip:.2f} fps, "
                f"{len(windows)} windows"
            )

        print(
            f"TrajectoryDataset: {len(self.samples)} samples from "
            f"{len(seq_dirs)} sequences ({split}, augment={augment})"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[idx]
        obs = s["obs"].copy()
        pred = s["pred"].copy()
        scale = s["scale"].copy()

        sigma = np.zeros_like(obs)
        if self.noise is not None:
            seed = np.random.randint(2**31) if self.augment else idx
            obs, sigma = self.noise.apply(obs, np.random.default_rng(seed))

        if self.augment:

            if np.random.rand() > 0.5:
                obs[:, :, 0] = -obs[:, :, 0]
                pred[:, :, 0] = -pred[:, :, 0]

            theta = np.random.uniform(-math.pi, math.pi)
            cos_t, sin_t = math.cos(theta), math.sin(theta)
            rot_matrix = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float32)

            center = obs[:, -1, :].mean(axis=0, keepdims=True)
            obs = np.matmul(obs - center, rot_matrix) + center
            pred = np.matmul(pred - center, rot_matrix) + center

            speed_factor = np.random.uniform(0.85, 1.15)
            last_obs = obs[:, -1:, :]
            obs = last_obs + (obs - last_obs) * speed_factor
            pred = last_obs + (pred - last_obs) * speed_factor

        obs, obs_mask = degrade_history(
            obs, self.obs_keep, self.history_dropout if self.augment else 0.0,
            self.gap_prob if self.augment else 0.0,
        )

        obs_t = torch.from_numpy(obs)
        pred_t = torch.from_numpy(pred)
        scale_t = torch.from_numpy(scale).unsqueeze(-1)

        obs_rel = torch.zeros_like(obs_t)
        obs_rel[:, 1:, :] = obs_t[:, 1:, :] - obs_t[:, :-1, :]

        pred_rel = torch.zeros_like(pred_t)
        pred_rel[:, 0, :] = pred_t[:, 0, :] - obs_t[:, -1, :]
        pred_rel[:, 1:, :] = pred_t[:, 1:, :] - pred_t[:, :-1, :]

        return {
            "obs": obs_t,
            "pred": pred_t,
            "obs_rel": obs_rel,
            "pred_rel": pred_rel,
            "scale": scale_t,
            "obs_mask": torch.from_numpy(obs_mask),
            "obs_sigma": torch.from_numpy(sigma),
        }

@dataclass(frozen=True)
class NoiseModel:

    sigma0: float = 0.0
    k_range: float = 0.0
    across_ratio: float = 1.0
    rho: float = 0.0
    origin: tuple[float, float] = (0.0, 0.0)

    @classmethod
    def parse(cls, spec: str) -> "NoiseModel":
        kwargs = {}
        for item in filter(None, (s.strip() for s in spec.split(","))):
            key, value = item.split("=")
            kwargs[key.strip()] = float(value)
        return cls(**kwargs)

    def scaled(self, factor: float) -> "NoiseModel":
        return NoiseModel(self.sigma0 * factor, self.k_range * factor, self.across_ratio,
                          self.rho, self.origin)

    def apply(self, obs: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        n, t, _ = obs.shape
        ray = obs - np.asarray(self.origin, dtype=obs.dtype)
        r = np.linalg.norm(ray, axis=-1, keepdims=True)
        u_along = np.where(r > 1e-6, ray / np.maximum(r, 1e-6), [1.0, 0.0])
        u_across = np.stack([-u_along[..., 1], u_along[..., 0]], axis=-1)
        s_along = self.sigma0 + self.k_range * r[..., 0]
        s_across = self.across_ratio * s_along

        eps = rng.standard_normal((n, t, 2))
        z = np.empty_like(eps)
        z[:, 0] = eps[:, 0]
        innov = np.sqrt(max(1.0 - self.rho ** 2, 0.0))
        for k in range(1, t):
            z[:, k] = self.rho * z[:, k - 1] + innov * eps[:, k]

        noise = (z[..., 0:1] * s_along[..., None] * u_along
                 + z[..., 1:2] * s_across[..., None] * u_across)
        sigma = np.stack([s_along, s_across], axis=-1)
        return (obs + noise).astype(obs.dtype), sigma.astype(np.float32)

def degrade_history(
    obs: np.ndarray,
    obs_keep: Optional[int] = None,
    history_dropout: float = 0.0,
    gap_prob: float = 0.0,
    min_keep: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    n, obs_len, _ = obs.shape
    obs = obs.copy()
    mask = np.ones((n, obs_len), dtype=np.float32)

    if obs_keep is not None:
        keep = np.full(n, min(obs_keep, obs_len))
    else:
        keep = np.full(n, obs_len)
        short = np.random.rand(n) < history_dropout
        keep[short] = np.random.randint(min_keep, obs_len, size=int(short.sum()))

    for i in np.flatnonzero(keep < obs_len):
        start = obs_len - keep[i]
        obs[i, :start] = obs[i, start]
        mask[i, :start] = 0.0

    if gap_prob > 0:
        for i in np.flatnonzero(np.random.rand(n) < gap_prob):
            start = obs_len - keep[i]

            lo, hi = start + 1, obs_len - 3
            if hi < lo:
                continue
            g0 = np.random.randint(lo, hi + 1)
            g1 = min(g0 + np.random.randint(1, 3), obs_len - 2)
            a, b = obs[i, g0 - 1], obs[i, g1]
            w = (np.arange(g0, g1) - (g0 - 1)) / (g1 - (g0 - 1))
            obs[i, g0:g1] = a + w[:, None] * (b - a)
            mask[i, g0:g1] = 0.0

    return obs, mask

ETHUCY_SCENES = ["eth", "hotel", "univ", "zara1", "zara2"]

def load_ethucy_file(path: Path) -> np.ndarray:
    data = np.loadtxt(path, ndmin=2)
    frames = np.unique(data[:, 0])
    peds = np.unique(data[:, 1])
    frame_idx = {f: i for i, f in enumerate(frames)}
    ped_idx = {p: i for i, p in enumerate(peds)}
    positions = np.full((len(peds), len(frames), 2), np.nan, dtype=np.float64)
    for frame, ped, x, y in data[:, :4]:
        positions[ped_idx[ped], frame_idx[frame]] = (x, y)
    return positions

class EthUcyDataset(TrajectoryDataset):

    def __init__(
        self,
        root: Path | str,
        scene: str,
        split: str = "train",
        obs_len: int = 8,
        pred_len: int = 12,
        min_pedestrians: int = 2,
        augment: bool = False,
    ) -> None:
        if scene not in ETHUCY_SCENES:
            raise ValueError(f"Unknown ETH/UCY scene {scene!r}; expected one of {ETHUCY_SCENES}")
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.augment = augment

        split_dir = Path(root) / scene / split
        files = sorted(split_dir.glob("*.txt"))
        if not files:
            raise FileNotFoundError(f"No ETH/UCY files in {split_dir}")

        self.samples: list[dict] = []
        for path in files:
            windows = _extract_windows(load_ethucy_file(path), None, obs_len, pred_len, min_pedestrians)
            self.samples.extend(windows)
            print(f"  {path.name}: {len(windows)} windows")

        print(
            f"EthUcyDataset: {len(self.samples)} samples from {len(files)} files "
            f"({scene}/{split}, augment={augment})"
        )

TBD_TEST_SESSIONS = [5, 10, 15, 20, 25, 30]
TBD_VAL_SESSIONS = [6, 11, 16, 21, 26, 31]
TBD_LABEL_HZ = 10
TBD_SUBSAMPLE = 4

def load_tbd_file(path: Path, subsample: int = TBD_SUBSAMPLE) -> np.ndarray:
    data = np.loadtxt(path, ndmin=2)
    data = data[data[:, 0] % subsample == 0]
    steps = (data[:, 0] // subsample).astype(np.int64)
    steps -= steps.min()
    peds = np.unique(data[:, 1])
    ped_idx = {p: i for i, p in enumerate(peds)}
    positions = np.full((len(peds), int(steps.max()) + 1, 2), np.nan, dtype=np.float64)
    for step, ped, x, y in zip(steps, data[:, 1], data[:, 2], data[:, 3]):
        positions[ped_idx[ped], step] = (x, y)
    return positions

def tbd_sessions(role: str) -> set[int]:
    if role == "test":
        return set(TBD_TEST_SESSIONS)
    if role == "val":
        return set(TBD_VAL_SESSIONS)
    return set(range(1, 34)) - set(TBD_TEST_SESSIONS) - set(TBD_VAL_SESSIONS)

class TbdDataset(TrajectoryDataset):

    def __init__(
        self,
        root: Path | str,
        split: str = "train",
        obs_len: int = 8,
        pred_len: int = 12,
        min_pedestrians: int = 1,
        augment: bool = False,
    ) -> None:
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.augment = augment
        root = Path(root)
        traj_dir = root / "3d_traj" if (root / "3d_traj").is_dir() else root
        sessions = tbd_sessions(split)
        files = sorted(f for f in traj_dir.glob("*.txt") if int(f.stem.split("_")[0]) in sessions)
        if not files:
            raise FileNotFoundError(f"No TBD label files for {split} sessions in {traj_dir}")

        self.samples: list[dict] = []
        for path in files:
            self.samples.extend(
                _extract_windows(load_tbd_file(path), None, obs_len, pred_len, min_pedestrians)
            )
        print(f"TbdDataset: {len(self.samples)} samples from {len(files)} files "
              f"({split}, sessions {sorted(sessions)[:3]}..., augment={augment})")

def build_dataset(
    dataset: str,
    root: Path | str,
    role: str,
    obs_len: int = 8,
    pred_len: int = 12,
    target_fps: float = DEFAULT_TARGET_FPS,
    sequences: Optional[list[str]] = None,
    scene: Optional[str] = None,
    augment: bool = False,
    obs_keep: Optional[int] = None,
    history_dropout: float = 0.0,
    gap_prob: float = 0.0,
    noise: Optional[NoiseModel] = None,
) -> TrajectoryDataset:
    if dataset == "mot17":
        if sequences is None:
            sequences = {"train": TRAIN_SEQS, "val": VAL_SEQS, "test": TEST_SEQS}[role]
        ds = TrajectoryDataset(
            root, "train", obs_len, pred_len, target_fps=target_fps,
            sequences=sequences, augment=augment,
        )
    elif dataset == "ethucy":
        if scene is None:
            raise ValueError("ETH/UCY needs --scene (one of %s)" % ETHUCY_SCENES)
        ds = EthUcyDataset(root, scene, role, obs_len, pred_len, augment=augment)
    elif dataset == "tbd":
        ds = TbdDataset(root, role, obs_len, pred_len, augment=augment)
    else:
        raise ValueError(f"Unknown dataset {dataset!r}; expected one of {sorted(DATASET_UNITS)}")
    ds.obs_keep = obs_keep
    ds.history_dropout = history_dropout
    ds.gap_prob = gap_prob
    ds.noise = noise
    return ds

def collate_trajectories(batch: list[dict[str, torch.Tensor]]) -> dict:
    obs_list = []
    pred_list = []
    obs_rel_list = []
    pred_rel_list = []
    scale_list = []
    mask_list = []
    sigma_list = []
    seq_start = [0]

    for sample in batch:
        n = sample["obs"].size(0)
        obs_list.append(sample["obs"])
        pred_list.append(sample["pred"])
        obs_rel_list.append(sample["obs_rel"])
        pred_rel_list.append(sample["pred_rel"])
        scale_list.append(sample["scale"])
        mask_list.append(sample["obs_mask"])
        sigma_list.append(sample["obs_sigma"])
        seq_start.append(seq_start[-1] + n)

    return {
        "obs": torch.cat(obs_list, dim=0),
        "pred": torch.cat(pred_list, dim=0),
        "obs_rel": torch.cat(obs_rel_list, dim=0),
        "pred_rel": torch.cat(pred_rel_list, dim=0),
        "scale": torch.cat(scale_list, dim=0),
        "obs_mask": torch.cat(mask_list, dim=0),
        "obs_sigma": torch.cat(sigma_list, dim=0),
        "seq_start": torch.tensor(seq_start, dtype=torch.long),
    }
