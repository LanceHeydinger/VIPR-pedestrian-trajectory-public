from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch

COMPENSATIONS = ("none", "age_shift", "reanchor")

Predictor = Callable[[np.ndarray], np.ndarray]

def schedule(n_frames: int, first: int, latency_steps: float) -> list[tuple[int, float]]:
    runs = []
    start = float(first)
    while True:
        capture = int(math.floor(start + 1e-9))
        if capture >= n_frames:
            return runs
        finish = start + latency_steps
        runs.append((capture, finish))

        start = max(finish, capture + 1.0)

def _extend(forecast: np.ndarray, length: int) -> np.ndarray:
    n, t, _ = forecast.shape
    if length <= t:
        return forecast[:, :length]
    vel = forecast[:, -1] - forecast[:, -2] if t > 1 else np.zeros_like(forecast[:, -1])
    extra = forecast[:, -1:] + vel[:, None] * np.arange(1, length - t + 1)[None, :, None]
    return np.concatenate([forecast, extra], axis=1)

def evaluate_sequence(
    positions: np.ndarray,
    predictor: Predictor,
    latency_s: float,
    step_s: float,
    obs_len: int = 8,
    pred_len: int = 12,
    compensations: tuple[str, ...] = COMPENSATIONS,
) -> dict[str, list[np.ndarray]]:
    n_peds, n_frames, _ = positions.shape
    latency_steps = latency_s / step_s
    present = ~np.isnan(positions).any(axis=-1)

    cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def forecast_at(capture: int) -> tuple[np.ndarray, np.ndarray]:
        if capture not in cache:
            lo = capture - obs_len + 1
            peds = np.flatnonzero(present[:, lo:capture + 1].all(axis=1)) if lo >= 0 else np.array([], int)
            preds = predictor(positions[peds, lo:capture + 1]) if len(peds) else np.zeros((0, pred_len, 2))
            cache[capture] = (peds, preds)
        return cache[capture]

    errors: dict[str, list[np.ndarray]] = {c: [] for c in compensations}
    errors["offline"] = []
    runs = schedule(n_frames, obs_len - 1, latency_steps)
    run_i = -1
    for tau in range(obs_len - 1, n_frames - pred_len):
        while run_i + 1 < len(runs) and runs[run_i + 1][1] <= tau + 1e-9:
            run_i += 1
        if run_i < 0:
            continue
        capture = runs[run_i][0]
        age = tau - capture

        peds, preds = forecast_at(capture)
        fresh_peds, fresh_preds = forecast_at(tau)
        future_ok = present[:, tau + 1:tau + pred_len + 1].all(axis=1)
        fresh_row = {p: i for i, p in enumerate(fresh_peds)}
        keep = [i for i, p in enumerate(peds) if future_ok[p] and p in fresh_row]
        if not keep:
            continue
        peds_k, preds_k = peds[keep], preds[keep]
        truth = positions[peds_k, tau + 1:tau + pred_len + 1]

        offline = fresh_preds[[fresh_row[p] for p in peds_k]]
        errors["offline"].append(np.linalg.norm(offline - truth, axis=-1))

        for comp in compensations:
            if comp == "none":
                guess = preds_k
            else:
                ext = _extend(preds_k, pred_len + age)
                guess = ext[:, age:age + pred_len]
                if comp == "reanchor" and age > 0:

                    now_forecast = ext[:, age - 1]
                    guess = guess + (positions[peds_k, tau] - now_forecast)[:, None]
            errors[comp].append(np.linalg.norm(guess - truth, axis=-1))
    return errors

def summarise(errors: dict[str, list[np.ndarray]]) -> dict[str, dict[str, float]]:
    out = {}
    for comp, errs in errors.items():
        if not errs:
            continue
        e = np.concatenate(errs, axis=0)
        out[comp] = {"ade": float(e.mean()), "fde": float(e[:, -1].mean()), "n": int(e.shape[0])}
    return out

def torch_predictor(model: torch.nn.Module, device: torch.device, kind: str) -> Predictor:

    @torch.no_grad()
    def predict(obs_abs: np.ndarray) -> np.ndarray:
        obs = torch.as_tensor(obs_abs, dtype=torch.float32, device=device)
        rel = torch.zeros_like(obs)
        rel[:, 1:] = obs[:, 1:] - obs[:, :-1]
        seq_start = torch.tensor([0, obs.size(0)], device=device)
        if kind == "pro":
            scale = torch.ones(obs.size(0), 1, device=device)
            _, preds, logits = model(rel, obs, seq_start, scale)
            top1 = preds[torch.arange(preds.size(0), device=device), logits.argmax(dim=-1)]
        elif kind == "lite":
            top1 = model(rel, obs, seq_start)[1]
        else:
            top1 = model(rel, obs)[1]
        return top1.cpu().numpy()

    return predict
