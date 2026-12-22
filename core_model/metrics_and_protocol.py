"""Evaluation metrics, deterministic RNG control, and shared protocol grids."""
from __future__ import annotations

import math
import os
import random
import numpy as np
import torch

LAG_M: int = 2
EPOCHS: int = 420
H_COLLOC: int = 3
GRAD_CLIP: float = 1.0

VAL_ORIGINS: tuple[int, int] = (-6, -3)
VAL_HORIZON: int = 3
VAL_SEEDS: tuple[int, int] = (17, 42)
PAIRED_SEEDS: tuple[int, ...] = (
    17, 42, 101, 102, 103, 104, 105, 201, 202, 203, 204, 205,
    301, 302, 303, 304, 305, 2026, 2027, 2028,
)
ALPHA_GRID: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
BETA_GRID: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
LR_GRID: tuple[float, float] = (0.01, 0.02)
WD_GRID: tuple[float, float] = (0.5, 2.0)
XI_GRID: tuple[float, ...] = (0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25)
EMA_RHO_GRID: tuple[float, ...] = (0.30, 0.50, 0.70, 0.85, 0.95)
FAGO_ORDER_GRID: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0)
PROTOCOLS: tuple[str, str] = ("rolling", "fixed_origin")


def default_paired_seeds(num_runs: int = 20) -> tuple[int, ...]:
    """Generate a deterministic tuple of paired initialization seeds."""
    if num_runs < 0:
        raise ValueError("num_runs must be non-negative")
    if num_runs <= len(PAIRED_SEEDS):
        return PAIRED_SEEDS[:num_runs]
    start = PAIRED_SEEDS[-1] + 1
    return PAIRED_SEEDS + tuple(range(start, start + num_runs - len(PAIRED_SEEDS)))


def seed_everything(seed: int) -> None:
    """Fix Python, NumPy, and single-thread PyTorch RNG states."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    try:
        torch.use_deterministic_algorithms(True)
    except RuntimeError:
        pass


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Compute MAPE (%), MAE, RMSE, and sMAPE (%) on original-scale series."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if a.shape != p.shape or not np.isfinite(p).all():
        raise FloatingPointError("Invalid or non-finite forecast array.")
    err = p - a
    denom = np.abs(a) + np.abs(p)
    mape = float(np.mean(np.abs(err / a)) * 100.0) if np.all(a != 0.0) else float("nan")
    smape = float(np.mean(np.divide(2.0 * np.abs(err), denom, out=np.zeros_like(denom), where=denom > 0.0)) * 100.0)
    return {
        "MAPE": mape,
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "sMAPE": smape,
    }


def summarize_multi_seed_runs(runs: list[dict]) -> dict[str, dict[str, float]]:
    """Aggregate mean and sample standard deviation across paired random runs."""
    summary: dict[str, dict[str, float]] = {}
    for proto in PROTOCOLS:
        mapes = np.array([r[proto]["MAPE"] for r in runs], dtype=float)
        maes = np.array([r[proto]["MAE"] for r in runs], dtype=float)
        rmses = np.array([r[proto]["RMSE"] for r in runs], dtype=float)
        sd_mape = float(np.std(mapes, ddof=1)) if len(mapes) > 1 else 0.0
        summary[proto] = {
            "MAPE_mean": float(np.mean(mapes)),
            "MAPE_sd": sd_mape,
            "MAE_mean": float(np.mean(maes)),
            "RMSE_mean": float(np.mean(rmses)),
        }
    if runs and "L_data" in runs[0]:
        ld = np.mean([r["L_data"] for r in runs])
        lg = np.mean([r["L_grey"] for r in runs])
        summary["loss_balance"] = {
            "L_grey_over_L_data": float(lg / ld) if ld > 0 else 0.0,
            "grey_share_pct": float(np.mean([r.get("grey_share", 0.0) for r in runs])),
        }
    return summary
