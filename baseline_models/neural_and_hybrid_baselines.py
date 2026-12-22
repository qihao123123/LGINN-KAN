"""Neural and hybrid baselines: unconstrained KAN, MLP, original GINN, and MFO-tuned GreyRVFL."""
from __future__ import annotations

import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit

from core_model.lginn_kan import RMSLinearBaseKAN, fit_and_evaluate_network
from core_model.metrics_and_protocol import (
    VAL_SEEDS,
    LAG_M,
    LR_GRID,
    PROTOCOLS,
    VAL_HORIZON,
    VAL_ORIGINS,
    WD_GRID,
    XI_GRID,
    compute_metrics,
    seed_everything,
)


def standalone_backbone_builder(backbone_kind: str, l0_grid_range: tuple[float, float]) -> nn.Module:
    """Build 144-parameter unconstrained KAN or 145-parameter MLP."""
    if backbone_kind == "kan":
        return RMSLinearBaseKAN(l0_grid_range)
    if backbone_kind == "mlp":
        return nn.Sequential(nn.Linear(LAG_M, 36), nn.SiLU(), nn.Linear(36, 1))
    raise ValueError(f"Unsupported standalone neural baseline: {backbone_kind}")


def run_unconstrained_neural_baseline(
    series: np.ndarray,
    n_train: int,
    backbone_kind: str,
    eval_seeds: tuple[int, ...],
    val_seeds: tuple[int, ...] = VAL_SEEDS,
) -> dict:
    """Tune unconstrained KAN or MLP over 4 (lr, wd) pairs within training and evaluate across seeds."""
    train = np.asarray(series[:n_train], dtype=float)
    best_score = float("inf")
    best_cfg = {"lr": LR_GRID[0], "wd": WD_GRID[0]}
    for lr, wd in itertools.product(LR_GRID, WD_GRID):
        scores = []
        failed = False
        for offset in VAL_ORIGINS:
            n_sub = len(train) + offset
            sub_seq = train[: n_sub + VAL_HORIZON]
            for sd in val_seeds:
                try:
                    res = fit_and_evaluate_network(
                        sub_seq,
                        n_sub,
                        standalone_backbone_builder,
                        backbone_kind,
                        "none",
                        lr=lr,
                        wd=wd,
                        xi=0.0,
                        seed=sd,
                        return_preds=False,
                    )
                    scores.extend([res[p]["MAPE"] for p in PROTOCOLS])
                except FloatingPointError:
                    failed = True
                    break
            if failed:
                break
        if not failed and scores:
            sc = float(np.mean(scores))
            if sc < best_score:
                best_score = sc
                best_cfg = {"lr": lr, "wd": wd}

    runs = [
        fit_and_evaluate_network(
            series,
            n_train,
            standalone_backbone_builder,
            backbone_kind,
            "none",
            lr=best_cfg["lr"],
            wd=best_cfg["wd"],
            xi=0.0,
            seed=sd,
            return_preds=True,
        )
        for sd in eval_seeds
    ]
    return {"locked_config": best_cfg, "runs": runs}


# ==============================================================================
# Original GINN Baseline (Xie et al., 2024)
# ==============================================================================
class OriginalGINNLoss(nn.Module):
    """Original GINN joint loss combining unnormalized MSE and L1 1-AGO grey residual."""

    def __init__(self, a_param: float, b_param: float, xi_weight: float) -> None:
        super().__init__()
        self.a_param = float(a_param)
        self.b_param = float(b_param)
        self.xi_weight = float(xi_weight)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        loss_nn = torch.mean((y_pred[1:] - y_true[1:]) ** 2)
        x1 = torch.cumsum(y_pred, dim=0, dtype=torch.float32)
        bg = 0.5 * (x1[:-1] + x1[1:])
        loss_gm = torch.mean(torch.abs(y_pred[1:] + self.a_param * bg - self.b_param))
        return (1.0 - self.xi_weight) * loss_nn + self.xi_weight * loss_gm


class OriginalGINNNet(nn.Module):
    def __init__(self, input_dim: int = 2, hidden_dim: int = 30) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def _estimate_ginn_gm_params(target_series: np.ndarray) -> tuple[float, float]:
    cum = np.cumsum(target_series)
    z = 0.5 * (cum[:-1] + cum[1:])
    B = np.column_stack([-z, np.ones(len(z))])
    u = np.linalg.lstsq(B, target_series[1:], rcond=None)[0]
    if not np.isfinite(u).all():
        raise FloatingPointError("Invalid GINN grey parameters.")
    return float(u[0]), float(u[1])


def fit_and_evaluate_ginn(series: np.ndarray, n_train: int, cfg: dict, seed: int) -> dict:
    """Train original GINN implementation and evaluate under rolling and fixed-origin protocols."""
    seed_everything(seed)
    values = np.asarray(series, dtype=float)
    train = values[:n_train]
    a_param, b_param = _estimate_ginn_gm_params(train[LAG_M:])
    net = OriginalGINNNet(LAG_M, 30)
    X = torch.tensor(np.array([train[i : i + LAG_M] for i in range(len(train) - LAG_M)]), dtype=torch.float32)
    y = torch.tensor(train[LAG_M:], dtype=torch.float32)[:, None]
    criterion = OriginalGINNLoss(a_param, b_param, cfg["xi"])
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    for _ in range(int(cfg["epochs"])):
        opt.zero_grad()
        loss = criterion(net(X), y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite GINN loss.")
        loss.backward()
        opt.step()
    net.eval()

    target = values[n_train:]
    out: dict = {}
    with torch.no_grad():
        for proto in PROTOCOLS:
            hist = list(train)
            preds = []
            for act in target:
                inp = torch.tensor(hist[-LAG_M:], dtype=torch.float32)[None, :]
                p = float(net(inp)[0, 0])
                if not np.isfinite(p):
                    raise FloatingPointError("Non-finite GINN forecast.")
                preds.append(p)
                hist.append(float(act) if proto == "rolling" else p)
            p_arr = np.asarray(preds, dtype=float)
            out[proto] = {**compute_metrics(target, p_arr), "preds": p_arr.tolist()}
    return out


def run_ginn_baseline(
    series: np.ndarray,
    n_train: int,
    eval_seeds: tuple[int, ...],
    val_seeds: tuple[int, ...] = VAL_SEEDS,
) -> dict:
    """Tune original GINN across 28 training-only candidates (2 lr x 2 update counts x 7 xi)."""
    train = np.asarray(series[:n_train], dtype=float)
    best_score = float("inf")
    best_cfg = {"lr": 0.001, "epochs": 2000, "xi": 0.12}
    for lr, epochs, xi in itertools.product((0.001, 0.005), (420, 2000), XI_GRID):
        cand = {"lr": lr, "epochs": epochs, "xi": xi}
        scores = []
        failed = False
        for offset in VAL_ORIGINS:
            n_sub = len(train) + offset
            sub_seq = train[: n_sub + VAL_HORIZON]
            for sd in val_seeds:
                try:
                    res = fit_and_evaluate_ginn(sub_seq, n_sub, cand, sd)
                    scores.extend([res[p]["MAPE"] for p in PROTOCOLS])
                except (FloatingPointError, np.linalg.LinAlgError):
                    failed = True
                    break
            if failed:
                break
        if not failed and scores:
            sc = float(np.mean(scores))
            if sc < best_score:
                best_score = sc
                best_cfg = cand

    runs = [fit_and_evaluate_ginn(series, n_train, best_cfg, sd) for sd in eval_seeds]
    return {"locked_config": best_cfg, "runs": runs}


# ==============================================================================
# Evolutionary GreyRVFL Baseline (MFO-tuned)
# ==============================================================================
def _rvfl_response(raw: np.ndarray, horizon: int, weights: np.ndarray, bias: np.ndarray, ridge: float) -> np.ndarray:
    arr = np.asarray(raw, dtype=float)
    n = len(arr)
    scale = float(np.max(np.abs(arr)))
    x = arr / scale
    s = np.cumsum(x)
    z = 0.5 * (s[:-1] + s[1:])
    t = (np.arange(2, n + horizon + 1, dtype=float) - 0.5) / n
    features = expit(t[:, None] * weights[None, :] + bias[None, :])
    B = np.column_stack([-z, features[: n - 1]])
    penalty = np.eye(B.shape[1])
    penalty[0, 0] = 0.0
    theta = np.linalg.lstsq(np.vstack([B, np.sqrt(ridge) * penalty]), np.r_[x[1:], np.zeros(B.shape[1])], rcond=None)[0]
    a = float(theta[0])
    forcing = features @ theta[1:]
    steps = np.arange(1, n + horizon, dtype=float)
    if np.any(-a * steps > 650):
        raise FloatingPointError("GreyRVFL response overflow.")
    kernel = np.exp(-a * (np.arange(len(forcing)) + 0.5))
    state = np.r_[x[0], x[0] * np.exp(-a * steps) + np.convolve(forcing, kernel)[: len(forcing)]]
    pred = np.r_[x[0], np.diff(state)] * scale
    if not np.isfinite(pred).all():
        raise FloatingPointError("Non-finite GreyRVFL response.")
    return pred


def _fit_grey_rvfl_mfo(raw: np.ndarray, width: int, ridge: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dim = 2 * width
    pop = rng.uniform(-4.0, 4.0, (20, dim))
    flames = None
    old_scores = None

    def objective(par: np.ndarray) -> float:
        try:
            return compute_metrics(raw, _rvfl_response(raw, 0, par[:width], par[width:], ridge))["MAPE"]
        except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
            return 1e100

    for iteration in range(150):
        scores = np.array([objective(p) for p in pop])
        scores = np.where(np.isfinite(scores), scores, 1e100)
        pool = pop if flames is None else np.vstack([flames, pop])
        pooled = scores if old_scores is None else np.r_[old_scores, scores]
        order = np.argsort(pooled, kind="stable")[:20]
        flames = pool[order].copy()
        old_scores = pooled[order].copy()
        count = max(1, int(np.ceil(20 - iteration * 19 / 150)))
        r = -1.0 - iteration / 150.0
        for j in range(20):
            flame = flames[min(j, count - 1)]
            tau = (r - 1.0) * rng.random(dim) + 1.0
            pop[j] = np.clip(flame + np.abs(flame - pop[j]) * np.exp(tau) * np.cos(2.0 * np.pi * tau), -4.0, 4.0)
    if old_scores is None or old_scores[0] >= 1e50:
        raise FloatingPointError("No valid MFO solution for GreyRVFL.")
    return flames[0]


def evaluate_grey_rvfl_single_seed(series: np.ndarray, n_train: int, width: int, ridge: float, seed: int) -> dict:
    values = np.asarray(series, dtype=float)
    target = values[n_train:]
    par0 = _fit_grey_rvfl_mfo(values[:n_train], width, ridge, seed)
    fixed = _rvfl_response(values[:n_train], len(values) - n_train, par0[:width], par0[width:], ridge)[n_train:]
    roll = []
    for i in range(n_train, len(values)):
        pari = par0 if i == n_train else _fit_grey_rvfl_mfo(values[:i], width, ridge, seed)
        roll.append(_rvfl_response(values[:i], 1, pari[:width], pari[width:], ridge)[-1])
    roll_arr = np.asarray(roll, dtype=float)
    return {
        "rolling": {**compute_metrics(target, roll_arr), "preds": roll_arr.tolist()},
        "fixed_origin": {**compute_metrics(target, fixed), "preds": fixed.tolist()},
    }


def run_grey_rvfl_baseline(
    series: np.ndarray,
    n_train: int,
    eval_seeds: tuple[int, ...],
    val_seeds: tuple[int, ...] = VAL_SEEDS,
    widths: tuple[int, ...] = (2, 4, 8),
    ridges: tuple[float, ...] = (1e-6, 1e-4, 1e-2),
) -> dict:
    """Select GreyRVFL (width, ridge) within training splits and evaluate across paired random runs."""
    train = np.asarray(series[:n_train], dtype=float)
    best_score = float("inf")
    best_cfg = {"width": 4, "ridge": 1e-2}
    for width, ridge in itertools.product(widths, ridges):
        scores = []
        failed = False
        for offset in VAL_ORIGINS:
            n_sub = len(train) + offset
            sub_seq = train[: n_sub + VAL_HORIZON]
            for sd in val_seeds:
                try:
                    res = evaluate_grey_rvfl_single_seed(sub_seq, n_sub, width, ridge, sd)
                    scores.extend([res[p]["MAPE"] for p in PROTOCOLS])
                except FloatingPointError:
                    failed = True
                    break
            if failed:
                break
        if not failed and scores:
            mean_sc = float(np.mean(scores))
            if mean_sc < best_score:
                best_score = mean_sc
                best_cfg = {"width": width, "ridge": ridge}
    runs = [evaluate_grey_rvfl_single_seed(series, n_train, best_cfg["width"], best_cfg["ridge"], sd) for sd in eval_seeds]
    return {"locked_config": best_cfg, "runs": runs}

