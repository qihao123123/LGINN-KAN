"""Controlled memory-operator ablations (Table 6) and matched 144-parameter basis controls (Section 4.2.2)."""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core_model.lginn_kan import (
    KANLinear,
    RMSLinearBaseKAN,
    closed_form_grey_validation_score,
    fit_and_evaluate_network,
)
from core_model.metrics_and_protocol import (
    VAL_SEEDS,
    EMA_RHO_GRID,
    FAGO_ORDER_GRID,
    PROTOCOLS,
    VAL_HORIZON,
    VAL_ORIGINS,
    XI_GRID,
    summarize_multi_seed_runs,
)

ABLATION_SPECS: dict[str, tuple[str, str]] = {
    "LGINN-KAN": ("kan", "log"),
    "Unconstrained_KAN": ("kan", "none"),
    "1-AGO": ("kan", "1ago"),
    "Fractional-AGO": ("kan", "fago"),
    "Exponential_memory": ("kan", "ema"),
    "Difference_penalty": ("kan", "delta"),
}


class TanhBoundedKAN(nn.Module):
    """Matched 144-parameter [2, 8, 1] KAN using tanh-bounded B-splines or Chebyshev polynomials [T0..T3]."""

    def __init__(self, cheb: bool = False) -> None:
        super().__init__()
        self.cheb = cheb
        if cheb:
            self.l0_base = nn.Parameter(torch.Tensor(8, 2))
            self.l0_sp = nn.Parameter(torch.Tensor(8, 2, 4))
            self.l0_sc = nn.Parameter(torch.Tensor(8, 2))
            self.l1_base = nn.Parameter(torch.Tensor(1, 8))
            self.l1_sp = nn.Parameter(torch.Tensor(1, 8, 4))
            self.l1_sc = nn.Parameter(torch.Tensor(1, 8))
            for param in (self.l0_base, self.l0_sc, self.l1_base, self.l1_sc):
                nn.init.kaiming_uniform_(param, a=math.sqrt(5))
            nn.init.normal_(self.l0_sp, std=0.05)
            nn.init.normal_(self.l1_sp, std=0.05)
        else:
            self.l0 = KANLinear(2, 8, grid_size=3, spline_order=1, grid_range=(-1.0, 1.0), use_bias=False, clamp_spline=True)
            self.l1 = KANLinear(8, 1, grid_size=3, spline_order=1, grid_range=(-1.0, 1.0), use_bias=False, clamp_spline=True)

    @staticmethod
    def chebyshev_basis(u: torch.Tensor) -> torch.Tensor:
        t0 = torch.ones_like(u)
        t1 = u
        t2 = 2.0 * u * u - 1.0
        t3 = (4.0 * u * u - 3.0) * u
        return torch.stack((t0, t1, t2, t3), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.cheb:
            h = self.l0(torch.tanh(x))
            return self.l1(torch.tanh(h))
        u0 = torch.tanh(x)
        b0 = self.chebyshev_basis(u0)
        w0 = (self.l0_sp * self.l0_sc.unsqueeze(-1)).view(8, -1)
        h = F.linear(u0, self.l0_base) + F.linear(b0.view(x.size(0), -1), w0)
        u1 = torch.tanh(h)
        b1 = self.chebyshev_basis(u1)
        w1 = (self.l1_sp * self.l1_sc.unsqueeze(-1)).view(1, -1)
        return F.linear(u1, self.l1_base) + F.linear(b1.view(x.size(0), -1), w1)


def basis_control_builder(backbone_kind: str, l0_grid_range: tuple[float, float]) -> nn.Module:
    """Construct matched 144-parameter basis control networks."""
    if backbone_kind == "kan":
        return RMSLinearBaseKAN(l0_grid_range)
    if backbone_kind == "tanh_bspline":
        return TanhBoundedKAN(cheb=False)
    if backbone_kind == "tanh_cheb":
        return TanhBoundedKAN(cheb=True)
    raise ValueError(f"Unsupported basis control kind: {backbone_kind}")


def calibrate_alternative_memory_operator(train_series: np.ndarray, constraint: str) -> tuple[float, float, float]:
    """Calibrate fractional order beta (FAGO) or exponential factor rho (EMA) strictly within training data."""
    train = np.asarray(train_series, dtype=float)
    if constraint == "1ago":
        return (1.0, 1.0, 1.0)
    if constraint == "fago":
        candidates = [(1.0, beta, 1.0) for beta in FAGO_ORDER_GRID]
        fallback = (1.0, 0.6, 1.0)
    elif constraint == "ema":
        candidates = [(1.0, 1.0, rho) for rho in EMA_RHO_GRID]
        fallback = (1.0, 1.0, 0.90)
    else:
        return (0.5, 0.8, 0.90)

    best_score = float("inf")
    best_params = fallback
    for alpha, beta, rho in candidates:
        fold_scores = []
        for offset in VAL_ORIGINS:
            n_sub = len(train) + offset
            sc = closed_form_grey_validation_score(
                train[:n_sub], train[n_sub : n_sub + VAL_HORIZON], constraint, alpha, beta, rho
            )
            if sc is None:
                fold_scores = []
                break
            fold_scores.append(sc)
        if fold_scores:
            mean_sc = float(np.mean(fold_scores))
            if mean_sc < best_score:
                best_score = mean_sc
                best_params = (alpha, beta, rho)
    return best_params


def select_ablation_xi_within_training(
    train_series: np.ndarray,
    constraint: str,
    base_cfg: dict[str, float],
    alpha: float,
    beta: float,
    rho: float,
    val_seeds: tuple[int, ...] = VAL_SEEDS,
    xi_grid: tuple[float, ...] = XI_GRID,
) -> float:
    """Select constraint weight xi* for each non-zero ablation variant on within-training splits."""
    if constraint == "none":
        return 0.0
    train = np.asarray(train_series, dtype=float)
    best_score = float("inf")
    best_xi = xi_grid[0]
    for xi in xi_grid:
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
                        basis_control_builder,
                        "kan",
                        constraint,
                        lr=base_cfg["lr"],
                        wd=base_cfg["wd"],
                        xi=xi,
                        seed=sd,
                        alpha=alpha,
                        beta=beta,
                        rho=rho,
                        return_preds=False,
                    )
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
                best_xi = xi
    return best_xi


def run_memory_and_constraint_ablations(
    series: np.ndarray,
    n_train: int,
    locked_lginn_cfg: dict[str, float],
    eval_seeds: tuple[int, ...],
    val_seeds: tuple[int, ...] = VAL_SEEDS,
) -> dict[str, dict]:
    """Run all six controlled Table 6 variants on the fixed 144-parameter KAN backbone."""
    train = np.asarray(series[:n_train], dtype=float)
    results: dict[str, dict] = {}
    for variant_name, (bb_kind, constraint) in ABLATION_SPECS.items():
        if constraint == "log":
            alpha, beta, rho = locked_lginn_cfg["alpha"], locked_lginn_cfg["beta"], 1.0
            xi_star = locked_lginn_cfg["xi"]
        elif constraint == "none":
            alpha, beta, rho = locked_lginn_cfg["alpha"], locked_lginn_cfg["beta"], 1.0
            xi_star = 0.0
        else:
            alpha, beta, rho = calibrate_alternative_memory_operator(train, constraint)
            xi_star = select_ablation_xi_within_training(
                train, constraint, locked_lginn_cfg, alpha, beta, rho, val_seeds=val_seeds
            )
        runs = [
            fit_and_evaluate_network(
                series,
                n_train,
                basis_control_builder,
                bb_kind,
                constraint,
                lr=locked_lginn_cfg["lr"],
                wd=locked_lginn_cfg["wd"],
                xi=xi_star,
                seed=sd,
                alpha=alpha,
                beta=beta,
                rho=rho,
            )
            for sd in eval_seeds
        ]
        results[variant_name] = {
            "config": {"alpha": alpha, "beta": beta, "rho": rho, "xi": xi_star},
            "summary": summarize_multi_seed_runs(runs),
            "runs": runs,
        }
    return results


def run_matched_basis_controls(
    series: np.ndarray,
    n_train: int,
    locked_lginn_cfg: dict[str, float],
    eval_seeds: tuple[int, ...],
) -> dict[str, dict]:
    """Compare clamped B-spline KAN, tanh-bounded B-spline KAN, and Chebyshev polynomial KAN (144 params each)."""
    basis_variants = {
        "Clamped_BSpline_LinearBase": "kan",
        "Tanh_Bounded_BSpline": "tanh_bspline",
        "Tanh_Bounded_Chebyshev": "tanh_cheb",
    }
    results: dict[str, dict] = {}
    for label, bb_kind in basis_variants.items():
        runs = [
            fit_and_evaluate_network(
                series,
                n_train,
                basis_control_builder,
                bb_kind,
                "log",
                lr=locked_lginn_cfg["lr"],
                wd=locked_lginn_cfg["wd"],
                xi=locked_lginn_cfg["xi"],
                seed=sd,
                alpha=locked_lginn_cfg["alpha"],
                beta=locked_lginn_cfg["beta"],
            )
            for sd in eval_seeds
        ]
        results[label] = {
            "trainable_params": runs[0]["trainable_params"],
            "summary": summarize_multi_seed_runs(runs),
            "runs": runs,
        }
    return results
