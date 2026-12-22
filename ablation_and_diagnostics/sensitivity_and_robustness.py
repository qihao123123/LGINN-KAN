"""Parameter sensitivity, paired robustness tests, and implementation diagnostics (Sections 4.2.1-4.3.1)."""
from __future__ import annotations

import itertools
import numpy as np

from ablation_and_diagnostics.backbone_replacements import build_shared_grey_backbone
from core_model.lginn_kan import (
    calibrate_stage_a_exponents,
    default_kan_builder,
    estimate_clipped_grey_parameters,
    fit_and_evaluate_network,
    memory_operator_matrix,
)
from core_model.metrics_and_protocol import PROTOCOLS, XI_GRID, compute_metrics, summarize_multi_seed_runs

SENSITIVITY_ALPHAS: tuple[float, ...] = (0.3, 0.4, 0.6, 0.8, 1.0)
SENSITIVITY_BETAS: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0)
RETENTION_RATIOS: tuple[float, ...] = (0.6, 0.8, 1.0)
NOISE_RMS_LEVELS: tuple[float, ...] = (0.01, 0.03, 0.05)


def run_parameter_sensitivity_sweeps(
    series: np.ndarray,
    n_train: int,
    locked_cfg: dict[str, float],
    eval_seeds: tuple[int, ...],
    alpha_vals: tuple[float, ...] = SENSITIVITY_ALPHAS,
    beta_vals: tuple[float, ...] = SENSITIVITY_BETAS,
    xi_vals: tuple[float, ...] = (0.0, *XI_GRID),
    horizon_spans: tuple[int, ...] = (3, 4, 5),
) -> dict:
    """Post hoc sensitivity sweeps across the 5x5 (alpha, beta) grid, grey weight xi, and horizon span q."""
    exponent_grid: list[dict] = []
    for alpha, beta in itertools.product(alpha_vals, beta_vals):
        runs = [
            fit_and_evaluate_network(
                series,
                n_train,
                default_kan_builder,
                "kan",
                "log",
                lr=locked_cfg["lr"],
                wd=locked_cfg["wd"],
                xi=locked_cfg["xi"],
                seed=sd,
                alpha=alpha,
                beta=beta,
            )
            for sd in eval_seeds
        ]
        summ = summarize_multi_seed_runs(runs)
        exponent_grid.append({
            "alpha": alpha,
            "beta": beta,
            "rolling_MAPE": summ["rolling"]["MAPE_mean"],
            "fixed_origin_MAPE": summ["fixed_origin"]["MAPE_mean"],
        })

    xi_curve: list[dict] = []
    for xi in xi_vals:
        constraint = "none" if xi == 0.0 else "log"
        runs = [
            fit_and_evaluate_network(
                series,
                n_train,
                default_kan_builder,
                "kan",
                constraint,
                lr=locked_cfg["lr"],
                wd=locked_cfg["wd"],
                xi=xi,
                seed=sd,
                alpha=locked_cfg["alpha"],
                beta=locked_cfg["beta"],
            )
            for sd in eval_seeds
        ]
        summ = summarize_multi_seed_runs(runs)
        xi_curve.append({
            "xi": xi,
            "rolling_MAPE": summ["rolling"]["MAPE_mean"],
            "rolling_SD": summ["rolling"]["MAPE_sd"],
            "fixed_origin_MAPE": summ["fixed_origin"]["MAPE_mean"],
            "fixed_origin_SD": summ["fixed_origin"]["MAPE_sd"],
        })

    base_runs = [
        fit_and_evaluate_network(
            series,
            n_train,
            default_kan_builder,
            "kan",
            "log",
            lr=locked_cfg["lr"],
            wd=locked_cfg["wd"],
            xi=locked_cfg["xi"],
            seed=sd,
            alpha=locked_cfg["alpha"],
            beta=locked_cfg["beta"],
            return_preds=True,
        )
        for sd in eval_seeds
    ]
    actual_test = np.asarray(series[n_train:], dtype=float)
    span_curve: list[dict] = []
    for q in horizon_spans:
        if q <= len(actual_test):
            q_mapes = [
                compute_metrics(actual_test[:q], np.asarray(r["rolling"]["preds"][:q], dtype=float))["MAPE"]
                for r in base_runs
            ]
            span_curve.append({
                "q": q,
                "rolling_MAPE": float(np.mean(q_mapes)),
                "rolling_SD": float(np.std(q_mapes, ddof=1)) if len(q_mapes) > 1 else 0.0,
            })

    return {"alpha_beta_grid": exponent_grid, "xi_sweep": xi_curve, "horizon_span_sweep": span_curve}


def run_paired_robustness_tests(
    series: np.ndarray,
    n_train: int,
    lginn_cfg: dict[str, float],
    kan_cfg: dict[str, float],
    mlp_cfg: dict[str, float],
    eval_seeds: tuple[int, ...],
) -> dict[str, dict]:
    """Paired history-truncation (60%, 80%, 100%) and RMS Gaussian noise (1%, 3%, 5%) robustness tests."""
    full_arr = np.asarray(series, dtype=float)
    model_specs = {
        "LGINN-KAN": ("kan", "log", lginn_cfg),
        "KAN": ("kan", "none", {**kan_cfg, "alpha": 1.0, "beta": 1.0, "xi": 0.0}),
        "AGO-MLP": ("mlp", "1ago", {**mlp_cfg, "alpha": 1.0, "beta": 1.0, "xi": mlp_cfg.get("xi", lginn_cfg["xi"])}),
    }
    out: dict[str, dict] = {"retention": {}, "noise": {}}

    for ratio in RETENTION_RATIOS:
        keep = int(np.ceil(ratio * n_train))
        sub_series = full_arr[n_train - keep :]
        cond_key = f"retain_{int(round(ratio * 100))}pct"
        out["retention"][cond_key] = {}
        for m_name, (bb, constraint, cfg) in model_specs.items():
            runs = [
                fit_and_evaluate_network(
                    sub_series,
                    keep,
                    build_shared_grey_backbone,
                    bb,
                    constraint,
                    lr=cfg["lr"],
                    wd=cfg["wd"],
                    xi=cfg["xi"],
                    seed=sd,
                    alpha=cfg["alpha"],
                    beta=cfg["beta"],
                )
                for sd in eval_seeds
            ]
            out["retention"][cond_key][m_name] = summarize_multi_seed_runs(runs)

    train_rms = float(np.sqrt(np.mean(full_arr[:n_train] ** 2)))
    for frac in NOISE_RMS_LEVELS:
        cond_key = f"noise_{int(round(frac * 100))}pct"
        out["noise"][cond_key] = {}
        for m_name, (bb, constraint, cfg) in model_specs.items():
            runs = []
            for sd in eval_seeds:
                rng = np.random.default_rng(100000 + sd)
                perturbed = full_arr.copy()
                perturbed[:n_train] += rng.normal(0.0, frac * train_rms, size=n_train)
                runs.append(
                    fit_and_evaluate_network(
                        perturbed,
                        n_train,
                        build_shared_grey_backbone,
                        bb,
                        constraint,
                        lr=cfg["lr"],
                        wd=cfg["wd"],
                        xi=cfg["xi"],
                        seed=sd,
                        alpha=cfg["alpha"],
                        beta=cfg["beta"],
                    )
                )
            out["noise"][cond_key][m_name] = summarize_multi_seed_runs(runs)

    return out


def verify_unit_rescaling_invariance(
    series: np.ndarray,
    n_train: int,
    locked_cfg: dict[str, float],
    eval_seeds: tuple[int, ...],
    scales: tuple[float, float] = (1e-3, 1e3),
) -> dict:
    """Verify finite-precision positive-rescaling equivariance/invariance (RMS floor inactive) under 10^-3 and 10^3."""
    base_ab = calibrate_stage_a_exponents(series[:n_train])
    base_runs = [
        fit_and_evaluate_network(
            series,
            n_train,
            default_kan_builder,
            "kan",
            "log",
            lr=locked_cfg["lr"],
            wd=locked_cfg["wd"],
            xi=locked_cfg["xi"],
            seed=sd,
            alpha=locked_cfg["alpha"],
            beta=locked_cfg["beta"],
            unit_scale=1.0,
            return_preds=True,
        )
        for sd in eval_seeds
    ]

    max_norm_pred_diff = 0.0
    max_mape_shift_pp = 0.0
    count_exceed_1e4 = 0
    exponent_invariant = True

    for unit in scales:
        scaled_ab = calibrate_stage_a_exponents(np.asarray(series[:n_train], dtype=float) * unit)
        exponent_invariant = exponent_invariant and (scaled_ab == base_ab)
        for idx, sd in enumerate(eval_seeds):
            res = fit_and_evaluate_network(
                series,
                n_train,
                default_kan_builder,
                "kan",
                "log",
                lr=locked_cfg["lr"],
                wd=locked_cfg["wd"],
                xi=locked_cfg["xi"],
                seed=sd,
                alpha=locked_cfg["alpha"],
                beta=locked_cfg["beta"],
                unit_scale=unit,
                return_preds=True,
            )
            denom = max(float(np.sqrt(np.mean(np.asarray(series[:n_train], dtype=float) ** 2))), 1e-8)
            for proto in PROTOCOLS:
                p0 = np.asarray(base_runs[idx][proto]["preds"], dtype=float)
                p1 = np.asarray(res[proto]["preds"], dtype=float)
                norm_diffs = np.abs(p1 - p0) / denom
                max_norm_pred_diff = max(max_norm_pred_diff, float(np.max(norm_diffs)))
                count_exceed_1e4 += int(np.sum(norm_diffs > 1e-4))
                max_mape_shift_pp = max(max_mape_shift_pp, abs(res[proto]["MAPE"] - base_runs[idx][proto]["MAPE"]))

    return {
        "stage_a_exponents_invariant": exponent_invariant,
        "max_normalized_pred_discrepancy": max_norm_pred_diff,
        "discrepancies_above_1e4": count_exceed_1e4,
        "max_mape_shift_pp": max_mape_shift_pp,
    }


def compare_history_origins(
    series: np.ndarray,
    n_train: int,
    locked_cfg: dict[str, float],
    eval_seeds: tuple[int, ...],
) -> dict[str, dict]:
    """Compare full-history anchoring ('full') against local state restart ('local') and local refit ('local_refit')."""
    results: dict[str, dict] = {}
    for origin_mode in ("full", "local", "local_refit"):
        runs = [
            fit_and_evaluate_network(
                series,
                n_train,
                default_kan_builder,
                "kan",
                "log",
                lr=locked_cfg["lr"],
                wd=locked_cfg["wd"],
                xi=locked_cfg["xi"],
                seed=sd,
                alpha=locked_cfg["alpha"],
                beta=locked_cfg["beta"],
                origin_mode=origin_mode,
            )
            for sd in eval_seeds
        ]
        results[origin_mode] = summarize_multi_seed_runs(runs)
    return results


def verify_conditional_intercept_recomputation(
    alpha: float = 0.5,
    beta: float = 0.8,
) -> dict[str, float | bool]:
    """Check slope clipping [-5, 5] and conditional least-squares optimality of b_hat = x_bar + a_hat * z_bar."""
    t = np.arange(1, 25, dtype=float)
    nearly_flat_spike = np.ones_like(t) * 10.0
    nearly_flat_spike[-1] = 28.0
    scale = float(np.sqrt(np.mean(nearly_flat_spike ** 2)))
    x_sc = nearly_flat_spike / scale
    H_tr, _ = memory_operator_matrix(len(x_sc), "log", alpha, beta)
    a_hat, b_hat, a_ls, was_clipped = estimate_clipped_grey_parameters(x_sc, H_tr)

    state = H_tr @ x_sc
    z = 0.5 * (state[1:] + state[:-1])
    b_ls_unadjusted = float(np.mean(x_sc[1:]) + a_ls * np.mean(z))
    mse_recomputed = float(np.mean((x_sc[1:] + a_hat * z - b_hat) ** 2))
    mse_unadjusted = float(np.mean((x_sc[1:] + a_hat * z - b_ls_unadjusted) ** 2))
    return {
        "a_ls_unclipped": a_ls,
        "a_hat_clipped": a_hat,
        "was_clipped": was_clipped,
        "conditional_mse_recomputed": mse_recomputed,
        "conditional_mse_unadjusted": mse_unadjusted,
        "recomputed_is_optimal": bool(mse_recomputed <= mse_unadjusted + 1e-12),
    }


def compare_calendar_gap_treatments(
    contiguous_series: np.ndarray,
    n_contiguous: int,
    augmented_series: np.ndarray,
    n_augmented: int,
    augmented_calendar_years: tuple[int, ...],
    locked_cfg: dict[str, float],
    eval_seeds: tuple[int, ...],
) -> dict[str, dict]:
    """Compare contiguous post-gap fit vs augmented consecutive-index fit vs elapsed calendar-year kernel fit."""
    years = augmented_calendar_years[:n_augmented]
    elapsed_times = tuple(float(y - years[0] + 1) for y in years)
    specs = {
        "contiguous_fit": (contiguous_series, n_contiguous, None),
        "augmented_consecutive_index": (augmented_series, n_augmented, None),
        "augmented_elapsed_calendar_years": (augmented_series, n_augmented, elapsed_times),
    }
    out: dict[str, dict] = {}
    for label, (seq, n_tr, c_times) in specs.items():
        runs = [
            fit_and_evaluate_network(
                seq,
                n_tr,
                default_kan_builder,
                "kan",
                "log",
                lr=locked_cfg["lr"],
                wd=locked_cfg["wd"],
                xi=locked_cfg["xi"],
                seed=sd,
                alpha=locked_cfg["alpha"],
                beta=locked_cfg["beta"],
                custom_times=c_times,
            )
            for sd in eval_seeds
        ]
        out[label] = summarize_multi_seed_runs(runs)
    return out


def compute_leave_one_case_out_ranks(case_mape_matrix: dict[str, dict[str, float]]) -> list[dict]:
    """Compute leave-one-case-out average ranks from unrounded per-case MAPE dictionaries."""
    cases = list(case_mape_matrix.keys())
    models = list(next(iter(case_mape_matrix.values())).keys())
    from scipy.stats import rankdata

    per_case_ranks: dict[str, dict[str, float]] = {}
    for cid in cases:
        vals = case_mape_matrix[cid]
        arr = np.asarray([vals[m] for m in models], dtype=float)
        ranks = rankdata(arr, method="average")
        per_case_ranks[cid] = {m: float(r) for m, r in zip(models, ranks)}

    loco_summary: list[dict] = []
    for omitted in cases:
        kept = [c for c in cases if c != omitted]
        mean_ranks = {m: float(np.mean([per_case_ranks[c][m] for c in kept])) for m in models}
        leader = min(models, key=lambda m: mean_ranks[m])
        loco_summary.append({
            "omitted_case": omitted,
            "leader": leader,
            "mean_ranks": mean_ranks,
        })
    return loco_summary
