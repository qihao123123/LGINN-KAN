"""Self-contained runnable pipeline demonstrating LGINN-KAN, baselines, ablations, and diagnostics.

No benchmark datasets are bundled in this repository. By default, this script generates a synthetic
positive small-sample trend-plus-inflection trajectory to verify every module end to end. Users can
also pass `--csv <path> --n-train <int>` to run on any custom univariate series.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from ablation_and_diagnostics import (
    compare_history_origins,
    run_matched_basis_controls,
    run_memory_and_constraint_ablations,
    run_paired_robustness_tests,
    run_shared_grey_branch_backbones,
    verify_conditional_intercept_recomputation,
    verify_unit_rescaling_invariance,
)
from baseline_models import (
    evaluate_deterministic_baseline,
    run_ginn_baseline,
    run_grey_rvfl_baseline,
    run_unconstrained_neural_baseline,
)
from core_model import (
    VAL_SEEDS,
    calibrate_stage_a_exponents,
    default_paired_seeds,
    run_lginn_kan_pipeline,
    select_stage_b_hyperparameters,
    summarize_multi_seed_runs,
)


def make_synthetic_small_sample_series(length: int = 30) -> tuple[np.ndarray, int]:
    """Generate a synthetic positive trajectory with smooth growth and local inflection."""
    t = np.arange(1, length + 1, dtype=float)
    series = 120.0 * (1.0 + 0.045 * t) ** 1.22 + 7.5 * np.sin(0.55 * t) - 12.0 * np.exp(-0.18 * (t - 19.0) ** 2)
    return series, length - 5


def load_user_csv(csv_path: Path, column: str | None = None) -> np.ndarray:
    """Load a positive univariate series from a single-column or named-column CSV file."""
    lines = [ln.strip() for ln in csv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    header = lines[0].split(",")
    try:
        float(header[0])
        start_idx, col_idx = 0, 0
    except ValueError:
        start_idx = 1
        col_idx = header.index(column) if column else len(header) - 1
    values = [float(row.split(",")[col_idx]) for row in lines[start_idx:]]
    return np.asarray(values, dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LGINN-KAN and comparative diagnostics.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional user CSV file containing a univariate series.")
    parser.add_argument("--column", type=str, default=None, help="Optional column name when --csv has a header.")
    parser.add_argument("--n-train", type=int, default=None, help="Training sample count (defaults to len - 5).")
    parser.add_argument("--num-runs", type=int, default=20, help="Number of paired random initializations.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke-check mode using reduced search grids.")
    args = parser.parse_args()

    if args.csv is not None:
        series = load_user_csv(args.csv, args.column)
        n_train = args.n_train if args.n_train is not None else len(series) - 5
    else:
        series, n_train = make_synthetic_small_sample_series(30)

    eval_seeds = default_paired_seeds(2 if args.quick else args.num_runs)
    val_seeds = VAL_SEEDS[:1] if args.quick else VAL_SEEDS

    print(f"Series length: {len(series)} (n_train={n_train}, horizon={len(series) - n_train}, runs={len(eval_seeds)})")

    if args.quick:
        alpha_star, beta_star = calibrate_stage_a_exponents(series[:n_train], alpha_grid=(0.4, 0.8), beta_grid=(0.4, 0.8))
        locked_cfg = select_stage_b_hyperparameters(
            series[:n_train], alpha_star, beta_star, val_seeds=val_seeds, lr_grid=(0.01,), wd_grid=(0.5,), xi_grid=(0.05, 0.16)
        )
        from core_model import default_kan_builder, fit_and_evaluate_network

        lginn_runs = [
            fit_and_evaluate_network(
                series, n_train, default_kan_builder, "kan", "log",
                lr=locked_cfg["lr"], wd=locked_cfg["wd"], xi=locked_cfg["xi"],
                seed=sd, alpha=alpha_star, beta=beta_star,
            )
            for sd in eval_seeds
        ]
    else:
        lginn_out = run_lginn_kan_pipeline(series, n_train, eval_seeds=eval_seeds, val_seeds=val_seeds)
        locked_cfg = lginn_out["locked_config"]
        lginn_runs = lginn_out["runs"]

    lginn_sum = summarize_multi_seed_runs(lginn_runs)
    print(
        f"[LGINN-KAN] locked={locked_cfg} | "
        f"Rolling MAPE={lginn_sum['rolling']['MAPE_mean']:.2f}% | "
        f"Fixed-origin MAPE={lginn_sum['fixed_origin']['MAPE_mean']:.2f}%"
    )

    for det_name in ("GM", "DGM", "FHGM", "NGBM", "Naive", "Drift"):
        det_res = evaluate_deterministic_baseline(series, n_train, det_name)
        print(
            f"[{det_name:5s}] Rolling MAPE={det_res['rolling']['MAPE']:.2f}% | "
            f"Fixed-origin MAPE={det_res['fixed_origin']['MAPE']:.2f}%"
        )

    kan_base = run_unconstrained_neural_baseline(series, n_train, "kan", eval_seeds, val_seeds=val_seeds)
    mlp_base = run_unconstrained_neural_baseline(series, n_train, "mlp", eval_seeds, val_seeds=val_seeds)
    ginn_base = run_ginn_baseline(series, n_train, eval_seeds, val_seeds=val_seeds)
    print(
        f"[KAN  ] Rolling MAPE={summarize_multi_seed_runs(kan_base['runs'])['rolling']['MAPE_mean']:.2f}% | "
        f"[MLP  ] Rolling MAPE={summarize_multi_seed_runs(mlp_base['runs'])['rolling']['MAPE_mean']:.2f}% | "
        f"[GINN ] Rolling MAPE={summarize_multi_seed_runs(ginn_base['runs'])['rolling']['MAPE_mean']:.2f}%"
    )

    if args.quick:
        rvfl_base = run_grey_rvfl_baseline(
            series, n_train, eval_seeds, val_seeds=val_seeds, widths=(4,), ridges=(1e-2,)
        )
    else:
        rvfl_base = run_grey_rvfl_baseline(series, n_train, eval_seeds, val_seeds=val_seeds)
    print(f"[GreyRVFL] Rolling MAPE={summarize_multi_seed_runs(rvfl_base['runs'])['rolling']['MAPE_mean']:.2f}%")

    basis_res = run_matched_basis_controls(series, n_train, locked_cfg, eval_seeds)
    backbones_res = run_shared_grey_branch_backbones(series, n_train, locked_cfg, eval_seeds)
    unit_check = verify_unit_rescaling_invariance(series, n_train, locked_cfg, eval_seeds)
    origin_check = compare_history_origins(series, n_train, locked_cfg, eval_seeds)
    clip_check = verify_conditional_intercept_recomputation()

    if not args.quick:
        _ = run_memory_and_constraint_ablations(series, n_train, locked_cfg, eval_seeds, val_seeds=val_seeds)
        _ = run_paired_robustness_tests(
            series, n_train, locked_cfg, kan_base["locked_config"], mlp_base["locked_config"], eval_seeds
        )

    print(
        "Basis controls (rolling MAPE): "
        + ", ".join(f"{k}={v['summary']['rolling']['MAPE_mean']:.2f}%" for k, v in basis_res.items())
    )
    print(
        "Shared-grey backbones (trainable params / rolling MAPE): "
        + ", ".join(
            f"{k}({v['trainable_params']}p)={v['summary']['rolling']['MAPE_mean']:.2f}%"
            for k, v in backbones_res.items()
        )
    )
    print(
        f"Unit-rescaling check: exponents_invariant={unit_check['stage_a_exponents_invariant']}, "
        f"max_MAPE_shift={unit_check['max_mape_shift_pp']:.2e} pp"
    )
    print(
        f"Origin check (full vs local rolling MAPE): "
        f"{origin_check['full']['rolling']['MAPE_mean']:.2f}% vs {origin_check['local']['rolling']['MAPE_mean']:.2f}% | "
        f"Conditional intercept optimal={clip_check['recomputed_is_optimal']}"
    )


if __name__ == "__main__":
    main()
