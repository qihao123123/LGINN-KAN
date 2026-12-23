"""End-to-end reproduction script for Tables 5, 8, and 9 using the paper's Supplementary Material.

No benchmark datasets are bundled in this repository. Point `--supp-zip` to the companion
`Supplementary_Material.zip` archive (or `--supp-dir` to its extracted directory) to retrain
models from scratch or under their locked training-only configurations and verify pointwise
forecasts against the archived per-seed trajectories.
"""
from __future__ import annotations

import os

for _env_key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np

from baseline_models.grey_baselines import (
    evaluate_deterministic_baseline,
    forecast_analytical_grey,
    select_fhgm_order_within_training,
)
from baseline_models.neural_and_hybrid_baselines import (
    evaluate_grey_rvfl_single_seed,
    fit_and_evaluate_ginn,
    run_ginn_baseline,
    run_grey_rvfl_baseline,
    run_unconstrained_neural_baseline,
    standalone_backbone_builder,
)
from core_model.lginn_kan import (
    calibrate_stage_a_exponents,
    default_kan_builder,
    fit_and_evaluate_network,
    select_stage_b_hyperparameters,
)
from core_model.metrics_and_protocol import PROTOCOLS, VAL_SEEDS, compute_metrics, default_paired_seeds

ALL_MODELS: tuple[str, ...] = (
    "LGINN-KAN",
    "KAN",
    "GINN",
    "MLP",
    "GreyRVFL",
    "FHGM",
    "NGBM",
    "GM",
    "DGM",
    "Time-MoE",
    "Naive",
    "Drift",
)
STOCHASTIC_MODELS: frozenset[str] = frozenset(("LGINN-KAN", "KAN", "GINN", "MLP", "GreyRVFL"))


def _col_index(cell_ref: str) -> int:
    idx = 0
    for ch in cell_ref:
        if ch.isalpha():
            idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
        else:
            break
    return idx - 1


def _parse_xlsx_bytes(raw: bytes) -> list[dict[str, str]]:
    """Read the first worksheet of an .xlsx file using Python's standard library only."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(raw)) as wb_z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in wb_z.namelist():
            sst = ET.fromstring(wb_z.read("xl/sharedStrings.xml"))
            for si in sst.findall("s:si", ns):
                shared.append("".join(si.itertext()))
        sheet = ET.fromstring(wb_z.read("xl/worksheets/sheet1.xml"))
        rows_raw: list[list[str]] = []
        for row_el in sheet.findall(".//s:sheetData/s:row", ns):
            vals: dict[int, str] = {}
            max_c = -1
            for c_el in row_el.findall("s:c", ns):
                col = _col_index(c_el.attrib.get("r", ""))
                ctype = c_el.attrib.get("t", "")
                if ctype == "s":
                    v_el = c_el.find("s:v", ns)
                    text = shared[int(v_el.text)] if v_el is not None and v_el.text is not None else ""
                elif ctype == "inlineStr":
                    text = "".join(c_el.itertext())
                else:
                    v_el = c_el.find("s:v", ns)
                    text = v_el.text if v_el is not None and v_el.text is not None else ""
                vals[col] = text
                if col > max_c:
                    max_c = col
            if max_c >= 0:
                rows_raw.append([vals.get(i, "") for i in range(max_c + 1)])
    if not rows_raw:
        return []
    headers = rows_raw[0]
    return [{h: (r[i] if i < len(r) else "") for i, h in enumerate(headers)} for r in rows_raw[1:]]


def _read_supp_table(
    supp_zip: Path | None,
    supp_dir: Path | None,
    xlsx_name: str,
    csv_stem: str,
) -> list[dict[str, str]]:
    csv_rel = f"csv_data/{csv_stem}.csv"
    if supp_zip is not None:
        with zipfile.ZipFile(supp_zip) as zf:
            names = set(zf.namelist())
            if xlsx_name in names:
                return _parse_xlsx_bytes(zf.read(xlsx_name))
            if csv_rel in names:
                return list(csv.DictReader(io.StringIO(zf.read(csv_rel).decode("utf-8-sig"))))
            raise FileNotFoundError(f"Neither {xlsx_name} nor {csv_rel} found in {supp_zip}")
    if supp_dir is not None:
        if (supp_dir / xlsx_name).is_file():
            return _parse_xlsx_bytes((supp_dir / xlsx_name).read_bytes())
        if (supp_dir / csv_rel).is_file():
            return list(csv.DictReader(io.StringIO((supp_dir / csv_rel).read_text(encoding="utf-8-sig"))))
        raise FileNotFoundError(f"Neither {xlsx_name} nor {csv_rel} found in {supp_dir}")
    raise ValueError("Provide either --supp-zip or --supp-dir.")


def _extract_cfg(model: str, row: dict[str, str]) -> dict:
    if row.get("locked_config_json"):
        return json.loads(row["locked_config_json"])
    if model == "LGINN-KAN":
        return {
            "alpha": float(row["alpha"]),
            "beta": float(row["beta"]),
            "lr": float(row["lr"]),
            "wd": float(row["wd"]),
            "xi": float(row["xi"]),
        }
    if model in ("KAN", "MLP"):
        return {"lr": float(row["lr"]), "wd": float(row["wd"])}
    if model == "GINN":
        return {"lr": float(row["lr"]), "epochs": int(float(row["Updates"])), "xi": float(row["xi"])}
    if model == "GreyRVFL":
        return {"width": int(float(row["Width"])), "ridge": float(row["Ridge"])}
    if model == "FHGM":
        return {"order": float(row["Order (q*)"])}
    return {}


def load_supplementary_records(supp_zip: Path | None, supp_dir: Path | None) -> tuple[dict, dict, dict, dict]:
    """Load processed series, split indices, locked configurations, and reference forecasts."""
    series_rows = _read_supp_table(supp_zip, supp_dir, "Processed_Series.xlsx", "processed_series")
    split_list = _read_supp_table(supp_zip, supp_dir, "Split_Indices.xlsx", "split_indices")
    cfg_list = _read_supp_table(supp_zip, supp_dir, "Model_Configurations.xlsx", "model_configurations")
    forecast_rows = _read_supp_table(supp_zip, supp_dir, "Per_Seed_Forecasts.xlsx", "per_seed_forecasts")

    by_case: dict[str, list[tuple[int, float]]] = {}
    for row in series_rows:
        cid = row.get("Case") or row["case_id"]
        idx = int(float(row.get("Index") or row["time_index_1based"]))
        val = float(row.get("Value") or row["value"])
        by_case.setdefault(cid, []).append((idx, val))
    series_map = {cid: np.asarray([v for _, v in sorted(vals)], dtype=float) for cid, vals in by_case.items()}

    split_rows = {
        (r.get("Case") or r["case_id"]): int(float(r.get("Train (n)") or r["n_train"]))
        for r in split_list
    }

    cfg_rows = {}
    for r in cfg_list:
        cid = r.get("Case") or r["case_id"]
        model = r.get("Model") or r["model"]
        cfg_rows[(cid, model)] = _extract_cfg(model, r)

    ref_preds: dict[tuple[str, str, str, int], list[tuple[int, float]]] = {}
    for row in forecast_rows:
        cid = row.get("Case") or row["case_id"]
        model = row.get("Model") or row["model"]
        raw_proto = (row.get("Protocol") or row["protocol"]).strip().lower()
        proto = "rolling" if raw_proto.startswith("roll") else "fixed_origin"
        sd = int(float(row.get("Seed") or row["seed"]))
        step = int(float(row.get("Step") or row["step"]))
        fc = float(row.get("Forecast") or row["forecast"])
        ref_preds.setdefault((cid, model, proto, sd), []).append((step, fc))
    ref_map = {k: np.asarray([v for _, v in sorted(vals)], dtype=float) for k, vals in ref_preds.items()}
    return series_map, split_rows, cfg_rows, ref_map


def _run_model_locked(
    model: str,
    series: np.ndarray,
    n_train: int,
    cfg: dict,
    seeds: tuple[int, ...],
    timemoe_path: str,
) -> dict[int, dict]:
    """Evaluate a single model under a locked configuration and return per-seed results."""
    values = np.asarray(series, dtype=float)
    h = len(values) - n_train
    target = values[n_train:]

    if model == "LGINN-KAN":
        return {
            sd: fit_and_evaluate_network(
                values,
                n_train,
                default_kan_builder,
                "kan",
                "log",
                lr=float(cfg["lr"]),
                wd=float(cfg["wd"]),
                xi=float(cfg["xi"]),
                seed=sd,
                alpha=float(cfg["alpha"]),
                beta=float(cfg["beta"]),
                return_preds=True,
            )
            for sd in seeds
        }
    if model in ("KAN", "MLP"):
        bk = "kan" if model == "KAN" else "mlp"
        return {
            sd: fit_and_evaluate_network(
                values,
                n_train,
                standalone_backbone_builder,
                bk,
                "none",
                lr=float(cfg["lr"]),
                wd=float(cfg["wd"]),
                xi=0.0,
                seed=sd,
                return_preds=True,
            )
            for sd in seeds
        }
    if model == "GINN":
        return {sd: fit_and_evaluate_ginn(values, n_train, cfg, sd) for sd in seeds}
    if model == "GreyRVFL":
        return {
            sd: evaluate_grey_rvfl_single_seed(values, n_train, int(cfg["width"]), float(cfg["ridge"]), sd)
            for sd in seeds
        }
    if model == "FHGM":
        order = float(cfg["order"])
        fixed = forecast_analytical_grey(values[:n_train], "FHGM", h, order)
        rolling = np.array([forecast_analytical_grey(values[:i], "FHGM", 1, order)[0] for i in range(n_train, len(values))])
        return {
            0: {
                "rolling": {**compute_metrics(target, rolling), "preds": rolling.tolist()},
                "fixed_origin": {**compute_metrics(target, fixed), "preds": fixed.tolist()},
            }
        }
    if model in ("GM", "DGM", "NGBM", "Naive", "Drift"):
        return {0: evaluate_deterministic_baseline(values, n_train, model)}
    if model == "Time-MoE":
        from baseline_models.pretrained_timemoe import evaluate_timemoe_dual_protocol

        return {0: evaluate_timemoe_dual_protocol(values, n_train, model_name_or_path=timemoe_path)}
    raise ValueError(f"Unknown model: {model}")


def _select_config_from_scratch(model: str, train_series: np.ndarray) -> dict:
    """Re-run strictly training-only hyperparameter selection for the specified model."""
    if model == "LGINN-KAN":
        a_star, b_star = calibrate_stage_a_exponents(train_series)
        return select_stage_b_hyperparameters(train_series, a_star, b_star, val_seeds=VAL_SEEDS)
    if model in ("KAN", "MLP"):
        bk = "kan" if model == "KAN" else "mlp"
        out = run_unconstrained_neural_baseline(train_series, len(train_series), bk, eval_seeds=(), val_seeds=VAL_SEEDS)
        return out["locked_config"]
    if model == "GINN":
        out = run_ginn_baseline(train_series, len(train_series), eval_seeds=(), val_seeds=VAL_SEEDS)
        return out["locked_config"]
    if model == "GreyRVFL":
        out = run_grey_rvfl_baseline(train_series, len(train_series), eval_seeds=(), val_seeds=VAL_SEEDS)
        return out["locked_config"]
    if model == "FHGM":
        return {"order": select_fhgm_order_within_training(train_series)}
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Tables 5, 8, and 9 from Supplementary Material.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--supp-zip", type=Path, help="Path to Supplementary_Material.zip.")
    src.add_argument("--supp-dir", type=Path, help="Path to extracted Supplementary Material directory.")
    parser.add_argument(
        "--cases",
        nargs="+",
        default=None,
        help="Subset of case IDs to reproduce (e.g., A3 W1 W2). Defaults to all 17 case entries.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Subset of models to reproduce. Defaults to all 11 local models (add --include-timemoe for Time-MoE).",
    )
    parser.add_argument("--include-timemoe", action="store_true", help="Include zero-shot Time-MoE-50M evaluation.")
    parser.add_argument(
        "--timemoe-path",
        type=str,
        default="Maple728/TimeMoE-50M",
        help="HuggingFace model ID or local path for TimeMoE-50M.",
    )
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Re-run strictly training-only hyperparameter selection before 20-seed fitting.",
    )
    parser.add_argument(
        "--seed-limit",
        type=int,
        default=20,
        help="Number of paired seeds to run for stochastic models (default: all 20).",
    )
    parser.add_argument("--tol", type=float, default=1e-6, help="Maximum allowed pointwise forecast discrepancy.")
    args = parser.parse_args()

    series_map, split_rows, cfg_rows, ref_map = load_supplementary_records(args.supp_zip, args.supp_dir)
    target_cases = args.cases if args.cases is not None else list(split_rows.keys())
    if args.models is not None:
        target_models = args.models
    else:
        target_models = [m for m in ALL_MODELS if m != "Time-MoE" or args.include_timemoe]

    paired_seeds = default_paired_seeds(args.seed_limit)
    global_max_diff = 0.0
    total_points = 0
    config_mismatches = 0

    for cid in target_cases:
        if cid not in series_map:
            raise ValueError(f"Unknown case_id: {cid}")
        arr = series_map[cid]
        n_train = split_rows[cid]
        for model in target_models:
            ref_cfg = cfg_rows[(cid, model)]
            if args.from_scratch:
                cfg = _select_config_from_scratch(model, arr[:n_train])
                check_keys = [k for k in cfg if k in ref_cfg]
                matched = all(
                    abs(float(cfg[k]) - float(ref_cfg[k])) <= 1e-12
                    for k in check_keys
                )
                if not matched:
                    config_mismatches += 1
                    print(f"[WARN] {cid} {model} selected cfg={cfg} differs from archived cfg={ref_cfg}")
            else:
                cfg = ref_cfg

            run_seeds = paired_seeds if model in STOCHASTIC_MODELS else (0,)
            runs = _run_model_locked(model, arr, n_train, cfg, run_seeds, args.timemoe_path)

            case_max_diff = 0.0
            roll_mapes, fix_mapes = [], []
            for sd, res in runs.items():
                roll_mapes.append(res["rolling"]["MAPE"])
                fix_mapes.append(res["fixed_origin"]["MAPE"])
                for proto in PROTOCOLS:
                    got = np.asarray(res[proto]["preds"], dtype=float)
                    ref = ref_map[(cid, model, proto, sd)]
                    diff = float(np.max(np.abs(got - ref)))
                    case_max_diff = max(case_max_diff, diff)
                    total_points += len(got)

            global_max_diff = max(global_max_diff, case_max_diff)
            print(
                f"{cid:3s} | {model:9s} | seeds={len(run_seeds):2d} | "
                f"Roll MAPE={np.mean(roll_mapes):6.2f}% | Fixed MAPE={np.mean(fix_mapes):6.2f}% | "
                f"max_pointwise_diff={case_max_diff:.3e}"
            )
            if case_max_diff > args.tol:
                raise AssertionError(f"{cid} {model} max pointwise diff {case_max_diff} exceeds tol {args.tol}")

    if config_mismatches > 0:
        raise AssertionError(f"Detected {config_mismatches} training-only configuration mismatch(es).")
    print(f"PASS: verified {total_points} reproduced point forecasts (max abs diff = {global_max_diff:.3e} <= {args.tol:.1e}).")


if __name__ == "__main__":
    main()
