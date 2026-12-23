# LGINN-KAN: Log-Kernel Grey-Informed Kolmogorov-Arnold Network

Reference Python implementation for the manuscript:

> **A log-kernel grey-informed KAN model for small-sample forecasting and its application**  
> *Applied Mathematical Modelling*

This repository provides all model, baseline, ablation, backbone-comparison, sensitivity, robustness, and diagnostic code used in the study, organized into modular subpackages. Processed series, split indices, selected configurations, and per-seed forecasts for Tables 5, 8, and 9 are distributed separately in `Supplementary_Material.zip`. This code repository contains no benchmark datasets.

---

## Manuscript–Code–Supplement Mapping

| Manuscript Section / Table | Code Entry Point | Companion Data / Verification |
| :--- | :--- | :--- |
| Section 3 (Log-kernel memory, clamped B-spline KAN, RMS joint loss, two-stage protocol) | `core_model/lginn_kan.py`, `core_model/metrics_and_protocol.py` | Self-contained (`run_demo.py`) |
| Tables 5, 8, and 9 (10 cross-domain, 2 meteorological, 5 provincial electricity series; 12 models) | `reproduce_tables.py`, `baseline_models/*.py` | `Supplementary_Material.zip` (`Processed_Series.xlsx`, `Split_Indices.xlsx`, `Model_Configurations.xlsx`, `Per_Seed_Forecasts.xlsx`) |
| Table 6 (Memory-operator, grey-constraint, and matched 144-parameter basis ablations) | `ablation_and_diagnostics/memory_and_basis_ablations.py` | Runnable via `run_demo.py` or custom CSV series |
| Table 10 (Shared grey-branch neural backbones: KAN, MLP, ELM, GRU, LSTM, RBF) | `ablation_and_diagnostics/backbone_replacements.py` | Runnable via `run_demo.py` or custom CSV series |
| Section 4.2.3 & Diagnostics (5x5 (alpha, beta) grid, xi & horizon sweeps, retention/noise robustness, 10^-3 & 10^3 unit rescaling, origin/calendar checks, LOCO) | `ablation_and_diagnostics/sensitivity_and_robustness.py` | Runnable via `run_demo.py` or custom CSV series |

---

## Repository Structure

```text
LGINN-KAN/
├── core_model/                         # Proposed LGINN-KAN model & training-only protocol
│   ├── __init__.py
│   ├── lginn_kan.py                    # Clamped B-spline KAN [2,8,1], log-kernel memory matrix,
│   │                                   # [-5, 5] clipped LS fit with conditional intercept,
│   │                                   # H_c=3 collocation, RMS-normalized L2 joint loss,
│   │                                   # selective AdamW, and two-stage hyperparameter selection
│   └── metrics_and_protocol.py         # MAPE/MAE/RMSE/sMAPE metrics, paired RNG control, and grids
│
├── baseline_models/                    # All 11 competing models from the main comparisons
│   ├── __init__.py
│   ├── grey_baselines.py               # GM(1,1), DGM(1,1), training-selected FHGM(1,1),
│   │                                   # fixed-origin NGBM-Physics-NLS, Naive, and Drift
│   ├── neural_and_hybrid_baselines.py  # Unconstrained KAN, unconstrained MLP, original GINN,
│   │                                   # and evolutionary MFO-tuned GreyRVFL
│   └── pretrained_timemoe.py           # Zero-shot dual-protocol interface for Time-MoE
│
├── ablation_and_diagnostics/           # Controlled ablations, backbones, sensitivity & checks
│   ├── __init__.py
│   ├── memory_and_basis_ablations.py   # Table 6 memory-operator & grey-constraint ablations
│   │                                   # and matched 144-parameter Chebyshev/B-spline controls
│   ├── backbone_replacements.py        # Table 10 shared grey-branch neural backbones
│   │                                   # (KAN, MLP, ELM, GRU, LSTM, RBF)
│   └── sensitivity_and_robustness.py   # 5x5 (alpha, beta) grid, xi & horizon sweeps, paired
│                                       # retention/noise robustness, 10^-3 & 10^3 unit-rescaling
│                                       # invariance, history-origin & calendar-gap checks, and LOCO
│
├── run_demo.py                         # Self-contained demo on synthetic or custom CSV series
├── reproduce_tables.py                 # End-to-end reproduction of Tables 5, 8, and 9 from Supplementary Material
├── requirements.txt                    # Python package dependencies
├── LICENSE                             # MIT License
└── README.md
```

---

## Installation

Python 3.10+ with PyTorch, NumPy, and SciPy is required:

```bash
pip install -r requirements.txt
```

*(Optional)* Evaluating the pretrained `Time-MoE` zero-shot baseline in `baseline_models/pretrained_timemoe.py` requires `transformers>=4.40.0` and model weights (`Maple728/TimeMoE-50M`).

---

## Reproduction settings

The full demo uses training-only validation seeds `(17, 42)` and paired evaluation seeds
`(17, 42, 101, 102, 103, 104, 105, 201, 202, 203, 204, 205, 301, 302, 303, 304, 305, 2026, 2027, 2028)`.
Shorter runs take the corresponding prefix. Additional runs continue from 2029 in unit steps.
The quick check uses the first validation seed and a reduced search grid.
GreyRVFL searches widths `(2, 4, 8)` and ridge penalties `(1e-6, 1e-4, 1e-2)`.
The exponential-memory ablation uses `(0.30, 0.50, 0.70, 0.85, 0.95)`.

## Quick Start

### 1. Run End-to-End Verification on a Synthetic Small-Sample Series

```bash
# Fast smoke verification across core model, baselines, basis controls, backbones, and invariance checks
python run_demo.py --quick

# Full two-stage training-only selection and 20 paired random initializations
python run_demo.py --num-runs 20
```

### 2. Reproduce Tables 5, 8, and 9 Using the Paper's Supplementary Material

Download the companion `Supplementary_Material.zip` provided with the article and run `reproduce_tables.py` directly against the archive (or its extracted folder) to retrain the models and verify pointwise forecasts:

```bash
# Fast end-to-end verification on representative cases (e.g., A3 and W2) under locked configurations
python reproduce_tables.py --supp-zip path/to/Supplementary_Material.zip --cases A3 W2

# Full from-scratch training-only hyperparameter selection + 20-seed fitting and verification
python reproduce_tables.py --supp-zip path/to/Supplementary_Material.zip --cases W2 --models LGINN-KAN KAN MLP FHGM --from-scratch

# Reproduce all 17 case entries across all 11 local models (add --include-timemoe if TimeMoE-50M is installed)
python reproduce_tables.py --supp-zip path/to/Supplementary_Material.zip
```

### 3. Run on Any Custom Positive Univariate Series (`.csv`)

Prepare a CSV file containing a positive univariate sequence and specify the training length `--n-train`:

```bash
python run_demo.py --csv path/to/your_series.csv --n-train 25 --num-runs 20
```

### 4. Python API Example

```python
import numpy as np
from core_model import default_paired_seeds, run_lginn_kan_pipeline, summarize_multi_seed_runs

# Positive univariate series: first 25 observations for training, last 5 for testing
t = np.arange(1, 31, dtype=float)
series = 100.0 * (1.0 + 0.05 * t) ** 1.2 + 5.0 * np.sin(0.5 * t)

result = run_lginn_kan_pipeline(series, n_train=25, eval_seeds=default_paired_seeds(20))
summary = summarize_multi_seed_runs(result["runs"])

print("Locked training-only hyperparameters:", result["locked_config"])
print("Rolling one-step MAPE (%):", summary["rolling"]["MAPE_mean"])
print("Fixed-origin multi-step MAPE (%):", summary["fixed_origin"]["MAPE_mean"])
```

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{qi2026lginnkan,
  title   = {A log-kernel grey-informed KAN model for small-sample forecasting and its application},
  author  = {Qi, Hao and He, Fangli and Chen, Xiaochao and Zeng, Xiangyan and Jiang, Jianming},
  journal = {Applied Mathematical Modelling},
  year    = {2026}
}
```

## License & Contact

This repository is released under the MIT License (see `LICENSE`). For questions regarding the implementation or reproduction, please open an issue in this repository or contact the corresponding author listed in the article.
