"""Zero-shot Time-MoE-50M foundation model evaluation under rolling and fixed-origin protocols."""
from __future__ import annotations

import numpy as np
import torch

from core_model.metrics_and_protocol import compute_metrics


def forecast_timemoe_zero_shot(model, history: np.ndarray, horizon: int) -> np.ndarray:
    """Generate zero-shot forecasts using history-only mean/std standardization."""
    x = torch.tensor(np.asarray(history, dtype=float), dtype=torch.float32)[None, :]
    mean = x.mean(-1, keepdim=True)
    std = x.std(-1, keepdim=True).clamp_min(1e-8)
    with torch.no_grad():
        out = model.generate((x - mean) / std, max_new_tokens=int(horizon), use_cache=False)
    pred = (out[:, -horizon:] * std + mean)[0].double().cpu().numpy()
    if not np.isfinite(pred).all():
        raise FloatingPointError("Non-finite Time-MoE forecast.")
    return pred


def evaluate_timemoe_dual_protocol(series: np.ndarray, n_train: int, model_name_or_path: str = "Maple728/TimeMoE-50M") -> dict:
    """Load Time-MoE-50M via HuggingFace Transformers and evaluate both protocols."""
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(1)
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        attn_implementation="eager",
        torch_dtype=torch.float32,
    ).eval()

    values = np.asarray(series, dtype=float)
    h = len(values) - n_train
    target = values[n_train:]
    fixed = forecast_timemoe_zero_shot(model, values[:n_train], h)
    rolling = np.array([forecast_timemoe_zero_shot(model, values[:i], 1)[0] for i in range(n_train, len(values))])
    return {
        "rolling": {**compute_metrics(target, rolling), "preds": rolling.tolist()},
        "fixed_origin": {**compute_metrics(target, fixed), "preds": fixed.tolist()},
    }
