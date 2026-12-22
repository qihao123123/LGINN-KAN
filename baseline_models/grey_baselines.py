"""Classical, fractional, and physics-preserving nonlinear grey baseline models (GM, DGM, FHGM, NGBM)."""
from __future__ import annotations

import warnings
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares

from core_model.metrics_and_protocol import VAL_HORIZON, VAL_ORIGINS, compute_metrics


def forecast_analytical_grey(history: np.ndarray, kind: str = "GM", horizon: int = 1, order: float = 1.0) -> np.ndarray:
    """Closed-form grey forecasting for GM(1,1), DGM(1,1), and fractional-order FHGM."""
    raw = np.asarray(history, dtype=float)
    scale = float(np.mean(np.abs(raw)))
    x = raw / scale
    n = len(x)
    if kind == "DGM":
        s = np.cumsum(x)
        u, v = np.linalg.lstsq(np.column_stack([s[:-1], np.ones(n - 1)]), s[1:], rcond=None)[0]
        pred = [s[0]]
        for _ in range(n + horizon - 1):
            pred.append(u * pred[-1] + v)
        return np.diff(pred)[-horizon:] * scale

    weights = np.ones(n + horizon) if kind == "GM" else np.diff(np.arange(n + horizon + 1, dtype=float) ** order)
    s = np.cumsum(x * weights[:n])
    z = 0.5 * (s[1:] + s[:-1])
    a, b = np.linalg.lstsq(np.column_stack([-z, np.ones(n - 1)]), np.diff(s), rcond=None)[0]
    t = np.arange(n + horizon, dtype=float)
    generated = s[0] + b * t if abs(a) < 1e-12 else s[0] * np.exp(-a * t) - b * np.expm1(-a * t) / a
    pred = np.diff(generated) / weights[1:]
    out = pred[-horizon:] * scale
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite grey response.")
    return out


def select_fhgm_order_within_training(train_series: np.ndarray) -> float:
    """Select fractional order q* in {0.1, ..., 1.0} using training-only validation splits."""
    train = np.asarray(train_series, dtype=float)
    best_q = 1.0
    best_score = float("inf")
    for q in np.round(np.arange(0.1, 1.01, 0.1), 2):
        scores = []
        failed = False
        for offset in VAL_ORIGINS:
            origin = len(train) + offset
            sub = train[: origin + VAL_HORIZON]
            try:
                fixed = forecast_analytical_grey(sub[:origin], "FHGM", VAL_HORIZON, float(q))
                roll = np.array([forecast_analytical_grey(sub[:i], "FHGM", 1, float(q))[0] for i in range(origin, origin + VAL_HORIZON)])
                scores.append(compute_metrics(sub[origin:], fixed)["MAPE"])
                scores.append(compute_metrics(sub[origin:], roll)["MAPE"])
            except (FloatingPointError, np.linalg.LinAlgError):
                failed = True
                break
        if not failed and scores:
            sc = float(np.mean(scores))
            if sc < best_score:
                best_score = sc
                best_q = float(q)
    return best_q


def _ngbm_state(t: np.ndarray, theta: np.ndarray) -> np.ndarray | None:
    a, b, r, log_eta = theta
    if not np.isfinite(theta).all() or abs(log_eta) > 50 or abs(r) > 50:
        return None
    eta = np.exp(log_eta)
    q = 1.0 - r
    if abs(q) < 1e-6:
        return None
    with np.errstate(all="ignore"):
        power = a * q * t
        if np.max(np.abs(power)) > 500:
            return None
        e = np.expm1(power)
        z = eta ** q * (1.0 + e) + (b / a * e if abs(a) > 1e-9 else b * q * t)
        if np.any(z <= 0.0) or not np.isfinite(z).all():
            return None
        y = np.exp(np.log(z) / q)
    return y if np.isfinite(y).all() and np.max(y) < 1e20 else None


def fit_ngbm_physics_nls(x: np.ndarray, t: np.ndarray | None = None) -> dict:
    """Fit NGBM-Physics-NLS via 16 deterministic multi-start Levenberg-Marquardt optimizations."""
    x_arr = np.asarray(x, dtype=float)
    t_arr = np.arange(len(x_arr), dtype=float) if t is None else np.asarray(t, dtype=float)
    t_arr = t_arr - t_arr[0]
    scale = float(np.mean(np.abs(x_arr)))
    v = x_arr / scale
    cumulative = cumulative_trapezoid(v, t_arr, initial=0.0)

    def residual(theta: np.ndarray) -> np.ndarray:
        y = _ngbm_state(t_arr, theta)
        if y is None:
            return np.full(len(x_arr), 1e8) * (1.0 + min(float(np.linalg.norm(theta)), 1e4))
        return y - (np.exp(theta[3]) + cumulative)

    candidates = []
    for r in (-1.0, 0.5, 1.5, 2.0):
        for eta in (0.5, 2.0, 10.0, 50.0):
            y = eta + cumulative
            A = np.column_stack([0.5 * (y[1:] + y[:-1]), 0.5 * (y[1:] ** r + y[:-1] ** r)])
            rhs = 0.5 * (v[1:] + v[:-1])
            coeff = np.linalg.lstsq(A, rhs, rcond=None)[0]
            initial = np.r_[coeff, r, np.log(eta)]
            if np.linalg.norm(residual(initial)) > 1e7:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = least_squares(residual, initial, method="lm", max_nfev=3000, ftol=1e-10, xtol=1e-10, gtol=1e-10)
            if _ngbm_state(t_arr, res.x) is not None:
                candidates.append((float(np.sum(residual(res.x) ** 2)), res))
    if not candidates:
        raise ValueError("No valid NGBM-Physics-NLS solution found.")
    _, best_res = min(candidates, key=lambda z: z[0])
    if not best_res.success:
        best_res = least_squares(residual, best_res.x, method="lm", max_nfev=20000, ftol=1e-10, xtol=1e-10, gtol=1e-10)
    return {"theta": best_res.x, "scale": scale, "r_power": float(best_res.x[2])}


def predict_ngbm_physics_nls(fit_result: dict, t: np.ndarray) -> np.ndarray:
    p = fit_result["theta"]
    y = _ngbm_state(np.asarray(t, dtype=float), p)
    if y is None:
        raise FloatingPointError("NGBM Bernoulli state outside positive real domain.")
    with np.errstate(all="ignore"):
        out = (p[0] * y + p[1] * (y ** p[2])) * fit_result["scale"]
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite NGBM prediction.")
    return out


def evaluate_deterministic_baseline(series: np.ndarray, n_train: int, model_name: str) -> dict:
    """Evaluate GM, DGM, FHGM, NGBM, Naive, or Drift under rolling and fixed-origin protocols."""
    values = np.asarray(series, dtype=float)
    h = len(values) - n_train
    target = values[n_train:]
    meta: dict = {}

    if model_name in ("GM", "DGM", "FHGM"):
        order = select_fhgm_order_within_training(values[:n_train]) if model_name == "FHGM" else 1.0
        if model_name == "FHGM":
            meta["q_star"] = order
        fixed = forecast_analytical_grey(values[:n_train], model_name, h, order)
        rolling = np.array([forecast_analytical_grey(values[:i], model_name, 1, order)[0] for i in range(n_train, len(values))])
    elif model_name == "NGBM":
        fitted = fit_ngbm_physics_nls(values[:n_train])
        meta["r_star"] = fitted["r_power"]
        fixed = predict_ngbm_physics_nls(fitted, np.arange(n_train, len(values), dtype=float))
        rolling = np.array([
            float(predict_ngbm_physics_nls(fitted if i == n_train else fit_ngbm_physics_nls(values[:i]), np.array([float(i)]))[0])
            for i in range(n_train, len(values))
        ])
    elif model_name == "Naive":
        fixed = np.repeat(values[n_train - 1], h)
        rolling = values[n_train - 1 : -1].copy()
    elif model_name == "Drift":
        fixed = values[n_train - 1] + np.arange(1, h + 1) * (values[n_train - 1] - values[0]) / (n_train - 1)
        rolling = np.array([values[i - 1] + (values[i - 1] - values[0]) / (i - 1) for i in range(n_train, len(values))])
    else:
        raise ValueError(f"Unknown deterministic baseline: {model_name}")

    return {
        "meta": meta,
        "rolling": {**compute_metrics(target, rolling), "preds": rolling.tolist()},
        "fixed_origin": {**compute_metrics(target, fixed), "preds": fixed.tolist()},
    }
