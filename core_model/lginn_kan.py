"""Proposed LGINN-KAN model, log-kernel memory operator, and two-stage training-only selection."""
from __future__ import annotations

import itertools
import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import gamma, gammaln

from core_model.metrics_and_protocol import (
    VAL_SEEDS,
    ALPHA_GRID,
    BETA_GRID,
    EPOCHS,
    GRAD_CLIP,
    H_COLLOC,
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


class KANLinear(nn.Module):
    """Edge-parametrized KAN layer with clamped B-splines and unclamped linear residual base."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 3,
        spline_order: int = 1,
        grid_range: tuple[float, float] = (-1.0, 1.0),
        use_bias: bool = False,
        clamp_spline: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.gmin = float(grid_range[0])
        self.gmax = float(grid_range[1])
        self.clamp_spline = clamp_spline

        h = (self.gmax - self.gmin) / grid_size
        grid = (
            (torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h + self.gmin)
            .expand(in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)
        self.base_weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.Tensor(out_features, in_features, grid_size + spline_order))
        self.spline_scaler = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if use_bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        with torch.no_grad():
            noise = (torch.rand(self.grid_size + 1, self.in_features, self.out_features) - 0.5) * 0.1 / self.grid_size
            knots = self.grid.T[self.spline_order : -self.spline_order]
            basis_mat = self.b_splines(knots).transpose(0, 1)
            sol = torch.linalg.lstsq(basis_mat, noise.transpose(0, 1)).solution.permute(2, 0, 1).contiguous()
            self.spline_weight.data.copy_(sol)
            nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5))

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        if self.clamp_spline:
            x = x.clamp(self.gmin, self.gmax - 1e-5)
        xu = x.unsqueeze(-1)
        bases = ((xu >= self.grid[:, :-1]) & (xu < self.grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                (xu - self.grid[:, : -(k + 1)])
                / (self.grid[:, k:-1] - self.grid[:, : -(k + 1)])
                * bases[:, :, :-1]
            ) + (
                (self.grid[:, k + 1 :] - xu)
                / (self.grid[:, k + 1 :] - self.grid[:, 1:(-k)])
                * bases[:, :, 1:]
            )
        return bases.contiguous()

    def forward_with_cached_bases(self, x: torch.Tensor, bases: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.base_weight, self.bias)
        sw = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        sp_out = F.linear(bases.view(x.size(0), -1), sw.view(self.out_features, -1))
        return base_out + sp_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_cached_bases(x, self.b_splines(x))


class RMSLinearBaseKAN(nn.Module):
    """Compact [2, 8, 1] bias-free KAN predictor (144 trainable parameters)."""

    def __init__(self, l0_grid_range: tuple[float, float]) -> None:
        super().__init__()
        self.l0 = KANLinear(2, 8, grid_size=3, spline_order=1, grid_range=l0_grid_range, use_bias=False, clamp_spline=True)
        self.l1 = KANLinear(8, 1, grid_size=3, spline_order=1, grid_range=(-2.0, 2.0), use_bias=False, clamp_spline=True)

    def forward_train(self, x: torch.Tensor, cached_b0: torch.Tensor) -> torch.Tensor:
        return self.l1(self.l0.forward_with_cached_bases(x, cached_b0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.l1(self.l0(x))


@lru_cache(maxsize=1024)
def memory_operator_matrix(
    n: int,
    kind: str = "log",
    alpha: float = 0.5,
    beta: float = 0.8,
    rho: float = 0.9,
) -> tuple[np.ndarray, torch.Tensor]:
    """Build causal memory matrix H^{(n)} for log-kernel, 1-AGO, fractional-AGO, or exponential memory."""
    if kind == "1ago":
        H = np.tril(np.ones((n, n), dtype=float))
    elif kind == "fago":
        i, j = np.indices((n, n))
        k = np.maximum(i - j, 0)
        H = np.where(i >= j, np.exp(gammaln(k + beta) - gammaln(beta) - gammaln(k + 1)), 0.0)
    elif kind == "ema":
        i, j = np.indices((n, n))
        H = np.where(i >= j, rho ** np.maximum(i - j, 0), 0.0)
    elif kind == "log":
        t = np.arange(1, n + 1, dtype=float)
        g = np.log1p(t ** alpha)
        H = np.zeros((n, n), dtype=float)
        H[:, 0] = 1.0
        for k in range(1, n):
            for j in range(k):
                H[k, j] += (g[k] - g[j]) ** beta - max(g[k] - g[j + 1], 0.0) ** beta
        H /= gamma(beta + 1.0)
    else:
        raise ValueError(f"Unsupported memory operator: {kind}")
    return H, torch.tensor(H, dtype=torch.float32)


def memory_matrix_custom_times(times: tuple[float, ...], alpha: float, beta: float) -> tuple[np.ndarray, torch.Tensor]:
    """Build log-kernel memory matrix using non-uniform elapsed calendar times."""
    t = np.asarray(times, dtype=float)
    n = len(t)
    g = np.log1p(t ** alpha)
    H = np.zeros((n, n), dtype=float)
    H[:, 0] = 1.0
    for k in range(1, n):
        for j in range(k):
            H[k, j] += (g[k] - g[j]) ** beta - max(g[k] - g[j + 1], 0.0) ** beta
    H /= gamma(beta + 1.0)
    return H, torch.tensor(H, dtype=torch.float32)


def estimate_clipped_grey_parameters(x_scaled: np.ndarray, H_train: np.ndarray) -> tuple[float, float, float, bool]:
    """Estimate grey parameters with [-5, 5] slope clipping and conditional intercept recomputation."""
    state = H_train @ x_scaled
    z = 0.5 * (state[1:] + state[:-1])
    a_ls, _ = np.linalg.lstsq(np.column_stack((-z, np.ones(len(z)))), x_scaled[1:], rcond=None)[0]
    a_hat = float(np.clip(a_ls, -5.0, 5.0))
    b_hat = float(np.mean(x_scaled[1:] + a_hat * z))
    clipped = bool(abs(float(a_ls)) > 5.0)
    return a_hat, b_hat, float(a_ls), clipped


def build_selective_adamw(net: nn.Module, backbone_kind: str, lr: float, wd: float) -> torch.optim.Optimizer:
    """Apply AdamW weight decay selectively to nonlinear spline/hidden branches while exempting linear bases."""
    if wd == 0.0 or backbone_kind in {"elm", "gru", "lstm", "rbf"}:
        return torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    decay, exempt = [], []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        leaf = name.split(".")[-1]
        if backbone_kind in {"kan", "tanh_bspline"}:
            is_decay = leaf in {"spline_weight", "spline_scaler"}
        elif backbone_kind == "tanh_cheb":
            is_decay = leaf in {"l0_sp", "l0_sc", "l1_sp", "l1_sc"}
        else:
            is_decay = leaf == "weight"
        (decay if is_decay else exempt).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": exempt, "weight_decay": 0.0}],
        lr=lr,
    )


def closed_form_grey_validation_score(
    tr_sub: np.ndarray,
    val_tgt: np.ndarray,
    kind: str,
    alpha: float,
    beta: float,
    rho: float = 0.9,
) -> float | None:
    """Evaluate closed-form grey recurrence across rolling and fixed-origin validation horizons."""
    n_sub = len(tr_sub)
    h = len(val_tgt)
    sc = max(float(np.sqrt(np.mean(tr_sub ** 2))), 1e-8)
    x = tr_sub / sc
    Hf, _ = memory_operator_matrix(n_sub + h, kind, alpha, beta, rho)
    a_hat, b_hat, _, _ = estimate_clipped_grey_parameters(x, Hf[:n_sub, :n_sub])

    xg, xr = list(x), list(x)
    pf_list, pr_list = [], []
    for i in range(h):
        k = n_sub + i
        denom = 1.0 + 0.5 * a_hat * Hf[k, k]
        if abs(denom) < 1e-8:
            return None
        xk_f = (b_hat - 0.5 * a_hat * (float(Hf[k - 1, :k] @ xg) + float(Hf[k, :k] @ xg))) / denom
        xk_r = (b_hat - 0.5 * a_hat * (float(Hf[k - 1, :k] @ xr) + float(Hf[k, :k] @ xr))) / denom
        xg.append(xk_f)
        xr.append(val_tgt[i] / sc)
        pf_list.append(xk_f * sc)
        pr_list.append(xk_r * sc)

    pf = np.asarray(pf_list, dtype=float)
    pr = np.asarray(pr_list, dtype=float)
    if not (np.isfinite(pf).all() and np.isfinite(pr).all()):
        return None
    try:
        mf = compute_metrics(val_tgt, pf)["MAPE"]
        mr = compute_metrics(val_tgt, pr)["MAPE"]
    except FloatingPointError:
        return None
    score = 0.5 * (mf + mr)
    return score if math.isfinite(score) else None


def calibrate_stage_a_exponents(
    train_series: np.ndarray,
    alpha_grid: tuple[float, ...] = ALPHA_GRID,
    beta_grid: tuple[float, ...] = BETA_GRID,
) -> tuple[float, float]:
    """Stage A: Calibrate (alpha*, beta*) over the 80-pair fine grid using training-only splits."""
    train = np.asarray(train_series, dtype=float)
    best_score = float("inf")
    best_pair = (alpha_grid[0], beta_grid[0])
    for alpha, beta in itertools.product(alpha_grid, beta_grid):
        scores = []
        for offset in VAL_ORIGINS:
            n_sub = len(train) + offset
            sc = closed_form_grey_validation_score(
                train[:n_sub], train[n_sub : n_sub + VAL_HORIZON], "log", alpha, beta
            )
            if sc is None:
                scores = []
                break
            scores.append(sc)
        if scores:
            mean_sc = float(np.mean(scores))
            if mean_sc < best_score:
                best_score = mean_sc
                best_pair = (alpha, beta)
    return best_pair


def fit_and_evaluate_network(
    series: np.ndarray,
    n_train: int,
    backbone_builder,
    backbone_kind: str,
    constraint: str,
    lr: float,
    wd: float,
    xi: float,
    seed: int,
    alpha: float = 0.5,
    beta: float = 0.8,
    rho: float = 0.9,
    origin_mode: str = "full",
    custom_times: tuple[float, ...] | None = None,
    unit_scale: float = 1.0,
    epochs: int = EPOCHS,
    return_preds: bool = True,
) -> dict:
    """Unified training and dual-protocol evaluation engine for LGINN-KAN and controlled variants."""
    seed_everything(seed)
    raw_full = np.asarray(series, dtype=float) * unit_scale
    train = raw_full[:n_train].copy()
    scale = max(float(np.sqrt(np.mean(train ** 2))), 1e-8)
    xt = torch.tensor(train / scale, dtype=torch.float32)
    X = xt.unfold(0, LAG_M, 1)[:-1].contiguous()
    y = xt[LAG_M:]

    l0_gr = (min(0.0, float(X.min().item())), max(1.0, float(X.max().item())))
    net = backbone_builder(backbone_kind, l0_gr)

    effective_xi = float(xi) if (constraint != "none" and xi > 0.0) else 0.0
    is_matrix_op = constraint in ("log", "1ago", "fago", "ema")
    a_ls = 0.0
    clipped = False
    if effective_xi > 0.0 and is_matrix_op:
        xsc = train / scale
        n_targets = len(xsc) - LAG_M
        if origin_mode == "local_refit":
            Hn_tr, _ = memory_operator_matrix(n_targets, constraint, alpha, beta, rho)
            _, H_ext = memory_operator_matrix(n_targets + H_COLLOC, constraint, alpha, beta, rho)
            a_hat, b_hat, a_ls, clipped = estimate_clipped_grey_parameters(xsc[LAG_M:], Hn_tr)
            h_pref = torch.zeros(n_targets + H_COLLOC, dtype=torch.float32)
            h_dyn = H_ext
        else:
            if custom_times is not None and constraint == "log":
                Hn_tr, _ = memory_matrix_custom_times(custom_times[:n_train], alpha, beta)
                t_last = custom_times[n_train - 1]
                ext_times = tuple(list(custom_times[:n_train]) + [t_last + float(k) for k in range(1, H_COLLOC + 1)])
                _, H_ext_full = memory_matrix_custom_times(ext_times, alpha, beta)
            else:
                Hn_tr, _ = memory_operator_matrix(n_train, constraint, alpha, beta, rho)
                _, H_ext_full = memory_operator_matrix(n_train + H_COLLOC, constraint, alpha, beta, rho)
            a_hat, b_hat, a_ls, clipped = estimate_clipped_grey_parameters(xsc, Hn_tr)
            if origin_mode == "local":
                _, H_loc = memory_operator_matrix(n_targets + H_COLLOC, constraint, alpha, beta, rho)
                h_pref = torch.zeros(n_targets + H_COLLOC, dtype=torch.float32)
                h_dyn = H_loc
            else:
                pref = torch.tensor(xsc[:LAG_M], dtype=torch.float32)
                h_pref = H_ext_full[LAG_M:, :LAG_M] @ pref
                h_dyn = H_ext_full[LAG_M:, LAG_M:]
    else:
        h_pref = h_dyn = None
        a_hat = b_hat = 0.0

    b0 = net.l0.b_splines(X) if backbone_kind == "kan" else None
    opt = build_selective_adamw(net, backbone_kind, lr, wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    ld = torch.zeros(())
    lg = torch.zeros(())
    for ep in range(epochs):
        opt.zero_grad()
        pred = net.forward_train(X, b0).squeeze(-1) if backbone_kind == "kan" else net(X).squeeze(-1)
        ld = (pred - y).square().mean()
        if effective_xi > 0.0 and is_matrix_op:
            wp, wc = xt[-2], xt[-1]
            fut = []
            for _ in range(H_COLLOC):
                pf = net(torch.stack((wp, wc)).unsqueeze(0)).squeeze()
                fut.append(pf)
                wp, wc = wc, pf
            dyn_seq = torch.cat((pred, torch.stack(fut)))
            st_t = h_pref + h_dyn @ dyn_seq
            bg = 0.5 * (st_t[1:] + st_t[:-1])
            res = dyn_seq[1:] + a_hat * bg - b_hat
            lg = res.square().mean()
        elif effective_xi > 0.0 and constraint == "delta":
            lg = (pred.diff() - y.diff()).square().mean()
        else:
            lg = torch.zeros(())
        loss = (1.0 - effective_xi) * ld + effective_xi * lg
        if (ep % 60 == 59 or ep == epochs - 1) and not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
        opt.step()
        sched.step()

    net.eval()
    ld_v, lg_v = float(ld.detach()), float(lg.detach())
    den = (1.0 - effective_xi) * ld_v + effective_xi * lg_v
    grey_share = float((effective_xi * lg_v) / den * 100.0) if den > 0.0 and effective_xi > 0.0 else 0.0

    out: dict = {
        "L_data": ld_v,
        "L_grey": lg_v,
        "grey_share": grey_share,
        "a_ls": float(a_ls),
        "clipped": clipped,
        "trainable_params": sum(p.numel() for p in net.parameters() if p.requires_grad),
    }
    tgt_orig = np.asarray(series[n_train:], dtype=float)
    with torch.no_grad():
        for proto in PROTOCOLS:
            hist = list(train / scale)
            preds_orig = []
            for act_raw in tgt_orig:
                wv = torch.tensor(hist[-LAG_M:], dtype=torch.float32)[None, :]
                p_norm = float(net(wv).squeeze())
                p_orig = (p_norm * scale) / unit_scale
                if not math.isfinite(p_orig):
                    raise FloatingPointError("Non-finite forecast.")
                preds_orig.append(p_orig)
                hist.append((float(act_raw) * unit_scale) / scale if proto == "rolling" else p_norm)
            p_arr = np.asarray(preds_orig, dtype=float)
            m_dict = compute_metrics(tgt_orig, p_arr)
            if return_preds:
                m_dict["preds"] = p_arr.tolist()
            out[proto] = m_dict
    return out


def default_kan_builder(backbone_kind: str, l0_grid_range: tuple[float, float]) -> nn.Module:
    if backbone_kind != "kan":
        raise ValueError(f"Expected 'kan', got {backbone_kind}")
    return RMSLinearBaseKAN(l0_grid_range)


def select_stage_b_hyperparameters(
    train_series: np.ndarray,
    alpha: float,
    beta: float,
    val_seeds: tuple[int, ...] = VAL_SEEDS,
    lr_grid: tuple[float, ...] = LR_GRID,
    wd_grid: tuple[float, ...] = WD_GRID,
    xi_grid: tuple[float, ...] = XI_GRID,
) -> dict[str, float]:
    """Stage B: Select (lr*, wd*, xi*) across 28 candidates using within-training splits n-6 and n-3."""
    train = np.asarray(train_series, dtype=float)
    best_score = float("inf")
    best_cfg: dict[str, float] | None = None
    for lr, wd, xi in itertools.product(lr_grid, wd_grid, xi_grid):
        fold_scores = []
        failed = False
        for offset in VAL_ORIGINS:
            n_sub = len(train) + offset
            sub_seq = train[: n_sub + VAL_HORIZON]
            for sd in val_seeds:
                try:
                    res = fit_and_evaluate_network(
                        sub_seq,
                        n_sub,
                        default_kan_builder,
                        "kan",
                        "log",
                        lr=lr,
                        wd=wd,
                        xi=xi,
                        seed=sd,
                        alpha=alpha,
                        beta=beta,
                        return_preds=False,
                    )
                    fold_scores.extend([res[p]["MAPE"] for p in PROTOCOLS])
                except FloatingPointError:
                    failed = True
                    break
            if failed:
                break
        if not failed and fold_scores:
            mean_sc = float(np.mean(fold_scores))
            if mean_sc < best_score:
                best_score = mean_sc
                best_cfg = {"alpha": alpha, "beta": beta, "lr": lr, "wd": wd, "xi": xi}
    if best_cfg is None:
        raise RuntimeError("No valid Stage-B hyperparameter candidate found.")
    return best_cfg


def run_lginn_kan_pipeline(
    series: np.ndarray,
    n_train: int,
    eval_seeds: tuple[int, ...],
    val_seeds: tuple[int, ...] = VAL_SEEDS,
) -> dict:
    """End-to-end two-stage training-only selection and multi-seed dual-protocol evaluation for LGINN-KAN."""
    train = np.asarray(series[:n_train], dtype=float)
    alpha_star, beta_star = calibrate_stage_a_exponents(train)
    locked_cfg = select_stage_b_hyperparameters(train, alpha_star, beta_star, val_seeds=val_seeds)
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
            alpha=alpha_star,
            beta=beta_star,
            return_preds=True,
        )
        for sd in eval_seeds
    ]
    return {"locked_config": locked_cfg, "runs": runs}
