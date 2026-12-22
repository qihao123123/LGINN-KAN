"""Shared grey-information branch neural backbone comparisons (Table 10: KAN, MLP, ELM, GRU, LSTM, RBF)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from core_model.lginn_kan import RMSLinearBaseKAN, fit_and_evaluate_network
from core_model.metrics_and_protocol import LAG_M, summarize_multi_seed_runs


class RBFBackbone(nn.Module):
    """Gaussian radial basis function forecasting network (145 total/trainable parameters for m=2, h=36)."""

    def __init__(self, in_dim: int = LAG_M, hidden_dim: int = 36) -> None:
        super().__init__()
        self.centers = nn.Parameter(torch.randn(hidden_dim, in_dim))
        self.log_width = nn.Parameter(torch.zeros(hidden_dim))
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sq_dist = (x[:, None, :] - self.centers[None, :, :]).square().sum(-1)
        phi = torch.exp(-sq_dist * torch.exp(self.log_width)[None, :])
        return self.out(phi)


class RecurrentBackbone(nn.Module):
    """Compact GRU (h=5, 126 params) or LSTM (h=5, 166 params) recurrent forecasting backbone."""

    def __init__(self, cell_type: str = "GRU", hidden_dim: int = 5) -> None:
        super().__init__()
        rnn_cls = nn.GRU if cell_type.upper() == "GRU" else nn.LSTM
        self.core = rnn_cls(1, hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_out, _ = self.core(x[:, :, None])
        return self.out(seq_out[:, -1, :])


class ELMBackbone(nn.Module):
    """Extreme learning machine with frozen random hidden projections (145 total / 37 trainable parameters)."""

    def __init__(self, in_dim: int = LAG_M, hidden_dim: int = 36) -> None:
        super().__init__()
        self.features = nn.Linear(in_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)
        for param in self.features.parameters():
            param.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(torch.tanh(self.features(x)))


SHARED_GREY_BACKBONES: dict[str, str] = {
    "LGINN-KAN": "kan",
    "LGINN-MLP": "mlp",
    "LGINN-ELM": "elm",
    "LGINN-GRU": "gru",
    "LGINN-LSTM": "lstm",
    "LGINN-RBF": "rbf",
}


def build_shared_grey_backbone(backbone_kind: str, l0_grid_range: tuple[float, float]) -> nn.Module:
    """Instantiate any of the six forecasting backbones under near-matched parameter capacity."""
    if backbone_kind == "kan":
        return RMSLinearBaseKAN(l0_grid_range)
    if backbone_kind == "mlp":
        return nn.Sequential(nn.Linear(LAG_M, 36), nn.SiLU(), nn.Linear(36, 1))
    if backbone_kind == "elm":
        return ELMBackbone(LAG_M, 36)
    if backbone_kind == "gru":
        return RecurrentBackbone("GRU", 5)
    if backbone_kind == "lstm":
        return RecurrentBackbone("LSTM", 5)
    if backbone_kind == "rbf":
        return RBFBackbone(LAG_M, 36)
    raise ValueError(f"Unsupported backbone kind: {backbone_kind}")


def count_backbone_parameters(net: nn.Module) -> tuple[int, int]:
    """Return (total_parameters, trainable_parameters) for a forecasting backbone."""
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return total, trainable


def run_shared_grey_branch_backbones(
    series: np.ndarray,
    n_train: int,
    locked_lginn_cfg: dict[str, float],
    eval_seeds: tuple[int, ...],
) -> dict[str, dict]:
    """Evaluate all six Table 10 neural backbones sharing the identical grey-information branch and seeds."""
    results: dict[str, dict] = {}
    for model_label, bb_kind in SHARED_GREY_BACKBONES.items():
        probe_net = build_shared_grey_backbone(bb_kind, (0.0, 1.0))
        total_p, train_p = count_backbone_parameters(probe_net)
        runs = [
            fit_and_evaluate_network(
                series,
                n_train,
                build_shared_grey_backbone,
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
        results[model_label] = {
            "total_params": total_p,
            "trainable_params": train_p,
            "summary": summarize_multi_seed_runs(runs),
            "runs": runs,
        }
    return results
