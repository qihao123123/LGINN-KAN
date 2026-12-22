"""Controlled ablations, basis controls, backbone replacements, sensitivity, and robustness checks."""
from ablation_and_diagnostics.backbone_replacements import (
    ELMBackbone,
    RBFBackbone,
    RecurrentBackbone,
    SHARED_GREY_BACKBONES,
    build_shared_grey_backbone,
    count_backbone_parameters,
    run_shared_grey_branch_backbones,
)
from ablation_and_diagnostics.memory_and_basis_ablations import (
    ABLATION_SPECS,
    TanhBoundedKAN,
    basis_control_builder,
    calibrate_alternative_memory_operator,
    run_matched_basis_controls,
    run_memory_and_constraint_ablations,
    select_ablation_xi_within_training,
)
from ablation_and_diagnostics.sensitivity_and_robustness import (
    compare_calendar_gap_treatments,
    compare_history_origins,
    compute_leave_one_case_out_ranks,
    run_paired_robustness_tests,
    run_parameter_sensitivity_sweeps,
    verify_conditional_intercept_recomputation,
    verify_unit_rescaling_invariance,
)

__all__ = [
    "ABLATION_SPECS",
    "ELMBackbone",
    "RBFBackbone",
    "RecurrentBackbone",
    "SHARED_GREY_BACKBONES",
    "TanhBoundedKAN",
    "basis_control_builder",
    "build_shared_grey_backbone",
    "calibrate_alternative_memory_operator",
    "compare_calendar_gap_treatments",
    "compare_history_origins",
    "compute_leave_one_case_out_ranks",
    "count_backbone_parameters",
    "run_matched_basis_controls",
    "run_memory_and_constraint_ablations",
    "run_paired_robustness_tests",
    "run_parameter_sensitivity_sweeps",
    "run_shared_grey_branch_backbones",
    "select_ablation_xi_within_training",
    "verify_conditional_intercept_recomputation",
    "verify_unit_rescaling_invariance",
]
