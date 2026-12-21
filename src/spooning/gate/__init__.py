"""Nightly regression gate (paired McNemar test + parse rate + rollback)."""

from spooning.gate.gate import (
    GateConfig,
    GateDecision,
    GateItemResult,
    evaluate_gate_scores,
    load_gate_manifest,
    mcnemar_exact_one_sided,
)

__all__ = [
    "GateConfig",
    "GateDecision",
    "GateItemResult",
    "evaluate_gate_scores",
    "load_gate_manifest",
    "mcnemar_exact_one_sided",
]
