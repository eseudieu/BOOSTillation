"""Learned teacher-versus-student distinguishability metrics."""

from src.metrics.distinguishability.discriminator import (
    evaluate_discriminator,
    evaluate_discriminator_runs,
    binary_auc,
    binary_classification_metrics,
)

__all__ = [
    "evaluate_discriminator",
    "evaluate_discriminator_runs",
    "binary_auc",
    "binary_classification_metrics",
]
