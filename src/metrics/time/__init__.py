"""Inference latency and BOOST training-time metrics."""

from src.metrics.time.model import (
    benchmark_inference_time,
    compare_inference_times,
    run_boost_with_timing,
)

__all__ = [
    "benchmark_inference_time",
    "compare_inference_times",
    "run_boost_with_timing",
]
