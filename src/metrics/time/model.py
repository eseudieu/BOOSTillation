from collections.abc import Callable, Sequence
import statistics
from time import perf_counter
from typing import Any

import torch


def _synchronize(device: torch.device | str | None) -> None:
    if device is None:
        return
    target_device = torch.device(device)
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    elif (
        target_device.type == "mps"
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "synchronize")
    ):
        torch.mps.synchronize()


def benchmark_inference_time(
    inference: Callable[[Any], Any],
    inputs: Sequence[Any],
    *,
    warmup_runs: int = 1,
    repeats: int = 3,
    device: torch.device | str | None = None,
) -> dict[str, int | float]:
    """Measure average elapsed time per input using the supplied inference call."""
    if not inputs:
        raise ValueError("At least one inference input is required.")
    if warmup_runs < 0 or repeats < 1:
        raise ValueError("warmup_runs must be non-negative and repeats must be positive.")

    with torch.inference_mode():
        for _ in range(warmup_runs):
            inference(inputs[0])
        _synchronize(device)

        elapsed_runs = []
        for _ in range(repeats):
            _synchronize(device)
            started_at = perf_counter()
            for item in inputs:
                inference(item)
            _synchronize(device)
            elapsed_runs.append(perf_counter() - started_at)

    mean_total_seconds = statistics.mean(elapsed_runs)
    mean_seconds_per_input = mean_total_seconds / len(inputs)
    return {
        "num_inputs": len(inputs),
        "repeats": repeats,
        "mean_total_seconds": mean_total_seconds,
        "mean_seconds_per_input": mean_seconds_per_input,
        "mean_milliseconds_per_input": mean_seconds_per_input * 1000,
    }


def compare_inference_times(
    pre_boost_inference: Callable[[Any], Any],
    post_boost_inference: Callable[[Any], Any],
    inputs: Sequence[Any],
    *,
    warmup_runs: int = 1,
    repeats: int = 3,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Benchmark both models on the same inputs and report relative latency."""
    pre_boost = benchmark_inference_time(
        pre_boost_inference,
        inputs,
        warmup_runs=warmup_runs,
        repeats=repeats,
        device=device,
    )
    post_boost = benchmark_inference_time(
        post_boost_inference,
        inputs,
        warmup_runs=warmup_runs,
        repeats=repeats,
        device=device,
    )
    pre_latency = float(pre_boost["mean_seconds_per_input"])
    post_latency = float(post_boost["mean_seconds_per_input"])
    if pre_latency <= 0:
        raise RuntimeError("Measured pre-BOOST inference time must be positive.")
    return {
        "pre_boost": pre_boost,
        "post_boost": post_boost,
        "post_to_pre_latency_ratio": post_latency / pre_latency,
        "latency_change_percent": (post_latency / pre_latency - 1) * 100,
    }


def run_boost_with_timing(
    boost: Callable[..., Any],
    *args: Any,
    device: torch.device | str | None = None,
    **kwargs: Any,
) -> tuple[Any, float]:
    """Run BOOST and return its result with measured wall-clock training time."""
    _synchronize(device)
    started_at = perf_counter()
    result = boost(*args, **kwargs)
    _synchronize(device)
    return result, perf_counter() - started_at
