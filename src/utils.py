import numpy as np
import torch


def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)


def as_vector(values, device=None) -> torch.Tensor:
    vector = torch.as_tensor(values, device=device)
    if vector.ndim != 1 or vector.numel() == 0:
        raise ValueError("Model, target, and test outputs must be 1D vectors.")
    return vector.to(dtype=torch.float32)


def validate_distribution(values: torch.Tensor, name: str) -> None:
    if not torch.isfinite(values).all() or torch.any(values < 0):
        raise ValueError(f"{name} must contain finite, non-negative values.")
    if not torch.isclose(
        values.sum(),
        values.new_tensor(1.0),
        rtol=1e-4,
        atol=1e-5,
    ):
        raise ValueError(f"{name} must sum to 1.")


def project_to_simplex(values: torch.Tensor) -> torch.Tensor:
    sorted_values = torch.sort(values, descending=True).values
    cumulative = sorted_values.cumsum(dim=0) - 1
    indices = torch.arange(
        1, values.numel() + 1, device=values.device, dtype=values.dtype
    )
    active = sorted_values - cumulative / indices > 0
    rho = int(active.sum().item())
    threshold = cumulative[rho - 1] / rho
    return (values - threshold).clamp_min(0)