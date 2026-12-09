from pathlib import Path
from typing import Any


def checkpoint_size_bytes(path: Path) -> int:
    """Return on-disk bytes for a checkpoint file or its regular files."""
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")
    if path.is_file():
        return path.stat().st_size
    if not path.is_dir():
        raise ValueError(f"Checkpoint path must be a file or directory: {path}")
    return sum(
        entry.stat().st_size
        for entry in path.rglob("*")
        if entry.is_file() and not entry.is_symlink()
    )


def _size_comparison(pre_size: int, post_size: int) -> dict[str, int | float]:
    if pre_size <= 0:
        raise ValueError("Pre-BOOST model size must be greater than zero.")
    return {
        "pre_boost_bytes": pre_size,
        "post_boost_bytes": post_size,
        "additional_bytes": post_size - pre_size,
        "post_to_pre_ratio": post_size / pre_size,
        "change_percent": (post_size / pre_size - 1) * 100,
    }


def compare_checkpoint_sizes(
    pre_boost_checkpoint: Path, post_boost_checkpoint: Path
) -> dict[str, int | float]:
    """Compare serialized checkpoint size on disk."""
    return _size_comparison(
        checkpoint_size_bytes(pre_boost_checkpoint),
        checkpoint_size_bytes(post_boost_checkpoint),
    )


def model_tensor_size_bytes(model: Any) -> int:
    """Estimate parameter and buffer payload bytes, excluding runtime overhead."""
    tensors = [*model.parameters(), *model.buffers()]
    unique_tensors = {id(tensor): tensor for tensor in tensors}
    return sum(
        tensor.numel() * tensor.element_size() for tensor in unique_tensors.values()
    )


def compare_model_tensor_sizes(pre_boost_model: Any, post_boost_model: Any) -> dict[
    str, int | float
]:
    """Compare parameter and buffer payload size for two in-memory models."""
    return _size_comparison(
        model_tensor_size_bytes(pre_boost_model),
        model_tensor_size_bytes(post_boost_model),
    )
