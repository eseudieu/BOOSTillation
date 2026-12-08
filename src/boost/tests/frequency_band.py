from collections.abc import Sequence

import torch

from .common import TokenTest, _make_mask_test


def make_frequency_band_tests(
    token_frequencies: Sequence[int], output_size: int
) -> dict[str, TokenTest]:
    """Split token IDs into unseen, rare, and common bands by training frequency.

    Rare/common are divided at the lower median of positive token counts.
    """
    if output_size < len(token_frequencies):
        raise ValueError("output_size cannot be smaller than token_frequencies.")
    if any(not isinstance(count, int) or count < 0 for count in token_frequencies):
        raise ValueError("Token frequencies must be non-negative integers.")
    observed = sorted(count for count in token_frequencies if count > 0)
    if not observed:
        raise ValueError("At least one token must have positive frequency.")

    median_count = observed[(len(observed) - 1) // 2]
    padded_frequencies = list(token_frequencies) + [0] * (
        output_size - len(token_frequencies)
    )
    masks = {
        "frequency_rare": torch.tensor(
            [0 < count <= median_count for count in padded_frequencies],
            dtype=torch.float32,
        ),
        "frequency_common": torch.tensor(
            [count > median_count for count in padded_frequencies],
            dtype=torch.float32,
        ),
        "frequency_unseen": torch.tensor(
            [count == 0 for count in padded_frequencies],
            dtype=torch.float32,
        ),
    }
    return {name: _make_mask_test(mask) for name, mask in masks.items()}
