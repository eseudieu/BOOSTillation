from collections.abc import Callable, Mapping
import unicodedata

import torch


Prefix = torch.Tensor | Mapping[str, torch.Tensor]
TokenTest = Callable[[Prefix], torch.Tensor]

_WORD_START_MARKERS = ("Ġ", "▁")
_UNICODE_SCRIPTS = (
    "LATIN",
    "CYRILLIC",
    "GREEK",
    "ARABIC",
    "HEBREW",
    "DEVANAGARI",
    "BENGALI",
    "THAI",
    "HANGUL",
    "HIRAGANA",
    "KATAKANA",
    "CJK",
)


def _validate_output_size(tokenizer, output_size: int) -> int:
    tokenizer_size = len(tokenizer)
    if output_size < tokenizer_size:
        raise ValueError(
            f"Model output size {output_size} is smaller than tokenizer size "
            f"{tokenizer_size}."
        )
    return tokenizer_size


def _surface(token_string: str) -> str:
    return token_string.strip("Ġ▁Ċĉ").strip()


def _make_mask_test(mask: torch.Tensor) -> TokenTest:
    def test(_prefix: Prefix) -> torch.Tensor:
        return mask

    return test


def _prefix_text(tokenizer, prefix: Prefix) -> str:
    attention_mask = None
    if isinstance(prefix, Mapping):
        if "input_ids" not in prefix:
            raise ValueError("A prefix mapping must contain input_ids.")
        token_ids = torch.as_tensor(prefix["input_ids"])
        attention_mask = prefix.get("attention_mask")
    else:
        token_ids = torch.as_tensor(prefix)

    if token_ids.ndim == 2:
        if token_ids.shape[0] != 1:
            raise ValueError("Context tests require one prefix at a time.")
        token_ids = token_ids[0]
    if token_ids.ndim != 1:
        raise ValueError("A prefix must be a 1D token sequence.")

    if attention_mask is not None:
        attention_mask = torch.as_tensor(attention_mask)
        if attention_mask.ndim == 2:
            if attention_mask.shape[0] != 1:
                raise ValueError("Context tests require one prefix at a time.")
            attention_mask = attention_mask[0]
        if attention_mask.shape != token_ids.shape:
            raise ValueError("attention_mask must match input_ids.")
        token_ids = token_ids[
            attention_mask.to(device=token_ids.device, dtype=torch.bool)
        ]

    return tokenizer.decode(
        token_ids.detach().cpu().tolist(),
        skip_special_tokens=True,
    )


def _make_vocab_mask(token_strings, output_size: int, predicate) -> torch.Tensor:
    mask = torch.zeros(output_size, dtype=torch.float32)
    for token_id, token_string in enumerate(token_strings):
        if isinstance(token_string, str) and predicate(token_string):
            mask[token_id] = 1
    return mask


def _first_letter(surface: str) -> str | None:
    return next((character for character in surface if character.isalpha()), None)


def _unicode_script(character: str) -> str | None:
    name = unicodedata.name(character, "")
    return next((script for script in _UNICODE_SCRIPTS if script in name), None)
