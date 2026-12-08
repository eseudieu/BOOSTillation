import string
import unicodedata

import torch

from .common import (
    TokenTest,
    _WORD_START_MARKERS,
    _make_mask_test,
    _surface,
    _validate_output_size,
)


_FUNCTION_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but",
    "by", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "him", "his", "i", "if", "in", "into", "is", "it", "its", "of",
    "on", "or", "our", "she", "that", "the", "their", "them", "they",
    "this", "to", "was", "we", "were", "what", "when", "which", "who",
    "with", "you", "your",
}


def make_token_category_tests(tokenizer, output_size: int) -> dict[str, TokenTest]:
    """Build approximate, prefix-independent masks from tokenizer token strings."""
    tokenizer_size = _validate_output_size(tokenizer, output_size)
    special_ids = set(tokenizer.all_special_ids)
    token_strings = tokenizer.convert_ids_to_tokens(list(range(tokenizer_size)))
    masks = {
        name: torch.zeros(output_size, dtype=torch.float32)
        for name in (
            "punctuation",
            "numeric",
            "word_start",
            "continuation",
            "uppercase_initial",
            "lowercase_initial",
            "whitespace_or_special",
            "short_piece",
            "long_piece",
            "pos_noun_heuristic",
            "pos_verb_heuristic",
            "pos_adjective_heuristic",
            "pos_adverb_heuristic",
            "pos_function_word_heuristic",
        )
    }

    noun_suffixes = ("tion", "sion", "ment", "ness", "ity", "ship", "ance", "ence", "ist", "ism")
    verb_suffixes = ("ing", "ed", "ize", "ise", "ify", "ate")
    adjective_suffixes = ("ous", "ful", "able", "ible", "ive", "al", "ic", "less", "ish", "ary")

    for token_id, token_string in enumerate(token_strings):
        if not isinstance(token_string, str):
            continue
        if token_id in special_ids:
            masks["whitespace_or_special"][token_id] = 1
            continue

        surface = _surface(token_string)
        if not surface:
            if token_string.startswith((*_WORD_START_MARKERS, "Ċ", "ĉ", "\n", "\t")):
                masks["whitespace_or_special"][token_id] = 1
            continue

        has_word_start = token_string.startswith((*_WORD_START_MARKERS, "Ċ", "ĉ"))
        has_alphanumeric = any(character.isalnum() for character in surface)
        is_punctuation = all(
            unicodedata.category(character).startswith("P")
            or character in string.punctuation
            for character in surface
        )
        if is_punctuation:
            masks["punctuation"][token_id] = 1
        if any(character.isdigit() for character in surface):
            masks["numeric"][token_id] = 1
        if has_word_start and has_alphanumeric:
            masks["word_start"][token_id] = 1
        elif has_alphanumeric:
            masks["continuation"][token_id] = 1

        if (
            has_word_start
            or token_string.startswith(("\n", "\t"))
            or any(character.isspace() for character in token_string)
        ):
            masks["whitespace_or_special"][token_id] = 1

        if 1 <= len(surface) <= 4:
            masks["short_piece"][token_id] = 1
        elif len(surface) >= 5:
            masks["long_piece"][token_id] = 1

        first_letter = next(
            (character for character in surface if character.isalpha()), None
        )
        if first_letter is not None:
            name = "uppercase_initial" if first_letter.isupper() else "lowercase_initial"
            masks[name][token_id] = 1

        word = surface.casefold()
        if (has_word_start or word in _FUNCTION_WORDS) and has_alphanumeric:
            if word in _FUNCTION_WORDS:
                masks["pos_function_word_heuristic"][token_id] = 1
            if has_word_start:
                if word.endswith(noun_suffixes):
                    masks["pos_noun_heuristic"][token_id] = 1
                if word.endswith(verb_suffixes):
                    masks["pos_verb_heuristic"][token_id] = 1
                if word.endswith(adjective_suffixes):
                    masks["pos_adjective_heuristic"][token_id] = 1
                if word.endswith("ly"):
                    masks["pos_adverb_heuristic"][token_id] = 1

    return {name: _make_mask_test(mask) for name, mask in masks.items()}


def make_word_start_or_punctuation_test(
    tokenizer, output_size: int
) -> TokenTest:
    """Return a vocabulary mask for word-start, punctuation, and special tokens.

    The Qwen and Llama tokenizers use BPE word-start markers, but do not encode
    word endings. This test therefore distinguishes marked word starts and
    punctuation from continuation pieces; it cannot identify every complete
    word exactly.
    """
    tokenizer_size = _validate_output_size(tokenizer, output_size)

    special_ids = set(tokenizer.all_special_ids)
    token_strings = tokenizer.convert_ids_to_tokens(
        list(range(tokenizer_size))
    )
    mask = torch.zeros(output_size, dtype=torch.float32)

    for token_id, token_string in enumerate(token_strings):
        if token_id in special_ids:
            mask[token_id] = 1
            continue
        if not isinstance(token_string, str):
            continue

        has_word_start = token_string.startswith(("Ġ", "▁"))
        surface = token_string.lstrip("Ġ▁").strip()
        is_punctuation = bool(surface) and all(
            unicodedata.category(character).startswith("P")
            or character in string.punctuation
            for character in surface
        )
        if has_word_start or is_punctuation:
            mask[token_id] = 1

    def test(_prefix: torch.Tensor) -> torch.Tensor:
        return mask

    return test
