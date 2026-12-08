import re

import torch

from .common import (
    Prefix,
    TokenTest,
    _UNICODE_SCRIPTS,
    _WORD_START_MARKERS,
    _first_letter,
    _make_vocab_mask,
    _prefix_text,
    _surface,
    _unicode_script,
    _validate_output_size,
)


def make_context_dependent_tests(
    tokenizer, output_size: int
) -> dict[str, TokenTest]:
    """Build prefix-sensitive next-token tests from decoded text context.

    Prefixes may be token-ID tensors or mappings containing ``input_ids`` and
    an optional ``attention_mask``. Each prefix must represent one sequence.
    Phrase tests check the next-token transition after a specified word sequence.
    """
    tokenizer_size = _validate_output_size(tokenizer, output_size)
    token_strings = tokenizer.convert_ids_to_tokens(list(range(tokenizer_size)))
    zero_mask = torch.zeros(output_size, dtype=torch.float32)

    word_start_mask = _make_vocab_mask(
        token_strings,
        output_size,
        lambda token: token.startswith(_WORD_START_MARKERS)
        and _first_letter(_surface(token)) is not None,
    )
    sentence_start_mask = _make_vocab_mask(
        token_strings,
        output_size,
        lambda token: token.startswith(_WORD_START_MARKERS)
        and (
            (letter := _first_letter(_surface(token))) is not None
            and letter.isupper()
        ),
    )
    numeric_mask = _make_vocab_mask(
        token_strings,
        output_size,
        lambda token: any(character.isdigit() for character in _surface(token))
        or _surface(token) in {".", ",", "/", "%", "-", "–"},
    )
    markdown_marker_mask = _make_vocab_mask(
        token_strings,
        output_size,
        lambda token: bool(_surface(token))
        and (
            _surface(token)[0] in "-*+#>"
            or bool(re.match(r"\d+[.)]", _surface(token)))
        ),
    )
    response_cues = {
        "a", "according", "because", "certainly", "here", "in", "it", "no",
        "one", "the", "to", "yes",
    }
    instruction_cues = {
        "a", "first", "for", "here", "in", "it", "one", "sure", "the", "to",
    }

    def cue_mask(cues: set[str]) -> torch.Tensor:
        def matches(token: str) -> bool:
            surface = _surface(token)
            letter = _first_letter(surface)
            if letter is None:
                return False
            word = re.match(r"[^\W\d_]+", surface, flags=re.UNICODE)
            if word is None:
                return False
            return word.group(0).casefold() in cues and (
                token.startswith(_WORD_START_MARKERS) or letter.isupper()
            )

        return _make_vocab_mask(token_strings, output_size, matches)

    question_response_mask = cue_mask(response_cues)
    instruction_response_mask = cue_mask(instruction_cues)

    closers = {"(": ")", "[": "]", '"': '"', "“": "”", "‘": "’"}
    closing_masks = {
        closer: _make_vocab_mask(
            token_strings,
            output_size,
            lambda token, closer=closer: closer in _surface(token),
        )
        for closer in closers.values()
    }
    script_masks = {
        script: _make_vocab_mask(
            token_strings,
            output_size,
            lambda token, script=script: (
                (letter := _first_letter(_surface(token))) is not None
                and _unicode_script(letter) == script
            ),
        )
        for script in _UNICODE_SCRIPTS
    }

    def unmatched_closer(text: str) -> str | None:
        stack: list[tuple[str, str]] = []
        for character in text:
            if character in closers:
                if character in {'"', "“", "‘"} and stack and stack[-1][0] == character:
                    stack.pop()
                else:
                    stack.append((character, closers[character]))
            elif character in closers.values() and stack and stack[-1][1] == character:
                stack.pop()
        return stack[-1][1] if stack else None

    def numeric_continuation(prefix: Prefix) -> torch.Tensor:
        text = _prefix_text(tokenizer, prefix).rstrip()
        if re.search(r"\d[\d,]*(?:\.\d*)?$", text):
            return numeric_mask
        return zero_mask

    def quote_bracket_closure(prefix: Prefix) -> torch.Tensor:
        closer = unmatched_closer(_prefix_text(tokenizer, prefix))
        return closing_masks.get(closer, zero_mask)

    def sentence_start(prefix: Prefix) -> torch.Tensor:
        text = _prefix_text(tokenizer, prefix).rstrip()
        if re.search(r'[.!?]["”’\])]*$', text):
            return sentence_start_mask
        return zero_mask

    def markdown_structure(prefix: Prefix) -> torch.Tensor:
        line = _prefix_text(tokenizer, prefix).rsplit("\n", 1)[-1]
        if re.fullmatch(r"\s*(?:[-*+]|>{1,}|#{1,6}|\d+[.)])\s*", line):
            return word_start_mask
        if not line.strip():
            return markdown_marker_mask
        return zero_mask

    def prompt_intent(prefix: Prefix) -> torch.Tensor:
        text = _prefix_text(tokenizer, prefix)[-512:]
        lowered = text.casefold()
        if "?" in text:
            return question_response_mask
        if re.search(
            r"\b(?:explain|describe|summarize|compare|list|give|name|tell|"
            r"identify|outline|translate|define)\b",
            lowered,
        ):
            return instruction_response_mask
        return zero_mask

    def language_script_continuity(prefix: Prefix) -> torch.Tensor:
        text = _prefix_text(tokenizer, prefix)
        script = next(
            (
                _unicode_script(character)
                for character in reversed(text)
                if character.isalpha() and _unicode_script(character) is not None
            ),
            None,
        )
        if script is None:
            return zero_mask
        return script_masks.get(script, zero_mask)

    tests = {
        "numeric_continuation": numeric_continuation,
        "quote_bracket_closure": quote_bracket_closure,
        "sentence_start": sentence_start,
        "markdown_structure": markdown_structure,
        "prompt_intent": prompt_intent,
        "language_script_continuity": language_script_continuity,
    }
    phrase_pairs = {
        "phrase_not_only_but": ("not only", "but"),
        "phrase_either_or": ("either", "or"),
        "phrase_neither_nor": ("neither", "nor"),
        "phrase_as_soon_as": ("as soon", "as"),
        "phrase_on_the_other_hand": ("on the other", "hand"),
    }
    for name, (source_phrase, next_word) in phrase_pairs.items():
        target_ids = tokenizer.encode(f" {next_word}", add_special_tokens=False)
        if not target_ids or target_ids[0] >= output_size:
            raise ValueError(f"Tokenizer produced no valid token for {next_word!r}.")
        target_mask = zero_mask.clone()
        target_mask[target_ids[0]] = 1
        source_pattern = re.compile(
            rf"(?<!\w){re.escape(source_phrase)}\s*$",
            flags=re.IGNORECASE,
        )

        def phrase_test(
            prefix: Prefix,
            pattern=source_pattern,
            mask=target_mask,
        ) -> torch.Tensor:
            if pattern.search(_prefix_text(tokenizer, prefix).rstrip()):
                return mask
            return zero_mask

        tests[name] = phrase_test

    return tests
