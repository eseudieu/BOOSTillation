from collections import Counter
import logging
import re
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from src.common import device as default_device
from src.metrics.types import ResponsePair


_WORD_PATTERN = re.compile(r"\w+", flags=re.UNICODE)
DEFAULT_SENTENCE_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _require_pairs(pairs: Sequence[ResponsePair]) -> None:
    if not pairs:
        raise ValueError("At least one response pair is required.")


def _word_tokens(text: str) -> list[str]:
    return _WORD_PATTERN.findall(text.casefold())


def mean_response_length_ratio(pairs: Sequence[ResponsePair]) -> float:
    """Return the mean per-prompt student/teacher word-count ratio."""
    _require_pairs(pairs)
    ratios: list[float] = []
    for pair in pairs:
        teacher_length = len(_word_tokens(pair.teacher_response))
        if teacher_length == 0:
            raise ValueError("Teacher responses must contain at least one word.")
        student_length = len(_word_tokens(pair.student_response))
        ratios.append(student_length / teacher_length)
    return sum(ratios) / len(ratios)


def _unigram_f1(teacher_response: str, student_response: str) -> float:
    teacher_tokens = Counter(_word_tokens(teacher_response))
    student_tokens = Counter(_word_tokens(student_response))
    total = sum(teacher_tokens.values()) + sum(student_tokens.values())
    if total == 0:
        return 1.0
    overlap = sum((teacher_tokens & student_tokens).values())
    return 2 * overlap / total


def mean_lexical_overlap(pairs: Sequence[ResponsePair]) -> float:
    """Return mean pairwise unigram F1, with case-insensitive word tokens."""
    _require_pairs(pairs)
    return sum(
        _unigram_f1(pair.teacher_response, pair.student_response)
        for pair in pairs
    ) / len(pairs)


def mean_token_embedding(
    token_embeddings: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Mean-pool token embeddings while excluding masked padding positions."""
    if token_embeddings.ndim != 3:
        raise ValueError("token_embeddings must have shape (batch, tokens, hidden).")
    if attention_mask.shape != token_embeddings.shape[:2]:
        raise ValueError("attention_mask must match the batch and token dimensions.")
    mask = attention_mask.to(
        device=token_embeddings.device, dtype=token_embeddings.dtype
    ).unsqueeze(-1)
    return (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


def mean_cosine_similarity(
    teacher_embeddings: torch.Tensor, student_embeddings: torch.Tensor
) -> float:
    if teacher_embeddings.ndim == 1:
        teacher_embeddings = teacher_embeddings.unsqueeze(0)
    if student_embeddings.ndim == 1:
        student_embeddings = student_embeddings.unsqueeze(0)
    if teacher_embeddings.shape != student_embeddings.shape:
        raise ValueError("Teacher and student embeddings must have matching shapes.")
    if teacher_embeddings.ndim != 2 or teacher_embeddings.shape[0] == 0:
        raise ValueError("Embeddings must have shape (non-empty batch, hidden).")
    return F.cosine_similarity(
        teacher_embeddings.float(), student_embeddings.float(), dim=-1
    ).mean().item()


def mean_sentence_embedding_cosine_similarity(
    pairs: Sequence[ResponsePair],
    *,
    model_name: str = DEFAULT_SENTENCE_EMBEDDING_MODEL,
    batch_size: int = 32,
    max_length: int = 512,
    device: torch.device | str | None = None,
    progress_logger: logging.Logger | None = None,
) -> float:
    """Encode paired responses and return their mean cosine similarity.

    The encoder's last hidden states are mean-pooled using its attention mask.
    """
    _require_pairs(pairs)
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if max_length < 1:
        raise ValueError("max_length must be a positive integer.")

    target_device = torch.device(device) if device is not None else default_device()
    if progress_logger is not None:
        progress_logger.info(
            "Loading embedding model %s on %s for %d response pairs",
            model_name, target_device, len(pairs),
        )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(target_device)
    model.eval()

    teacher_embeddings: list[torch.Tensor] = []
    student_embeddings: list[torch.Tensor] = []
    total_batches = (len(pairs) + batch_size - 1) // batch_size
    progress_interval = max(1, (total_batches + 9) // 10)
    with torch.inference_mode():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            texts = [
                text
                for pair in batch
                for text in (pair.teacher_response, pair.student_response)
            ]
            encoded = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {name: tensor.to(target_device) for name, tensor in encoded.items()}
            pooled = mean_token_embedding(
                model(**encoded).last_hidden_state, encoded["attention_mask"]
            )
            teacher_embeddings.extend(pooled[0::2].cpu().unbind())
            student_embeddings.extend(pooled[1::2].cpu().unbind())
            batch_number = start // batch_size + 1
            if progress_logger is not None and (
                batch_number == 1
                or batch_number == total_batches
                or batch_number % progress_interval == 0
            ):
                progress_logger.info(
                    "Embedding response pairs: %d/%d",
                    min(start + len(batch), len(pairs)), len(pairs),
                )

    return mean_cosine_similarity(
        torch.stack(teacher_embeddings), torch.stack(student_embeddings)
    )
