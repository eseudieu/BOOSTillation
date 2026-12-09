import argparse
import json
import logging
from pathlib import Path
from typing import Any

import torch

from src.metrics.distinguishability.discriminator import (
    DEFAULT_DISCRIMINATOR_MODELS,
    DEFAULT_DISCRIMINATOR_SEEDS,
    evaluate_discriminator_runs,
)
from src.metrics.loss.response import (
    DEFAULT_SENTENCE_EMBEDDING_MODEL,
    mean_lexical_overlap,
    mean_response_length_ratio,
    mean_sentence_embedding_cosine_similarity,
    _word_tokens,
)
from src.metrics.types import load_response_pairs


def evaluate(
    pairs,
    *,
    sentence_embedding_model: str = DEFAULT_SENTENCE_EMBEDDING_MODEL,
    discriminator_models=DEFAULT_DISCRIMINATOR_MODELS,
    seeds=DEFAULT_DISCRIMINATOR_SEEDS,
    epochs: int = 3,
    batch_size: int = 8,
    max_length: int = 512,
    device: torch.device | str | None = None,
    include_discriminator: bool = True,
    progress_logger: logging.Logger | None = None,
) -> dict[str, Any]:
    length_pairs = [pair for pair in pairs if _word_tokens(pair.teacher_response)]
    return {
        "num_pairs": len(pairs),
        "sentence_embedding_cosine_similarity": {
            "model": sentence_embedding_model,
            "mean": mean_sentence_embedding_cosine_similarity(
                pairs,
                model_name=sentence_embedding_model,
                batch_size=batch_size,
                max_length=max_length,
                device=device,
                progress_logger=progress_logger,
            ),
        },
        "response_length_ratio_student_over_teacher": (
            mean_response_length_ratio(length_pairs) if length_pairs else None
        ),
        "response_length_ratio_num_pairs": len(length_pairs),
        "response_length_ratio_excluded_pairs": len(pairs) - len(length_pairs),
        "lexical_overlap_unigram_f1": mean_lexical_overlap(pairs),
        "discriminator": (
            evaluate_discriminator_runs(
                pairs,
                model_names=discriminator_models,
                seeds=seeds,
                epochs=epochs,
                batch_size=batch_size,
                max_length=max_length,
                device=device,
                progress_logger=progress_logger,
            )
            if include_discriminator
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare paired teacher and student responses."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="JSONL with a prompt/messages, teacher_response, and student_response.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the JSON metrics report; prints to stdout otherwise.",
    )
    parser.add_argument(
        "--sentence-embedding-model", default=DEFAULT_SENTENCE_EMBEDDING_MODEL
    )
    parser.add_argument(
        "--discriminator-models",
        nargs="+",
        default=list(DEFAULT_DISCRIMINATOR_MODELS),
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=list(DEFAULT_DISCRIMINATOR_SEEDS)
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args()

    pairs = load_response_pairs(args.input)
    report = evaluate(
        pairs,
        sentence_embedding_model=args.sentence_embedding_model,
        discriminator_models=args.discriminator_models,
        seeds=args.seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    output = json.dumps(report, indent=2)
    if args.output is None:
        print(output)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
