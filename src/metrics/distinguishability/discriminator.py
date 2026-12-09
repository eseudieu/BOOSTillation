from collections.abc import Sequence
import logging
import math
import random
import statistics
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.common import device as default_device
from src.metrics.types import ResponsePair


DEFAULT_DISCRIMINATOR_MODELS = (
    "distilbert/distilbert-base-uncased",
    "FacebookAI/roberta-base",
)
DEFAULT_DISCRIMINATOR_SEEDS = (13, 21, 42)


def binary_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Compute binary ROC AUC using average ranks for tied scores."""
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels and scores must have the same non-zero length.")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("labels must contain only 0 and 1.")
    if any(not math.isfinite(float(score)) for score in scores):
        raise ValueError("scores must all be finite.")

    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("AUC requires at least one positive and one negative label.")

    ordered = sorted(
        ((float(score), label) for score, label in zip(scores, labels)),
        key=lambda item: item[0],
    )
    positive_rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        average_rank = ((index + 1) + end) / 2
        positive_rank_sum += average_rank * sum(
            label for _, label in ordered[index:end]
        )
        index = end

    return (
        positive_rank_sum - positives * (positives + 1) / 2
    ) / (positives * negatives)


def binary_classification_metrics(
    labels: Sequence[int], positive_scores: Sequence[float]
) -> dict[str, float]:
    if len(labels) != len(positive_scores) or not labels:
        raise ValueError("labels and scores must have the same non-zero length.")
    predictions = [int(score >= 0.5) for score in positive_scores]
    accuracy = sum(
        int(label == prediction) for label, prediction in zip(labels, predictions)
    ) / len(labels)
    return {
        "accuracy": accuracy,
        "advantage": accuracy - 0.5,
        "auc": binary_auc(labels, positive_scores),
    }


def _split_by_prompt(
    pairs: Sequence[ResponsePair], test_fraction: float, seed: int
) -> tuple[set[str], set[str]]:
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    prompts = list(dict.fromkeys(pair.source_id or pair.prompt for pair in pairs))
    if len(prompts) < 2:
        raise ValueError("At least two distinct prompts are required.")
    random.Random(seed).shuffle(prompts)
    test_count = min(len(prompts) - 1, max(1, round(len(prompts) * test_fraction)))
    return set(prompts[test_count:]), set(prompts[:test_count])


def evaluate_discriminator(
    pairs: Sequence[ResponsePair],
    *,
    model_name: str,
    seed: int = 42,
    epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    max_length: int = 512,
    test_fraction: float = 0.2,
    device: torch.device | str | None = None,
    progress_logger: logging.Logger | None = None,
) -> dict[str, float]:
    """Train and evaluate a prompt-response teacher/student discriminator.

    Teacher responses receive label 0 and student responses label 1.
    Responses sharing a source ID (or, without one, a prompt) stay together.
    """
    if not pairs:
        raise ValueError("At least one response pair is required.")
    if epochs < 1 or batch_size < 1 or max_length < 1:
        raise ValueError("epochs, batch_size, and max_length must be positive.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    train_prompts, test_prompts = _split_by_prompt(pairs, test_fraction, seed)

    prompt_texts: list[str] = []
    response_texts: list[str] = []
    labels: list[int] = []
    train_indices: list[int] = []
    test_indices: list[int] = []
    for pair in pairs:
        for response, label in (
            (pair.teacher_response, 0),
            (pair.student_response, 1),
        ):
            index = len(labels)
            prompt_texts.append(pair.prompt)
            response_texts.append(response)
            labels.append(label)
            if (pair.source_id or pair.prompt) in train_prompts:
                train_indices.append(index)
            else:
                test_indices.append(index)

    if progress_logger is not None:
        progress_logger.info(
            "Discriminator %s seed %d: tokenizing %d train and %d test responses",
            model_name, seed, len(train_indices), len(test_indices),
        )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoded = tokenizer(
        prompt_texts,
        response_texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_names = list(encoded)
    model_inputs = [encoded[name] for name in input_names]
    label_tensor = torch.tensor(labels, dtype=torch.long)
    tensors = (*model_inputs, label_tensor)
    dataset = TensorDataset(*tensors)
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    test_dataset = torch.utils.data.Subset(dataset, test_indices)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, generator=generator
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    torch.manual_seed(seed)
    if progress_logger is not None:
        progress_logger.info("Discriminator %s seed %d: loading model", model_name, seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    )
    target_device = torch.device(device) if device is not None else default_device()
    model.to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    train_interval = max(1, (len(train_loader) + 9) // 10)
    for epoch in range(epochs):
        model.train()
        for batch_number, batch in enumerate(train_loader, start=1):
            inputs = {
                name: tensor.to(target_device)
                for name, tensor in zip(input_names, batch[:-1])
            }
            batch_labels = batch[-1].to(target_device)
            optimizer.zero_grad(set_to_none=True)
            output = model(**inputs, labels=batch_labels)
            output.loss.backward()
            optimizer.step()
            if progress_logger is not None and (
                batch_number == 1
                or batch_number == len(train_loader)
                or batch_number % train_interval == 0
            ):
                progress_logger.info(
                    "Discriminator %s seed %d: epoch %d/%d, batch %d/%d",
                    model_name, seed, epoch + 1, epochs, batch_number, len(train_loader),
                )

    model.eval()
    actual_labels: list[int] = []
    positive_scores: list[float] = []
    test_interval = max(1, (len(test_loader) + 9) // 10)
    with torch.inference_mode():
        for batch_number, batch in enumerate(test_loader, start=1):
            inputs = {
                name: tensor.to(target_device)
                for name, tensor in zip(input_names, batch[:-1])
            }
            logits = model(**inputs).logits
            positive_scores.extend(
                torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
            )
            actual_labels.extend(batch[-1].tolist())
            if progress_logger is not None and (
                batch_number == 1
                or batch_number == len(test_loader)
                or batch_number % test_interval == 0
            ):
                progress_logger.info(
                    "Discriminator %s seed %d: scoring batch %d/%d",
                    model_name, seed, batch_number, len(test_loader),
                )
    return binary_classification_metrics(actual_labels, positive_scores)


def evaluate_discriminator_runs(
    pairs: Sequence[ResponsePair],
    *,
    model_names: Sequence[str] = DEFAULT_DISCRIMINATOR_MODELS,
    seeds: Sequence[int] = DEFAULT_DISCRIMINATOR_SEEDS,
    epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    max_length: int = 512,
    test_fraction: float = 0.2,
    device: torch.device | str | None = None,
    progress_logger: logging.Logger | None = None,
) -> dict[str, Any]:
    if not model_names or not seeds:
        raise ValueError("At least one discriminator model and seed are required.")
    runs = []
    total_runs = len(model_names) * len(seeds)
    for model_name in model_names:
        for seed in seeds:
            if progress_logger is not None:
                progress_logger.info(
                    "Starting discriminator run %d/%d: %s, seed %d",
                    len(runs) + 1, total_runs, model_name, seed,
                )
            metrics = evaluate_discriminator(
                pairs,
                model_name=model_name,
                seed=seed,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                max_length=max_length,
                test_fraction=test_fraction,
                device=device,
                progress_logger=progress_logger,
            )
            runs.append({"model": model_name, "seed": seed, **metrics})
            if progress_logger is not None:
                progress_logger.info(
                    "Finished discriminator run %d/%d: accuracy=%.4f, auc=%.4f",
                    len(runs), total_runs, metrics["accuracy"], metrics["auc"],
                )
    return {
        "runs": runs,
        "mean_accuracy": statistics.mean(run["accuracy"] for run in runs),
        "mean_advantage": statistics.mean(run["advantage"] for run in runs),
        "mean_auc": statistics.mean(run["auc"] for run in runs),
    }
