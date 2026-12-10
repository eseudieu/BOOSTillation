import argparse
from collections import Counter
from contextlib import redirect_stdout
import hashlib
import inspect
import json
import logging
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
)

from src.boost.tests import (
    CBOWNextTokenTest,
    make_cbow_test,
    make_context_dependent_tests,
    make_frequency_band_tests,
    make_token_category_tests,
    make_word_start_or_punctuation_test,
)
from src.boost.train import BOOSTedModel
from src.common import ROOT, chat_tokens as _chat_tokens, device, load_config
from src.metrics.distinguishability.discriminator import (
    DEFAULT_DISCRIMINATOR_MODELS,
    DEFAULT_DISCRIMINATOR_SEEDS,
)
from src.metrics.evaluate import evaluate
from src.metrics.space.model import checkpoint_size_bytes, model_tensor_size_bytes
from src.metrics.types import ResponsePair
from src.utils import project_to_simplex


_FAMILY_MODELS = {
    "qwen": (
        "config/qwen/teacher.json",
        "config/qwen/sft.json",
        "config/qwen/kl.json",
    ),
    "llama": (
        "config/llama/teacher.json",
        "config/llama/sft.json",
        "config/llama/kl.json",
    ),
}


class _LogWriter:
    def __init__(self, logger: logging.Logger) -> None:
        self.logger = logger
        self.pending = ""

    def write(self, text: str) -> int:
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            if line:
                self.logger.info(line)
        return len(text)

    def flush(self) -> None:
        if self.pending:
            self.logger.info(self.pending)
            self.pending = ""


def _logger(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"boost-eval.{path.stem}")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(message)s")
    file_handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as data_file:
        for line_number, line in enumerate(data_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from error
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} of {path} must be an object.")
            records.append(record)
    if not records:
        raise ValueError(f"No records found in {path}.")
    return records


def _select_records(
    records: list[dict[str, Any]], limit: int, split_name: str
) -> list[dict[str, Any]]:
    if limit > len(records):
        raise ValueError(
            f"{split_name} data has {len(records)} records, cannot select {limit}."
        )
    if limit == len(records):
        return records
    return random.Random(42).sample(records, limit)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as data_file:
        for record in records:
            data_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def _input_signature(
    prompts: list[dict[str, Any]],
    teacher_responses: list[str],
) -> str:
    if len(prompts) != len(teacher_responses):
        raise ValueError("Prompt and teacher-response counts must match.")
    inputs = [
        {
            "id": prompt.get("id"),
            "prompt": prompt["prompt"],
            "teacher_response": teacher_response,
        }
        for prompt, teacher_response in zip(prompts, teacher_responses)
    ]
    payload = json.dumps(
        inputs,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _model_file_signature(model_path: Path) -> list[dict[str, Any]]:
    return [
        {
            "path": str(path.relative_to(model_path)),
            "size": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for path in sorted(model_path.rglob("*"))
        if path.is_file()
    ]


def _read_cached_responses(
    path: Path,
    prompts: list[dict[str, Any]],
    teacher_responses: list[str],
    logger: logging.Logger,
) -> list[str] | None:
    if not path.is_file():
        return None
    try:
        records = _read_jsonl(path)
    except ValueError as error:
        logger.warning("Ignoring invalid cached responses in %s: %s", path, error)
        return None
    if len(records) != len(prompts) or len(prompts) != len(teacher_responses):
        logger.info("Cached responses in %s do not match the current record count.", path)
        return None

    responses = []
    for record, prompt, teacher_response in zip(
        records, prompts, teacher_responses
    ):
        if (
            record.get("id") != prompt.get("id")
            or record.get("prompt") != prompt.get("prompt")
            or record.get("teacher_response") != teacher_response
            or not isinstance(record.get("student_response"), str)
        ):
            logger.info("Cached responses in %s do not match current inputs.", path)
            return None
        responses.append(record["student_response"])
    return responses


def _messages_text(messages: list[dict[str, str]]) -> str:
    return "\n".join(f"{message['role']}: {message['content']}" for message in messages)


def _prepare_training_records(
    records: list[dict[str, Any]], tokenizer: Any, max_prompt_length: int
) -> tuple[list[dict[str, Any]], list[list[int]], list[list[int]]]:
    prompts = []
    sequences = []
    prefixes = []
    for record in records:
        messages = record.get("messages")
        completion = record.get("completion")
        if not isinstance(messages, list) or not isinstance(completion, str):
            raise ValueError("Training records require messages and completion fields.")
        prompt_ids = _chat_tokens(
            tokenizer, messages, add_generation_prompt=True
        )
        conversation_ids = _chat_tokens(
            tokenizer,
            [*messages, {"role": "assistant", "content": completion}],
            add_generation_prompt=False,
        )
        if conversation_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError(
                f"Generation prompt is not a prefix of completed conversation "
                f"for record {record.get('id')}."
            )
        completion_ids = conversation_ids[len(prompt_ids) :]
        if not prompt_ids or not completion_ids:
            raise ValueError(
                f"Training record {record.get('id')} has an empty tokenized prompt "
                "or completion."
            )
        sequences.append(completion_ids)
        prefixes.append(prompt_ids[-max_prompt_length:])
        prompts.append(
            {
                "id": record.get("id"),
                "messages": messages,
                "prompt": _messages_text(messages),
                "teacher_response": completion,
            }
        )
    return prompts, sequences, prefixes


def _prompt_token_sequences(
    records: list[dict[str, Any]], tokenizer: Any, max_prompt_length: int
) -> list[list[int]]:
    sequences = []
    for record in records:
        messages = record.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Test prompt records require a non-empty messages list.")
        token_ids = _chat_tokens(tokenizer, messages, add_generation_prompt=True)
        if not token_ids:
            raise ValueError(f"Test prompt {record.get('id')} tokenized to an empty input.")
        sequences.append(token_ids[-max_prompt_length:])
    return sequences


def _model_logits(model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor):
    kwargs: dict[str, int] = {}
    parameters = inspect.signature(model.forward).parameters
    if "logits_to_keep" in parameters:
        kwargs["logits_to_keep"] = 1
    elif "num_logits_to_keep" in parameters:
        kwargs["num_logits_to_keep"] = 1
    return model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        **kwargs,
    ).logits[:, -1, :]


def _next_token_distributions(
    model: Any,
    prefixes: list[list[int]],
    logger: logging.Logger,
) -> list[torch.Tensor]:
    model_device = next(model.parameters()).device
    distributions = []
    model.eval()
    with torch.inference_mode():
        for index, prefix in enumerate(prefixes, start=1):
            input_ids = torch.tensor(prefix, dtype=torch.long, device=model_device).unsqueeze(0)
            attention_mask = torch.ones_like(input_ids)
            logits = _model_logits(model, input_ids, attention_mask)
            distributions.append(torch.softmax(logits[0].float(), dim=-1).cpu())
            if index % 100 == 0:
                logger.info("Computed next-token distributions for %d/%d prefixes", index, len(prefixes))
    return distributions


def _load_augmented_prefix_groups(
    path: Path,
    records: list[dict[str, Any]],
    prompt_prefixes: list[list[int]],
    completion_sequences: list[list[int]],
    *,
    k: int,
    eos_token_id: int,
) -> list[list[list[int]]]:
    groups_by_id: dict[str, list[dict[str, Any]]] = {}
    for row in _read_jsonl(path):
        source_id = row.get("source_id")
        if not isinstance(source_id, str):
            raise ValueError(f"Invalid source_id in {path}.")
        groups_by_id.setdefault(source_id, []).append(row)

    groups = []
    for record, prompt, completion in zip(
        records, prompt_prefixes, completion_sequences, strict=True
    ):
        source_id = record["id"]
        rows = groups_by_id.get(source_id, [])
        if len(rows) != k + 1:
            raise ValueError(f"{path}: expected {k + 1} prefixes for {source_id}.")
        try:
            eos_offset = completion.index(eos_token_id)
        except ValueError as error:
            raise ValueError(f"{source_id} has no end-of-response token.") from error
        offsets = [row.get("teacher_prefix_length") for row in rows]
        if any(not isinstance(offset, int) or isinstance(offset, bool) for offset in offsets):
            raise ValueError(f"{path}: invalid prefix offsets for {source_id}.")
        if len(set(offsets)) != k + 1 or 0 not in offsets:
            raise ValueError(f"{path}: duplicate or missing offsets for {source_id}.")
        group = []
        for row in sorted(rows, key=lambda value: value["teacher_prefix_length"]):
            offset = row["teacher_prefix_length"]
            if not 0 <= offset <= eos_offset:
                raise ValueError(f"{path}: invalid prefix offset for {source_id}.")
            prefix = prompt + completion[:offset]
            if (
                row.get("input_ids") != prefix
                or row.get("target_token_id") != completion[offset]
            ):
                raise ValueError(
                    f"{path}: prefix or target no longer matches source {source_id}."
                )
            group.append(prefix)
        groups.append(group)
    return groups


def _grouped_next_token_distributions(
    model: Any,
    groups: list[list[list[int]]],
    logger: logging.Logger,
) -> list[torch.Tensor]:
    model_device = next(model.parameters()).device
    parameters = inspect.signature(model.forward).parameters
    distributions = []
    model.eval()
    with torch.inference_mode():
        for index, group in enumerate(groups, start=1):
            if not group or any(not prefix for prefix in group):
                raise ValueError("Each prefix group must contain non-empty prefixes.")
            longest = max(group, key=len)
            if any(longest[: len(prefix)] != prefix for prefix in group):
                raise ValueError("Grouped prefixes must share the same token sequence.")
            positions = torch.tensor(
                [len(prefix) - 1 for prefix in group],
                dtype=torch.long,
                device=model_device,
            )
            input_ids = torch.tensor(
                longest, dtype=torch.long, device=model_device
            ).unsqueeze(0)
            kwargs: dict[str, Any] = {}
            if "logits_to_keep" in parameters:
                kwargs["logits_to_keep"] = positions
            if "use_cache" in parameters:
                kwargs["use_cache"] = False
            logits = model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                **kwargs,
            ).logits
            if "logits_to_keep" not in kwargs:
                logits = logits.index_select(1, positions)
            if logits.shape[1] != len(group):
                raise RuntimeError("Model did not return one logit row per prefix.")
            probabilities = torch.softmax(logits[0].float(), dim=-1).cpu()
            distributions.extend(probabilities.unbind(0))
            if index % 100 == 0:
                logger.info(
                    "Computed grouped next-token distributions for %d/%d records",
                    index,
                    len(groups),
                )
    return distributions


def _teacher_forced_examples(
    records: list[dict[str, Any]],
    tokenizer: Any,
    max_prompt_length: int,
) -> list[dict[str, Any]]:
    examples = []
    for record in records:
        messages = record.get("messages")
        completion = record.get("completion")
        if not isinstance(messages, list) or not isinstance(completion, str):
            raise ValueError(
                "Teacher-forced records require messages and completion fields."
            )
        prompt_ids = _chat_tokens(tokenizer, messages, add_generation_prompt=True)
        conversation_ids = _chat_tokens(
            tokenizer,
            [*messages, {"role": "assistant", "content": completion}],
            add_generation_prompt=False,
        )
        if conversation_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError(
                f"Generation prompt is not a prefix of completed conversation "
                f"for record {record.get('id')}."
            )
        target_ids = conversation_ids[len(prompt_ids) :]
        if not prompt_ids or not target_ids:
            raise ValueError(
                f"Teacher-forced record {record.get('id')} has an empty tokenized "
                "prompt or completion."
            )
        prompt_ids = prompt_ids[-max_prompt_length:]
        examples.append(
            {
                "id": record.get("id"),
                "input_ids": [*prompt_ids, *target_ids[:-1]],
                "prompt_token_count": len(prompt_ids),
                "target_token_ids": target_ids,
            }
        )
    return examples


def _teacher_forced_signature(examples: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for example in examples:
        digest.update(
            json.dumps(
                (
                    example["id"],
                    example["input_ids"],
                    example["prompt_token_count"],
                    example["target_token_ids"],
                ),
                separators=(",", ":"),
            ).encode("utf-8")
        )
    return digest.hexdigest()


def _boost_signature(
    updates: list[tuple[int, float]],
    test_names: list[str],
    cbow_test: Any | None,
) -> str:
    digest = hashlib.sha256(
        json.dumps(
            {"updates": updates, "test_names": test_names},
            separators=(",", ":"),
        ).encode("utf-8")
    )
    if cbow_test is not None:
        for name, tensor in sorted(cbow_test.model.state_dict().items()):
            digest.update(name.encode("utf-8"))
            digest.update(
                tensor.detach().cpu().contiguous().numpy().tobytes()
            )
    return digest.hexdigest()


def _target_token_logits(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    target_count: int,
) -> torch.Tensor:
    kwargs: dict[str, Any] = {}
    parameters = inspect.signature(model.forward).parameters
    if "logits_to_keep" in parameters:
        kwargs["logits_to_keep"] = target_count
    elif "num_logits_to_keep" in parameters:
        kwargs["num_logits_to_keep"] = target_count
    if "position_ids" in parameters:
        position_ids = attention_mask.long().cumsum(dim=-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)
        kwargs["position_ids"] = position_ids
    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        **kwargs,
    ).logits
    if logits.shape[1] < target_count:
        raise RuntimeError(
            f"Model returned {logits.shape[1]} logit positions for "
            f"{target_count} teacher-forced target tokens."
        )
    return logits[:, -target_count:, :]


def _save_token_distributions(
    model: Any,
    examples: list[dict[str, Any]],
    output_path: Path,
    *,
    metadata: dict[str, Any],
    pad_token_id: int,
    batch_size: int,
    logger: logging.Logger,
    tests: list[Any] | None = None,
    updates: list[tuple[int, float]] | None = None,
) -> None:
    if not examples:
        raise ValueError("Cannot save token distributions for an empty split.")
    if batch_size < 1:
        raise ValueError("Distribution batch size must be positive.")
    if updates is not None and tests is None:
        raise ValueError("BOOST distributions require the BOOST test functions.")

    output_size = model.get_output_embeddings().weight.shape[0]
    position_count = sum(len(example["target_token_ids"]) for example in examples)
    cache_metadata = {
        **metadata,
        "format_version": 1,
        "dtype": "float16",
        "value_format": "probability",
        "vocab_size": output_size,
        "position_count": position_count,
        "teacher_forced_signature": _teacher_forced_signature(examples),
    }
    index_path = output_path.with_suffix(".index.json")
    if output_path.is_file() and index_path.is_file():
        try:
            saved_index = json.loads(index_path.read_text(encoding="utf-8"))
            saved_array = np.load(output_path, mmap_mode="r")
        except (
            OSError,
            EOFError,
            UnicodeDecodeError,
            ValueError,
            json.JSONDecodeError,
        ) as error:
            logger.warning(
                "Could not reuse token distributions at %s: %s",
                output_path,
                error,
            )
        else:
            cache_matches = (
                isinstance(saved_index, dict)
                and saved_index.get("metadata") == cache_metadata
                and saved_array.shape == (position_count, output_size)
                and saved_array.dtype == np.float16
            )
            del saved_array
            if cache_matches:
                logger.info("Reusing cached token distributions: %s", output_path)
                return
            logger.info("Token-distribution metadata changed; recomputing %s", output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    expected_bytes = position_count * output_size * np.dtype(np.float16).itemsize
    free_bytes = shutil.disk_usage(output_path.parent).free
    if free_bytes < expected_bytes:
        raise OSError(
            f"Insufficient disk space for {output_path}: need "
            f"{expected_bytes:,} bytes, have {free_bytes:,} bytes."
        )

    index_records = []
    offset = 0
    for example in examples:
        target_ids = example["target_token_ids"]
        index_records.append(
            {
                "id": example["id"],
                "offset": offset,
                "length": len(target_ids),
                "target_token_ids": target_ids,
            }
        )
        offset += len(target_ids)

    temporary_path = output_path.with_suffix(output_path.suffix + ".partial")
    model_device = next(model.parameters()).device
    array = np.lib.format.open_memmap(
        temporary_path,
        mode="w+",
        dtype=np.float16,
        shape=(position_count, output_size),
    )
    cursor = 0
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(examples), batch_size):
                batch = examples[start : start + batch_size]
                max_input_length = max(len(example["input_ids"]) for example in batch)
                max_target_count = max(
                    len(example["target_token_ids"]) for example in batch
                )
                input_ids = torch.full(
                    (len(batch), max_input_length),
                    pad_token_id,
                    dtype=torch.long,
                    device=model_device,
                )
                attention_mask = torch.zeros_like(input_ids)
                for row, example in enumerate(batch):
                    sequence = torch.tensor(
                        example["input_ids"],
                        dtype=torch.long,
                        device=model_device,
                    )
                    input_ids[row, -len(sequence) :] = sequence
                    attention_mask[row, -len(sequence) :] = 1

                logits = _target_token_logits(
                    model,
                    input_ids,
                    attention_mask,
                    max_target_count,
                )
                batch_probabilities = torch.softmax(logits.float(), dim=-1)
                del logits
                probability_rows = []
                for row, example in enumerate(batch):
                    target_ids = example["target_token_ids"]
                    target_offset = max_target_count - len(target_ids)
                    for target_index in range(len(target_ids)):
                        probabilities = batch_probabilities[
                            row,
                            target_offset + target_index,
                        ]
                        if updates is not None:
                            prefix_ids = example["input_ids"][
                                : example["prompt_token_count"] + target_index
                            ]
                            prefix_tensor = torch.tensor(
                                prefix_ids,
                                dtype=torch.long,
                            ).unsqueeze(0)
                            probabilities = _apply_updates(
                                probabilities,
                                {
                                    "input_ids": prefix_tensor,
                                    "attention_mask": torch.ones_like(prefix_tensor),
                                },
                                tests,
                                updates,
                            )
                        probability_rows.append(probabilities)
                batch_values = (
                    torch.stack(probability_rows)
                    .to(device="cpu", dtype=torch.float16)
                    .numpy()
                )
                array[cursor : cursor + len(batch_values)] = batch_values
                cursor += len(batch_values)
                del batch_probabilities, probability_rows, batch_values
                logger.info(
                    "Saved %d/%d %s token-distribution examples",
                    min(start + len(batch), len(examples)),
                    len(examples),
                    metadata.get("variant", "model"),
                )
        array.flush()
    finally:
        del array

    temporary_path.replace(output_path)
    temporary_index = index_path.with_suffix(index_path.suffix + ".partial")
    temporary_index.write_text(
        json.dumps(
            {
                "metadata": cache_metadata,
                "shape": [position_count, output_size],
                "records": index_records,
            },
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    temporary_index.replace(index_path)
    logger.info(
        "Wrote %s token distributions: %d x %d FP16 values (%d bytes)",
        metadata.get("variant", "model"),
        position_count,
        output_size,
        expected_bytes,
    )


def _generate_responses(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    *,
    max_prompt_length: int,
    max_new_tokens: int,
    batch_size: int,
    logger: logging.Logger,
    generation_label: str,
    boosted_model: BOOSTedModel | None = None,
    tests: list[Any] | None = None,
) -> list[str]:
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    rendered = [
        tokenizer.apply_chat_template(
            record["messages"],
            tokenize=False,
            add_generation_prompt=True,
        )
        for record in records
    ]
    responses: list[str] = []
    for start in range(0, len(records), batch_size):
        batch_text = rendered[start : start + batch_size]
        encoded = tokenizer(
            batch_text,
            padding=True,
            truncation=True,
            max_length=max_prompt_length,
            return_tensors="pt",
        )
        model_device = next(model.parameters()).device
        encoded = {name: tensor.to(model_device) for name, tensor in encoded.items()}
        processors = None
        if boosted_model is not None:
            if tests is None:
                raise ValueError("BOOST tests are required for boosted generation.")
            processors = LogitsProcessorList(
                [
                    _BoostLogitsProcessor(
                        boosted_model.W,
                        tests,
                        encoded["attention_mask"].detach().cpu(),
                    )
                ]
            )
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                logits_processor=processors,
            )
        prompt_width = encoded["input_ids"].shape[1]
        responses.extend(
            tokenizer.batch_decode(
                generated[:, prompt_width:],
                skip_special_tokens=True,
            )
        )
        logger.info(
            "Generated %d/%d %s responses",
            min(start + len(batch_text), len(records)),
            len(records),
            generation_label,
        )
    return responses


def _apply_updates(
    probabilities: torch.Tensor,
    prefix: dict[str, torch.Tensor],
    tests: list[Any],
    updates: list[tuple[int, float]],
) -> torch.Tensor:
    directions = {}
    for test_index in {index for index, _ in updates}:
        values = torch.as_tensor(
            tests[test_index](prefix),
            device=probabilities.device,
            dtype=torch.float32,
        )
        if values.shape != probabilities.shape:
            raise ValueError("BOOST test output does not match model vocabulary.")
        norm = torch.linalg.vector_norm(values)
        directions[test_index] = values / norm if norm > 0 else values
    result = probabilities
    for test_index, signed_step in updates:
        result = result + signed_step * directions[test_index]
    return project_to_simplex(result)


class _BoostLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        updates: list[tuple[int, float]],
        tests: list[Any],
        initial_attention_mask: torch.Tensor,
    ) -> None:
        self.updates = updates
        self.tests = tests
        self.initial_attention_mask = initial_attention_mask
        self.prompt_width = initial_attention_mask.shape[1]

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        processed = scores.float().clone()
        generated_tokens = input_ids.shape[1] - self.prompt_width
        for row in range(input_ids.shape[0]):
            attention_mask = torch.cat(
                (
                    self.initial_attention_mask[row],
                    torch.ones(generated_tokens, dtype=torch.long),
                )
            ).unsqueeze(0)
            prefix = {
                "input_ids": input_ids[row : row + 1].detach().cpu(),
                "attention_mask": attention_mask,
            }
            probabilities = torch.softmax(scores[row].float(), dim=-1)
            probabilities = _apply_updates(
                probabilities,
                prefix,
                self.tests,
                self.updates,
            )
            processed[row] = probabilities.clamp_min(
                torch.finfo(probabilities.dtype).tiny
            ).log()
        return processed


def _build_tests(
    tokenizer: Any,
    sequences: list[list[int]],
    output_size: int,
    training_device: torch.device,
    *,
    include_cbow: bool = True,
    include_context_dependent: bool = True,
    pretrained_cbow: CBOWNextTokenTest | None = None,
) -> tuple[list[str], list[Any], Any | None]:
    frequencies = Counter(token_id for sequence in sequences for token_id in sequence)
    frequency_values = [frequencies.get(token_id, 0) for token_id in range(output_size)]
    tests_by_group = [
        make_token_category_tests(tokenizer, output_size),
        make_frequency_band_tests(frequency_values, output_size),
    ]
    if include_context_dependent:
        tests_by_group.append(make_context_dependent_tests(tokenizer, output_size))
    names: list[str] = []
    tests: list[Any] = []
    for group in tests_by_group:
        names.extend(group)
        tests.extend(group.values())
    names.append("word_start_or_punctuation")
    tests.append(make_word_start_or_punctuation_test(tokenizer, output_size))
    cbow_test = None
    if include_cbow:
        cbow_test = (
            pretrained_cbow if pretrained_cbow is not None else make_cbow_test(
                sequences,
                output_size,
                top_k=min(32, output_size),
                epochs=1,
                seed=42,
                device=training_device,
            )
        )
        names.append("cbow_top_32")
        tests.append(cbow_test)
    return names, tests, cbow_test


def _pair_records(
    prompts: list[dict[str, Any]],
    teacher_responses: list[str],
    student_responses: list[str],
) -> list[dict[str, Any]]:
    return [
        {
            "id": prompt.get("id"),
            "prompt": prompt["prompt"],
            "teacher_response": teacher_response,
            "student_response": student_response,
        }
        for prompt, teacher_response, student_response in zip(
            prompts, teacher_responses, student_responses
        )
    ]


def _response_pairs(records: list[dict[str, Any]]) -> list[ResponsePair]:
    return [
        ResponsePair(
            prompt=record["prompt"],
            teacher_response=record["teacher_response"],
            student_response=record["student_response"],
            source_id=record.get("source_id"),
        )
        for record in records
    ]


def _evaluate_split(
    logger: logging.Logger,
    records: list[dict[str, Any]],
    split_name: str,
    model_state: str,
    *,
    discriminator_models: tuple[str, ...],
    seeds: tuple[int, ...],
    device_name: torch.device,
    include_discriminator: bool = True,
    cache_path: Path | None = None,
    cache_read_path: Path | None = None,
) -> dict[str, Any]:
    signature_data = {
        "records": records,
        "discriminator_models": discriminator_models,
        "seeds": seeds,
        "include_discriminator": include_discriminator,
        "device": str(device_name),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "evaluation_source_hash": hashlib.sha256(
            b"".join(
                (ROOT / path).read_bytes()
                for path in (
                    "src/metrics/evaluate.py",
                    "src/metrics/loss/response.py",
                    "src/metrics/distinguishability/discriminator.py",
                    "src/metrics/types.py",
                )
            )
        ).hexdigest(),
    }
    signature = hashlib.sha256(
        json.dumps(signature_data, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if cache_path is not None:
        cache_path = cache_path.with_name(f"{cache_path.stem}_{signature}.json")
    if cache_read_path is not None:
        cache_read_path = cache_read_path.with_name(
            f"{cache_read_path.stem}_{signature}.json"
        )
    for candidate in dict.fromkeys((cache_path, cache_read_path)):
        if candidate is None or not candidate.is_file():
            continue
        try:
            cached = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            logger.warning("Cannot read cached baseline metrics %s: %s", candidate, error)
        else:
            if (
                isinstance(cached, dict)
                and cached.get("signature") == signature
                and isinstance(cached.get("metrics"), dict)
            ):
                logger.info("Reusing cached %s/%s metrics.", split_name, model_state)
                if cache_path is not None and candidate != cache_path:
                    cache_path.write_text(json.dumps(cached, indent=2) + "\n", encoding="utf-8")
                return cached["metrics"]
    logger.info(
        "Evaluating %s/%s on %d prompts (discriminators=%s, seeds=%s)",
        split_name,
        model_state,
        len(records),
        discriminator_models,
        seeds,
    )
    if not include_discriminator:
        logger.info("Discriminator evaluation is disabled for this run.")
    metrics = evaluate(
        _response_pairs(records),
        discriminator_models=discriminator_models,
        seeds=seeds,
        device=device_name,
        include_discriminator=include_discriminator,
        progress_logger=logger,
    )
    if cache_path is not None:
        cache_path.write_text(
            json.dumps({"signature": signature, "metrics": metrics}, indent=2) + "\n",
            encoding="utf-8",
        )
    logger.info(
        "%s/%s metrics:\n%s",
        split_name,
        model_state,
        json.dumps(metrics, indent=2),
    )
    return metrics


def _format_presentation_summary(
    family: str,
    technique: str,
    metrics: dict[str, Any],
) -> str:
    resources = metrics["resources"]
    latency = metrics["inference_latency"]
    lines = [
        f"PRESENTATION SUMMARY: {family.upper()} / {technique.upper()}",
        (
            f"BOOST: converged={resources['boost_converged']}, "
            f"updates={resources['boost_updates']}, "
            f"fit_time={resources['boost_training_seconds']:.2f}s, "
            f"adapter={resources['adapter_bytes'] / 1_000_000:.1f} MB"
        ),
    ]
    if "pre_boost" in latency:
        lines.append(
            f"Latency: {latency['pre_boost']['mean_milliseconds_per_input']:.1f} -> "
            f"{latency['post_boost']['mean_milliseconds_per_input']:.1f} ms/input "
            f"(change {latency['latency_change_percent']:+.1f}%)"
        )
    else:
        lines.append(f"Latency: not measured ({latency['note']})")
    metric_labels = (
        ("sentence_embedding_cosine_similarity", "embedding cosine"),
        ("lexical_overlap_unigram_f1", "unigram F1"),
        ("response_length_ratio_student_over_teacher", "length ratio"),
    )
    for split_name, heading in (
        ("train", "TRAIN"),
        ("test", "HELD-OUT TEST"),
    ):
        baseline = metrics[f"{split_name}_nonboosted"]
        boosted = metrics[f"{split_name}_boosted"]
        lines.append(f"{heading} (nonboosted -> boosted):")
        for key, label in metric_labels:
            baseline_value = baseline[key]
            boosted_value = boosted[key]
            if isinstance(baseline_value, dict):
                baseline_value = baseline_value["mean"]
                boosted_value = boosted_value["mean"]
            lines.append(
                f"  {label}: {baseline_value:.4f} -> {boosted_value:.4f} "
                f"(change {boosted_value - baseline_value:+.4f})"
            )
        if baseline["discriminator"] is None or boosted["discriminator"] is None:
            lines.append("  discriminator: not measured")
            continue
        for key, label in (
            ("mean_accuracy", "discriminator accuracy"),
            ("mean_auc", "discriminator AUC"),
        ):
            baseline_value = baseline["discriminator"][key]
            boosted_value = boosted["discriminator"][key]
            lines.append(
                f"  {label}: {baseline_value:.4f} -> {boosted_value:.4f} "
                f"(change {boosted_value - baseline_value:+.4f}; 0.5000=chance)"
            )
    return "\n".join(lines)


def _load_teacher_test_references(
    family: str,
    test_records: list[dict[str, Any]],
    tokenizer: Any,
    teacher_model: Any,
    output_root: Path,
    *,
    max_prompt_length: int,
    max_new_tokens: int,
    batch_size: int,
    logger: logging.Logger,
    baseline_output_root: Path | None = None,
) -> list[str]:
    test_ids = [str(record["id"]) for record in test_records]
    cached: dict[str, str] = {}
    cached_paths = [
        ROOT / "results" / "teacher_similarity" / family / "teacher_reference.jsonl",
    ]
    if baseline_output_root is not None:
        cached_paths.append(
            baseline_output_root / "teacher_references" / f"{family}_test.jsonl"
        )
    cached_paths.append(output_root / "teacher_references" / f"{family}_test.jsonl")
    messages_by_id = {str(record["id"]): record["messages"] for record in test_records}
    for cached_path in cached_paths:
        if cached_path.is_file():
            for record in _read_jsonl(cached_path):
                response = record.get("completion")
                identifier = str(record.get("id"))
                if (
                    isinstance(response, str)
                    and identifier in messages_by_id
                    and record.get("messages") == messages_by_id[identifier]
                ):
                    cached[identifier] = response
    if all(identifier in cached for identifier in test_ids):
        logger.warning(
            "Reusing %d teacher references after prompt validation; "
            "their generation settings are unverified.",
            len(test_ids),
        )
        responses = [cached[identifier] for identifier in test_ids]
    else:
        logger.info("Generating teacher references for %d test prompts", len(test_records))
        responses = _generate_responses(
            teacher_model,
            tokenizer,
            test_records,
            max_prompt_length=max_prompt_length,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            logger=logger,
            generation_label="teacher-reference test",
        )
    reference_records = [
        {
            "id": record["id"],
            "messages": record["messages"],
            "completion": response,
        }
        for record, response in zip(test_records, responses)
    ]
    _write_jsonl(output_root / "teacher_references" / f"{family}_test.jsonl", reference_records)
    return responses


def _run_combination(
    family: str,
    technique: str,
    output_root: Path,
    logger: logging.Logger,
    train_prompts: list[dict[str, Any]],
    train_sequences: list[list[int]],
    train_prefixes: list[list[int]],
    test_records: list[dict[str, Any]],
    test_prefixes: list[list[int]],
    train_teacher_responses: list[str],
    test_teacher_responses: list[str],
    tokenizer: Any,
    tests: list[Any],
    test_names: list[str],
    cbow_test: Any | None,
    *,
    model_config_path: str,
    max_prompt_length: int,
    max_new_tokens: int,
    batch_size: int,
    max_updates: int,
    epsilon: float,
    training_device: torch.device,
    discriminator_models: tuple[str, ...],
    seeds: tuple[int, ...],
    regenerate_nonboosted: bool,
    distribution_examples: dict[str, list[dict[str, Any]]] | None,
    boost_prefix_groups: list[list[list[int]]] | None,
    skip_discriminators: bool,
    baseline_output_root: Path | None,
    boost_only: bool = False,
) -> dict[str, Any]:
    logger.info(
        "Starting %s/%s with %d BOOST prefixes, %d training records, and %d test prompts",
        family,
        technique,
        len(train_prefixes),
        len(train_prompts),
        len(test_records),
    )
    config = load_config(ROOT / model_config_path)
    model_path = ROOT / config["output_dir"]
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
    ).to(training_device)
    model.eval()
    output_size = model.get_output_embeddings().weight.shape[0]
    if output_size < len(tokenizer):
        raise ValueError(
            f"{family}/{technique} output size {output_size} is smaller than "
            f"tokenizer size {len(tokenizer)}."
        )
    if output_size != teacher_distributions_by_family[family][0].numel():
        raise ValueError(
            f"{family}/{technique} output size differs from teacher distributions."
        )

    artifact_dir = output_root / family / technique
    artifact_dir.mkdir(parents=True, exist_ok=True)
    baseline_test_prompts = [
        {"id": record["id"], "prompt": _messages_text(record["messages"])}
        for record in test_records
    ]
    baseline_manifest = {
        "version": 1,
        "family": family,
        "technique": technique,
        "model_path": str(model_path.resolve()),
        "model_files": _model_file_signature(model_path),
        "max_prompt_length": max_prompt_length,
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
        "train_input_signature": _input_signature(
            train_prompts, train_teacher_responses
        ),
        "test_input_signature": _input_signature(
            baseline_test_prompts, test_teacher_responses
        ),
    }
    baseline_source_dir = (
        baseline_output_root / family / technique
        if baseline_output_root is not None
        else artifact_dir
    )
    if not boost_only and baseline_output_root is not None and not baseline_source_dir.is_dir():
        raise FileNotFoundError(f"Baseline source directory does not exist: {baseline_source_dir}")
    manifest_path = baseline_source_dir / "baseline_manifest.json"
    manifest_matches = False
    unverified_legacy = False
    if boost_only:
        logger.info("BOOST-only mode: skipping response generation and evaluation.")
    elif regenerate_nonboosted:
        logger.info("Regenerating non-BOOST responses as requested.")
    elif manifest_path.is_file():
        try:
            saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            logger.warning(
                "Ignoring invalid baseline cache manifest %s: %s",
                manifest_path,
                error,
            )
        else:
            if isinstance(saved_manifest, dict):
                unverified_legacy = saved_manifest.pop("unverified_legacy", False) is True
            manifest_matches = saved_manifest == baseline_manifest
            if not manifest_matches:
                logger.info(
                    "Baseline cache metadata changed; regenerating non-BOOST responses."
                )

    baseline_train_path = baseline_source_dir / "train_nonboosted.jsonl"
    baseline_test_path = baseline_source_dir / "test_nonboosted.jsonl"
    if boost_only:
        baseline_train = []
        baseline_test = []
    elif regenerate_nonboosted or (manifest_path.is_file() and not manifest_matches):
        baseline_train = None
        baseline_test = None
    else:
        baseline_train = _read_cached_responses(
            baseline_train_path,
            train_prompts,
            train_teacher_responses,
            logger,
        )
        baseline_test = _read_cached_responses(
            baseline_test_path,
            baseline_test_prompts,
            test_teacher_responses,
            logger,
        )
        if (not manifest_path.is_file() or unverified_legacy) and (
            baseline_train is not None or baseline_test is not None
        ):
            unverified_legacy = True
            logger.warning(
                "Reusing legacy non-BOOST responses after input validation; "
                "generation settings are unverified. Use --regenerate-nonboosted "
                "if the checkpoint or generation settings changed."
            )

    baseline_train_generated = baseline_train is None
    if baseline_train is None:
        baseline_train = _generate_responses(
            model,
            tokenizer,
            train_prompts,
            max_prompt_length=max_prompt_length,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            logger=logger,
            generation_label="nonboosted train",
        )
    elif not boost_only:
        logger.info("Reusing %d cached non-BOOST train responses.", len(baseline_train))
    baseline_test_generated = baseline_test is None
    if baseline_test is None:
        baseline_test = _generate_responses(
            model,
            tokenizer,
            test_records,
            max_prompt_length=max_prompt_length,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            logger=logger,
            generation_label="nonboosted test",
        )
    elif not boost_only:
        logger.info("Reusing %d cached non-BOOST test responses.", len(baseline_test))

    baseline_train_records = _pair_records(
        train_prompts, train_teacher_responses, baseline_train
    )
    baseline_test_records = _pair_records(
        baseline_test_prompts, test_teacher_responses, baseline_test
    )
    if not boost_only and (baseline_train_generated or baseline_source_dir != artifact_dir):
        _write_jsonl(artifact_dir / "train_nonboosted.jsonl", baseline_train_records)
    if not boost_only and (baseline_test_generated or baseline_source_dir != artifact_dir):
        _write_jsonl(artifact_dir / "test_nonboosted.jsonl", baseline_test_records)
    if baseline_train_generated and baseline_test_generated:
        unverified_legacy = False
    if not boost_only:
        (artifact_dir / "baseline_manifest.json").write_text(
            json.dumps(
                {**baseline_manifest, "unverified_legacy": True}
                if unverified_legacy
                else baseline_manifest,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    logger.info("Computing %d student target distributions", len(train_prefixes))
    student_distributions = (
        _grouped_next_token_distributions(model, boost_prefix_groups, logger)
        if boost_prefix_groups is not None
        else _next_token_distributions(model, train_prefixes, logger)
    )
    boost_data = []
    for prefix, student_probability, teacher_probability in zip(
        train_prefixes, student_distributions, teacher_distributions_by_family[family],
        strict=True,
    ):
        prefix_tensor = torch.tensor(prefix, dtype=torch.long).unsqueeze(0)
        boost_data.append(
            {
                "input_ids": prefix_tensor,
                "attention_mask": torch.ones_like(prefix_tensor),
                "p0": student_probability,
                "p_star": teacher_probability,
            }
        )
    del student_distributions

    booster = BOOSTedModel(
        p_0=lambda data: data["p0"].to(training_device),
        dataloader=boost_data,
        F=tests,
        eps=epsilon,
        p_star=lambda data: data["p_star"],
        audit_seed=42,
    )
    started_at = torch.cuda.Event(enable_timing=True) if training_device.type == "cuda" else None
    if started_at is not None:
        ended_at = torch.cuda.Event(enable_timing=True)
        started_at.record()
    else:
        from time import perf_counter

        wall_started = perf_counter()
        ended_at = None
    converged = True
    with redirect_stdout(_LogWriter(logger)):
        try:
            boost_seconds = booster.BOOST(
                max_updates=max_updates,
                log_interval=max(1, max_updates // 20),
            )
        except RuntimeError as error:
            if f"did not converge within {max_updates} updates" not in str(error):
                raise
            converged = False
            if ended_at is not None:
                ended_at.record()
                torch.cuda.synchronize(training_device)
                boost_seconds = started_at.elapsed_time(ended_at) / 1000
            else:
                boost_seconds = perf_counter() - wall_started
            logger.warning("%s", error)
    logger.info(
        "BOOST finished: converged=%s updates=%d elapsed_seconds=%.3f",
        converged,
        len(booster.W),
        boost_seconds,
    )
    update_counts = Counter(test_names[index] for index, _ in booster.W)
    logger.info("BOOST updates by test: %s", dict(update_counts))

    adapter_path = artifact_dir / "boost_adapter.pt"
    adapter_payload: dict[str, Any] = {
        "updates": booster.W,
        "epsilon": epsilon,
        "audit_seed": 42,
        "test_names": test_names,
    }
    if cbow_test is not None:
        adapter_payload["cbow_state_dict"] = {
            name: tensor.detach().cpu()
            for name, tensor in cbow_test.model.state_dict().items()
        }
    torch.save(adapter_payload, adapter_path)
    if distribution_examples is not None:
        distribution_dir = artifact_dir / "token_distributions"
        model_signature = {
            "model_path": str(model_path.resolve()),
            "model_files": baseline_manifest["model_files"],
        }
        boost_signature = _boost_signature(
            list(booster.W),
            test_names,
            cbow_test,
        )
        for split, examples in distribution_examples.items():
            for variant, variant_updates in (
                ("nonboosted", None),
                ("boosted", list(booster.W)),
            ):
                _save_token_distributions(
                    model,
                    examples,
                    distribution_dir / f"{split}_{variant}.npy",
                    metadata={
                        "family": family,
                        "technique": technique,
                        "split": split,
                        "variant": variant,
                        "model_signature": model_signature,
                        "boost_signature": (
                            boost_signature if variant == "boosted" else None
                        ),
                        "boost_test_names": (
                            test_names if variant == "boosted" else None
                        ),
                        "boost_updates": (
                            [[index, step] for index, step in variant_updates]
                            if variant_updates is not None
                            else None
                        ),
                        "max_prompt_length": max_prompt_length,
                    },
                    pad_token_id=tokenizer.pad_token_id,
                    batch_size=batch_size,
                    logger=logger,
                    tests=tests if variant == "boosted" else None,
                    updates=variant_updates,
                )
    base_checkpoint_bytes = checkpoint_size_bytes(model_path)
    adapter_bytes = adapter_path.stat().st_size
    base_tensor_bytes = model_tensor_size_bytes(model)
    cbow_tensor_bytes = (
        model_tensor_size_bytes(cbow_test.model) if cbow_test is not None else 0
    )
    space_metrics = {
        "pre_boost_checkpoint_bytes": base_checkpoint_bytes,
        "post_boost_total_bytes": base_checkpoint_bytes + adapter_bytes,
        "adapter_bytes": adapter_bytes,
        "post_to_pre_checkpoint_ratio": (
            (base_checkpoint_bytes + adapter_bytes) / base_checkpoint_bytes
        ),
        "pre_boost_tensor_bytes": base_tensor_bytes,
        "post_boost_tensor_bytes": base_tensor_bytes + cbow_tensor_bytes,
        "post_to_pre_tensor_ratio": (
            (base_tensor_bytes + cbow_tensor_bytes) / base_tensor_bytes
        ),
        "boost_training_seconds": boost_seconds,
        "boost_updates": len(booster.W),
        "boost_converged": converged,
    }
    logger.info("Resource metrics:\n%s", json.dumps(space_metrics, indent=2))
    if boost_only:
        result = {
            "family": family,
            "technique": technique,
            "num_boost_prefixes": len(train_prefixes),
            "epsilon": epsilon,
            "max_updates": max_updates,
            "audit_seed": 42,
            "test_names": test_names,
            "updates_by_test": dict(update_counts),
            "resources": space_metrics,
        }
        (artifact_dir / "boost_training.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        return result

    test_latency_prefixes = [
        {
            "input_ids": torch.tensor(prefix, dtype=torch.long).unsqueeze(0),
            "attention_mask": torch.ones(1, len(prefix), dtype=torch.long),
        }
        for prefix in test_prefixes[:4]
    ]

    def infer_pre(data):
        input_ids = data["input_ids"].to(training_device)
        attention_mask = data["attention_mask"].to(training_device)
        return torch.softmax(
            _model_logits(model, input_ids, attention_mask)[0].float(), dim=-1
        )

    def infer_post(data):
        probabilities = infer_pre(data)
        prefix = {
            "input_ids": data["input_ids"],
            "attention_mask": data["attention_mask"],
        }
        return _apply_updates(probabilities, prefix, tests, booster.W)

    if booster.W:
        from src.metrics.time.model import compare_inference_times

        latency_metrics = compare_inference_times(
            infer_pre,
            infer_post,
            test_latency_prefixes,
            warmup_runs=0,
            repeats=1,
            device=training_device,
        )
        logger.info("Next-token latency metrics:\n%s", json.dumps(latency_metrics, indent=2))
    else:
        latency_metrics = {"note": "No BOOST updates; pre/post latency is identical."}

    boosted_train = _generate_responses(
        model,
        tokenizer,
        train_prompts,
        max_prompt_length=max_prompt_length,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        logger=logger,
        generation_label="boosted train",
        boosted_model=booster,
        tests=tests,
    )
    boosted_test = _generate_responses(
        model,
        tokenizer,
        test_records,
        max_prompt_length=max_prompt_length,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        logger=logger,
        generation_label="boosted test",
        boosted_model=booster,
        tests=tests,
    )
    boosted_train_records = _pair_records(
        train_prompts, train_teacher_responses, boosted_train
    )
    boosted_test_records = _pair_records(
        baseline_test_prompts, test_teacher_responses, boosted_test
    )
    _write_jsonl(artifact_dir / "train_boosted.jsonl", boosted_train_records)
    _write_jsonl(artifact_dir / "test_boosted.jsonl", boosted_test_records)

    del booster, boost_data, model
    if training_device.type == "mps":
        torch.mps.empty_cache()
    elif training_device.type == "cuda":
        torch.cuda.empty_cache()

    metrics = {
        "resources": space_metrics,
        "inference_latency": latency_metrics,
        "train_nonboosted": _evaluate_split(
            logger,
            baseline_train_records,
            "train",
            "nonboosted",
            discriminator_models=discriminator_models,
            seeds=seeds,
            device_name=training_device,
            include_discriminator=not skip_discriminators,
            cache_path=artifact_dir / "train_nonboosted_metrics_cache.json",
            cache_read_path=baseline_source_dir / "train_nonboosted_metrics_cache.json",
        ),
        "train_boosted": _evaluate_split(
            logger,
            boosted_train_records,
            "train",
            "boosted",
            discriminator_models=discriminator_models,
            seeds=seeds,
            device_name=training_device,
            include_discriminator=not skip_discriminators,
        ),
        "test_nonboosted": _evaluate_split(
            logger,
            baseline_test_records,
            "test",
            "nonboosted",
            discriminator_models=discriminator_models,
            seeds=seeds,
            device_name=training_device,
            include_discriminator=not skip_discriminators,
            cache_path=artifact_dir / "test_nonboosted_metrics_cache.json",
            cache_read_path=baseline_source_dir / "test_nonboosted_metrics_cache.json",
        ),
        "test_boosted": _evaluate_split(
            logger,
            boosted_test_records,
            "test",
            "boosted",
            discriminator_models=discriminator_models,
            seeds=seeds,
            device_name=training_device,
            include_discriminator=not skip_discriminators,
        ),
    }
    (artifact_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("%s", _format_presentation_summary(family, technique, metrics))
    for handler in logger.handlers:
        handler.flush()
    return metrics


def _run_family(
    family: str,
    args: argparse.Namespace,
    output_root: Path,
    training_device: torch.device,
) -> dict[str, dict[str, Any]]:
    teacher_config_path, sft_config_path, kl_config_path = _FAMILY_MODELS[family]
    train_records = _read_jsonl(ROOT / "data" / family / "train.jsonl")
    test_records = (
        [] if args.boost_only
        else _read_jsonl(ROOT / "data" / family / "test_prompts.jsonl")
    )
    train_records = _select_records(train_records, args.train_limit, f"{family} train")
    if not args.boost_only:
        test_records = _select_records(test_records, args.test_limit, f"{family} test")
    teacher_config = load_config(ROOT / teacher_config_path)
    sft_config = load_config(ROOT / sft_config_path)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / sft_config["output_dir"])
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError(f"{family} tokenizer must define PAD or EOS.")
        tokenizer.pad_token = tokenizer.eos_token
    train_prompts, train_sequences, train_prefixes = _prepare_training_records(
        train_records,
        tokenizer,
        args.max_prompt_length,
    )
    boost_prefix_groups = None
    if args.boost_prefix_k is not None:
        if tokenizer.eos_token_id is None:
            raise ValueError(f"{family} tokenizer must define EOS for augmented prefixes.")
        boost_prefix_groups = _load_augmented_prefix_groups(
            ROOT / "data" / family / f"boost_prefixes_k{args.boost_prefix_k}.jsonl",
            train_records,
            train_prefixes,
            train_sequences,
            k=args.boost_prefix_k,
            eos_token_id=tokenizer.eos_token_id,
        )
        train_prefixes = [
            prefix for group in boost_prefix_groups for prefix in group
        ]
    test_prefixes = _prompt_token_sequences(
        test_records,
        tokenizer,
        args.max_prompt_length,
    )
    logger = _logger(output_root / "logs" / f"{family}_setup.log")
    logger.info(
        "Full run configuration: train=%d, test=%d, BOOST prefixes=%d, "
        "max_new_tokens=%d, eps=%g, max_updates=%d",
        len(train_records),
        len(test_records),
        len(train_prefixes),
        args.max_new_tokens,
        args.epsilon,
        args.max_updates,
    )

    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_config["model_name_or_path"],
        torch_dtype="auto",
    ).to(training_device)
    teacher.eval()
    if teacher.config.vocab_size < len(tokenizer):
        raise ValueError(
            f"{family} teacher output cannot represent the tokenizer vocabulary."
        )
    test_teacher_responses = (
        [] if args.boost_only else _load_teacher_test_references(
            family,
            test_records,
            tokenizer,
            teacher,
            output_root,
            max_prompt_length=args.max_prompt_length,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.generation_batch_size,
            logger=logger,
            baseline_output_root=args.baseline_output_dir,
        )
    )
    distribution_examples = None
    if args.save_token_distributions:
        train_reference_records = [
            {
                "id": record.get("id"),
                "messages": record["messages"],
                "completion": record["completion"],
            }
            for record in train_records
        ]
        test_reference_records = [
            {
                "id": record.get("id"),
                "messages": record["messages"],
                "completion": response,
            }
            for record, response in zip(test_records, test_teacher_responses)
        ]
        distribution_examples = {
            "train": _teacher_forced_examples(
                train_reference_records,
                tokenizer,
                args.max_prompt_length,
            ),
            "test": _teacher_forced_examples(
                test_reference_records,
                tokenizer,
                args.max_prompt_length,
            ),
        }
        distribution_positions = sum(
            len(example["target_token_ids"])
            for examples in distribution_examples.values()
            for example in examples
        )
        distribution_series = 1 + 2 * len(args.techniques)
        estimated_bytes = (
            distribution_positions
            * teacher.get_output_embeddings().weight.shape[0]
            * np.dtype(np.float16).itemsize
            * distribution_series
        )
        logger.info(
            "Full-vocabulary distribution storage estimate: %d bytes "
            "(%.2f GB) for teacher plus %d student variants; FP16 probabilities "
            "are quantized and may underflow for very small values.",
            estimated_bytes,
            estimated_bytes / 1_000_000_000,
            distribution_series - 1,
        )
        teacher_source_signature = {
            "model_name_or_path": teacher_config["model_name_or_path"],
            "commit_hash": getattr(teacher.config, "_commit_hash", None),
            "model_type": teacher.config.model_type,
            "vocab_size": teacher.get_output_embeddings().weight.shape[0],
        }
        for split, examples in distribution_examples.items():
            _save_token_distributions(
                teacher,
                examples,
                output_root
                / family
                / "token_distributions"
                / f"{split}_teacher.npy",
                metadata={
                    "family": family,
                    "technique": None,
                    "split": split,
                    "variant": "teacher",
                    "model_signature": teacher_source_signature,
                    "boost_signature": None,
                    "boost_test_names": None,
                    "boost_updates": None,
                    "max_prompt_length": args.max_prompt_length,
                },
                pad_token_id=tokenizer.pad_token_id,
                batch_size=args.generation_batch_size,
                logger=logger,
            )
    teacher_distributions_by_family[family] = (
        _grouped_next_token_distributions(teacher, boost_prefix_groups, logger)
        if boost_prefix_groups is not None
        else _next_token_distributions(teacher, train_prefixes, logger)
    )
    del teacher
    if training_device.type == "mps":
        torch.mps.empty_cache()
    elif training_device.type == "cuda":
        torch.cuda.empty_cache()

    output_size = teacher_distributions_by_family[family][0].numel()
    test_names, tests, cbow_test = _build_tests(
        tokenizer,
        train_sequences,
        output_size,
        training_device,
        include_cbow=not args.disable_cbow,
        include_context_dependent=not args.disable_context_dependent,
    )
    logger.info("Built %d BOOST tests: %s", len(tests), test_names)

    family_metrics = {}
    technique_configs = {
        "sft": sft_config_path,
        "kl": kl_config_path,
    }
    for technique in args.techniques:
        config_path = technique_configs[technique]
        combo_logger = _logger(output_root / "logs" / f"{family}_{technique}.log")
        combo_logger.info(
            "Family=%s technique=%s train=%d test=%d boost_prefixes=%d tests=%d",
            family,
            technique,
            len(train_records),
            len(test_records),
            len(train_prefixes),
            len(tests),
        )
        family_metrics[technique] = _run_combination(
            family,
            technique,
            output_root,
            combo_logger,
            train_prompts,
            train_sequences,
            train_prefixes,
            test_records,
            test_prefixes,
            [record["completion"] for record in train_records],
            test_teacher_responses,
            tokenizer,
            tests,
            test_names,
            cbow_test,
            model_config_path=config_path,
            max_prompt_length=args.max_prompt_length,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.generation_batch_size,
            max_updates=args.max_updates,
            epsilon=args.epsilon,
            training_device=training_device,
            discriminator_models=tuple(args.discriminator_models),
            seeds=tuple(args.seeds),
            regenerate_nonboosted=args.regenerate_nonboosted,
            distribution_examples=distribution_examples,
            boost_prefix_groups=boost_prefix_groups,
            skip_discriminators=args.skip_discriminators,
            baseline_output_root=args.baseline_output_dir,
            boost_only=args.boost_only,
        )
    (output_root / family / "summary.json").write_text(
        json.dumps(family_metrics, indent=2) + "\n", encoding="utf-8"
    )
    return family_metrics


teacher_distributions_by_family: dict[str, list[torch.Tensor]] = {}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full BOOST and response-metric comparisons for all model combinations."
    )
    parser.add_argument("--families", nargs="+", choices=tuple(_FAMILY_MODELS), default=list(_FAMILY_MODELS))
    parser.add_argument(
        "--techniques",
        nargs="+",
        choices=("sft", "kl"),
        default=["sft", "kl"],
        help="Distillation techniques to evaluate.",
    )
    parser.add_argument("--train-limit", type=int, default=1000)
    parser.add_argument("--test-limit", type=int, default=200)
    parser.add_argument(
        "--boost-prefix-k",
        type=int,
        help="Use prepared K-augmented BOOST prefixes for each training record.",
    )
    parser.add_argument(
        "--disable-cbow",
        action="store_true",
        help="Exclude the CBOW next-token test from BOOST.",
    )
    parser.add_argument(
        "--disable-context-dependent",
        action="store_true",
        help="Exclude all context-dependent tests from BOOST.",
    )
    parser.add_argument("--max-prompt-length", type=int, default=384)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--generation-batch-size", type=int, default=2)
    parser.add_argument("--epsilon", type=float, default=0.0002)
    parser.add_argument("--max-updates", type=int, default=10000)
    parser.add_argument(
        "--regenerate-nonboosted",
        action="store_true",
        help="Regenerate cached non-BOOST train and test responses.",
    )
    parser.add_argument(
        "--baseline-output-dir",
        type=Path,
        help="Read non-BOOST responses from a separate experiment output directory.",
    )
    parser.add_argument(
        "--skip-discriminators",
        action="store_true",
        help="Skip discriminator training and mark discriminator metrics as unmeasured.",
    )
    parser.add_argument(
        "--boost-only",
        action="store_true",
        help="Train and save BOOST without generating responses or evaluating metrics.",
    )
    parser.add_argument(
        "--save-token-distributions",
        action="store_true",
        help=(
            "Save full-vocabulary FP16 probabilities for teacher-forced target "
            "tokens (requires substantial disk space)."
        ),
    )
    parser.add_argument("--discriminator-models", nargs="+", default=list(DEFAULT_DISCRIMINATOR_MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_DISCRIMINATOR_SEEDS))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "full_boost_evaluation",
    )
    args = parser.parse_args()
    if args.boost_prefix_k is not None and args.boost_prefix_k < 1:
        parser.error("--boost-prefix-k must be positive")
    if args.boost_only and (
        args.save_token_distributions
        or args.regenerate_nonboosted
        or args.baseline_output_dir is not None
    ):
        parser.error("--boost-only cannot be combined with baseline or distribution options")
    if min(
        args.train_limit,
        args.test_limit,
        args.max_prompt_length,
        args.max_new_tokens,
        args.generation_batch_size,
        args.max_updates,
    ) < 1:
        parser.error("limits and lengths must be positive integers")
    args.output_dir = args.output_dir.resolve()
    if args.baseline_output_dir is not None:
        args.baseline_output_dir = args.baseline_output_dir.resolve()
    training_device = device()
    all_metrics: dict[tuple[str, str], dict[str, Any]] = {}
    for family in args.families:
        family_metrics = _run_family(family, args, args.output_dir, training_device)
        for technique, metrics in family_metrics.items():
            all_metrics[(family, technique)] = metrics
        teacher_distributions_by_family.pop(family, None)

    summary_logger = _logger(args.output_dir / "logs" / "presentation_summary.log")
    summary_logger.info(
        "%s: families=%s techniques=%s",
        "BOOST TRAINING SUMMARY" if args.boost_only else "FULL EVALUATION SUMMARY",
        ",".join(args.families),
        ",".join(args.techniques),
    )
    for (family, technique), metrics in all_metrics.items():
        if args.boost_only:
            summary_logger.info("%s/%s BOOST: %s", family, technique, json.dumps(metrics))
        else:
            summary_logger.info(
                "%s",
                _format_presentation_summary(family, technique, metrics),
            )


if __name__ == "__main__":
    main()
