import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.common import ROOT, device, load_config
from src.metrics.distinguishability.discriminator import (
    DEFAULT_DISCRIMINATOR_MODELS,
    DEFAULT_DISCRIMINATOR_SEEDS,
)
from src.metrics.run_full_experiment import (
    _FAMILY_MODELS,
    _evaluate_split,
    _load_augmented_prefix_groups,
    _logger,
    _model_file_signature,
    _prepare_training_records,
    _prompt_token_sequences,
    _read_jsonl,
    _select_records,
)


def _training_examples(
    records: list[dict[str, Any]],
    tokenizer: Any,
    prefix_path: Path,
    *,
    k: int,
    max_prompt_length: int,
    original_prompts_only: bool = False,
) -> list[dict[str, Any]]:
    _, completions, prompts = _prepare_training_records(
        records, tokenizer, max_prompt_length
    )
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must define EOS.")
    groups = (
        [[prompt] for prompt in prompts]
        if original_prompts_only
        else _load_augmented_prefix_groups(
            prefix_path, records, prompts, completions,
            k=k, eos_token_id=tokenizer.eos_token_id,
        )
    )
    examples = []
    for record, prompt, completion, group in zip(
        records, prompts, completions, groups, strict=True
    ):
        eos_offset = completion.index(tokenizer.eos_token_id)
        for prefix in group:
            offset = len(prefix) - len(prompt)
            examples.append({
                "id": f"{record['id']}:{offset}",
                "source_id": record["id"],
                "teacher_prefix_length": offset,
                "input_ids": prefix,
                "prompt": tokenizer.decode(prefix, skip_special_tokens=True),
                "teacher_response": tokenizer.decode(
                    completion[offset:eos_offset], skip_special_tokens=True
                ),
            })
    return examples


def _test_examples(
    records: list[dict[str, Any]], tokenizer: Any, reference_path: Path,
    *, max_prompt_length: int,
) -> list[dict[str, Any]]:
    references = _read_jsonl(reference_path)
    by_id = {}
    for reference in references:
        identifier = reference.get("id")
        if identifier in by_id:
            raise ValueError(f"Duplicate teacher reference ID {identifier!r} in {reference_path}.")
        by_id[identifier] = reference
    prefixes = _prompt_token_sequences(records, tokenizer, max_prompt_length)
    examples = []
    for record, prefix in zip(records, prefixes, strict=True):
        reference = by_id.get(record["id"])
        if (
            reference is None
            or reference.get("messages") != record["messages"]
            or not isinstance(reference.get("completion"), str)
        ):
            raise ValueError(
                f"Missing or mismatched teacher reference for {record['id']} in {reference_path}."
            )
        examples.append({
            "id": record["id"],
            "input_ids": prefix,
            "prompt": tokenizer.decode(prefix, skip_special_tokens=True),
            "teacher_response": reference["completion"],
        })
    return examples


def _generate_token_batch(
    model: Any, tokenizer: Any, prefixes: list[list[int]], *, max_new_tokens: int,
) -> list[str]:
    width = max(map(len, prefixes))
    input_ids = torch.full((len(prefixes), width), tokenizer.pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for index, prefix in enumerate(prefixes):
        input_ids[index, -len(prefix):] = torch.tensor(prefix)
        attention_mask[index, -len(prefix):] = 1
    model_device = next(model.parameters()).device
    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids.to(model_device),
            attention_mask=attention_mask.to(model_device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)


def _cache_signature(
    examples: list[dict[str, Any]], model_path: Path, tokenizer_path: Path,
    *, max_new_tokens: int, batch_size: int, device_name: torch.device,
) -> str:
    data = {
        "examples": examples,
        "model": _model_file_signature(model_path),
        "tokenizer": _model_file_signature(tokenizer_path),
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
        "device": str(device_name),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "generation_source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _cached_records(
    directory: Path, examples: list[dict[str, Any]], signature: str,
) -> list[dict[str, Any]]:
    directory.mkdir(parents=True, exist_ok=True)
    metadata = directory / "generation.json"
    response_path = directory / "responses.jsonl"
    if metadata.exists():
        saved = json.loads(metadata.read_text(encoding="utf-8"))
        if saved.get("signature") != signature:
            raise ValueError(
                f"Generation inputs or settings changed for {directory}; choose a new output directory."
            )
    elif response_path.exists():
        raise ValueError(f"Missing generation metadata for {response_path}.")
    else:
        metadata.write_text(json.dumps({"signature": signature}, indent=2) + "\n", encoding="utf-8")
    if not response_path.exists() or response_path.stat().st_size == 0:
        return []
    cached = _read_jsonl(response_path)
    if len(cached) > len(examples):
        raise ValueError(f"Too many cached responses in {response_path}.")
    for actual, example in zip(cached, examples):
        expected = {key: value for key, value in example.items() if key != "input_ids"}
        if (
            {key: value for key, value in actual.items() if key != "student_response"} != expected
            or not isinstance(actual.get("student_response"), str)
        ):
            raise ValueError(f"Cached responses do not match inputs in {response_path}.")
    return cached


def _generate_remaining(
    model: Any, tokenizer: Any, examples: list[dict[str, Any]],
    cached: list[dict[str, Any]], directory: Path, *, max_new_tokens: int,
    batch_size: int, logger: Any,
) -> list[dict[str, Any]]:
    with (directory / "responses.jsonl").open("a", encoding="utf-8") as output:
        for start in range(len(cached), len(examples), batch_size):
            batch = examples[start:start + batch_size]
            responses = _generate_token_batch(
                model, tokenizer, [example["input_ids"] for example in batch],
                max_new_tokens=max_new_tokens,
            )
            for example, response in zip(batch, responses, strict=True):
                record = {
                    **{key: value for key, value in example.items() if key != "input_ids"},
                    "student_response": response,
                }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                cached.append(record)
            output.flush()
            logger.info("Generated %d/%d responses in %s", len(cached), len(examples), directory)
    return cached


def _run_family(family: str, args: argparse.Namespace, target_device: torch.device) -> None:
    _, sft_config, kl_config = _FAMILY_MODELS[family]
    paths = {
        "sft": ROOT / load_config(ROOT / sft_config)["output_dir"],
        "kl": ROOT / load_config(ROOT / kl_config)["output_dir"],
    }
    tokenizer = AutoTokenizer.from_pretrained(paths["sft"])
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError(f"{family} tokenizer must define PAD or EOS.")
        tokenizer.pad_token = tokenizer.eos_token
    train = _select_records(
        _read_jsonl(ROOT / "data" / family / "train.jsonl"), args.train_limit, f"{family} train"
    )
    test = _select_records(
        _read_jsonl(ROOT / "data" / family / "test_prompts.jsonl"), args.test_limit, f"{family} test"
    )
    examples = {
        "train": _training_examples(
            train, tokenizer, ROOT / "data" / family / f"boost_prefixes_k{args.prefix_k}.jsonl",
            k=args.prefix_k, max_prompt_length=args.max_prompt_length,
            original_prompts_only=args.original_prompts_only,
        ),
        "test": _test_examples(
            test, tokenizer, args.teacher_reference_dir / f"{family}_test.jsonl",
            max_prompt_length=args.max_prompt_length,
        ),
    }
    for technique in args.techniques:
        model_path = paths[technique]
        student_tokenizer = AutoTokenizer.from_pretrained(model_path)
        if student_tokenizer.pad_token_id is None and student_tokenizer.eos_token_id is not None:
            student_tokenizer.pad_token = student_tokenizer.eos_token
        if (
            student_tokenizer.get_vocab() != tokenizer.get_vocab()
            or student_tokenizer.special_tokens_map != tokenizer.special_tokens_map
            or student_tokenizer.chat_template != tokenizer.chat_template
        ):
            raise ValueError(f"{family}/{technique} tokenizer does not match the prefix tokenizer.")
        logger = _logger(args.output_dir / "logs" / f"{family}_{technique}.log")
        cached_by_split = {}
        for split, inputs in examples.items():
            directory = args.output_dir / family / technique / split
            signature = _cache_signature(
                inputs, model_path, paths["sft"], max_new_tokens=args.max_new_tokens,
                batch_size=args.generation_batch_size, device_name=target_device,
            )
            cached_by_split[split] = _cached_records(directory, inputs, signature)
        if any(len(cached_by_split[split]) < len(inputs) for split, inputs in examples.items()):
            logger.info("Loading %s/%s student on %s", family, technique, target_device)
            model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="auto").to(target_device)
            model.eval()
            for split, inputs in examples.items():
                _generate_remaining(
                    model, tokenizer, inputs, cached_by_split[split],
                    args.output_dir / family / technique / split,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.generation_batch_size, logger=logger,
                )
            del model
            if target_device.type == "cuda":
                torch.cuda.empty_cache()
            elif target_device.type == "mps":
                torch.mps.empty_cache()
        for split, records in cached_by_split.items():
            directory = args.output_dir / family / technique / split
            report = _evaluate_split(
                logger, records, split, "nonboosted",
                discriminator_models=tuple(args.discriminator_models),
                seeds=tuple(args.seeds), device_name=target_device,
                cache_path=directory / "metrics_cache.json",
            )
            (directory / "metrics.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pre-BOOST student responses.")
    parser.add_argument("--families", nargs="+", choices=tuple(_FAMILY_MODELS), default=list(_FAMILY_MODELS))
    parser.add_argument("--techniques", nargs="+", choices=("sft", "kl"), default=["sft", "kl"])
    parser.add_argument("--train-limit", type=int, default=1000)
    parser.add_argument("--test-limit", type=int, default=200)
    parser.add_argument("--prefix-k", type=int, default=5)
    parser.add_argument(
        "--original-prompts-only",
        action="store_true",
        help="Evaluate only each original training prompt, not augmented prefixes.",
    )
    parser.add_argument("--max-prompt-length", type=int, default=384)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--generation-batch-size", type=int, default=2)
    parser.add_argument("--discriminator-models", nargs="+", default=list(DEFAULT_DISCRIMINATOR_MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_DISCRIMINATOR_SEEDS))
    parser.add_argument(
        "--teacher-reference-dir", type=Path,
        default=ROOT / "results/full_boost_evaluation/all_combinations_full/teacher_references",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/baseline_evaluation")
    args = parser.parse_args()
    if min(args.train_limit, args.test_limit, args.prefix_k, args.max_prompt_length,
           args.max_new_tokens, args.generation_batch_size) < 1:
        parser.error("limits, k, lengths, and batch size must be positive")
    args.output_dir = args.output_dir.resolve()
    args.teacher_reference_dir = args.teacher_reference_dir.resolve()
    target_device = device()
    for family in args.families:
        _run_family(family, args, target_device)


if __name__ == "__main__":
    main()
