import argparse
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

from src.boost.tests import CBOWNextTokenModel, CBOWNextTokenTest
from src.common import ROOT, device, load_config
from src.metrics.distinguishability.discriminator import (
    DEFAULT_DISCRIMINATOR_MODELS,
    DEFAULT_DISCRIMINATOR_SEEDS,
)
from src.metrics.run_baseline_evaluation import (
    _cache_signature,
    _cached_records,
    _test_examples,
    _training_examples,
)
from src.metrics.run_full_experiment import (
    _BoostLogitsProcessor,
    _FAMILY_MODELS,
    _build_tests,
    _evaluate_split,
    _logger,
    _prepare_training_records,
    _read_jsonl,
    _select_records,
)


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_adapter(
    path: Path,
    tokenizer: Any,
    sequences: list[list[int]],
    output_size: int,
    target_device: torch.device,
    logger: logging.Logger,
) -> tuple[list[Any], list[tuple[int, float]]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid BOOST adapter: {path}")
    names = payload.get("test_names")
    raw_updates = payload.get("updates")
    if (
        not isinstance(names, list)
        or not names
        or any(not isinstance(name, str) or not name for name in names)
        or len(set(names)) != len(names)
        or not isinstance(raw_updates, list)
    ):
        raise ValueError(f"Invalid test names or updates in {path}.")
    updates = []
    for update in raw_updates:
        if (
            not isinstance(update, (tuple, list))
            or len(update) != 2
            or not isinstance(update[0], int)
            or isinstance(update[0], bool)
            or not 0 <= update[0] < len(names)
            or not isinstance(update[1], (int, float))
            or isinstance(update[1], bool)
            or not math.isfinite(update[1])
        ):
            raise ValueError(f"Invalid BOOST update in {path}: {update!r}")
        updates.append((update[0], float(update[1])))
    cbow_test = None
    if "cbow_top_32" in names:
        state = payload.get("cbow_state_dict")
        if not isinstance(state, dict) or not isinstance(state.get("embedding.weight"), torch.Tensor):
            raise ValueError(f"Missing CBOW weights in {path}.")
        embedding = state["embedding.weight"]
        hidden_weight = state.get("output.0.weight")
        if (
            embedding.ndim != 2
            or embedding.shape[0] != output_size
            or not isinstance(hidden_weight, torch.Tensor)
            or hidden_weight.ndim != 2
        ):
            raise ValueError(f"CBOW weights do not match vocabulary size {output_size} in {path}.")
        model = CBOWNextTokenModel(output_size, embedding.shape[1], hidden_weight.shape[0])
        model.load_state_dict(state, strict=True)
        if any(not torch.isfinite(tensor).all() for tensor in model.state_dict().values()):
            raise ValueError(f"CBOW weights contain non-finite values in {path}.")
        model.to(target_device).eval()
        cbow_test = CBOWNextTokenTest(
            model, top_k=min(32, output_size), context_window=32, device=target_device
        )
    reconstructed_names, tests, _ = _build_tests(
        tokenizer, sequences, output_size, target_device,
        include_cbow=cbow_test is not None,
        include_context_dependent="prompt_intent" in names,
        pretrained_cbow=cbow_test,
    )
    if reconstructed_names != names:
        raise ValueError(f"Reconstructed BOOST tests do not match {path}.")
    logger.warning(
        "Existing adapters do not identify their base checkpoint or training data. "
        "Ensure %s is paired with its original student and training set.", path
    )
    logger.info("Loaded %d BOOST updates from %s", len(updates), path)
    return tests, updates


def _generate_boosted_batch(
    model: Any,
    tokenizer: Any,
    prefixes: list[list[int]],
    tests: list[Any],
    updates: list[tuple[int, float]],
    *,
    max_new_tokens: int,
) -> list[str]:
    width = max(map(len, prefixes))
    input_ids = torch.full((len(prefixes), width), tokenizer.pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for index, prefix in enumerate(prefixes):
        input_ids[index, -len(prefix):] = torch.tensor(prefix)
        attention_mask[index, -len(prefix):] = 1
    model_device = next(model.parameters()).device
    processors = LogitsProcessorList([_BoostLogitsProcessor(updates, tests, attention_mask)])
    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids.to(model_device),
            attention_mask=attention_mask.to(model_device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            logits_processor=processors,
        )
    return tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)


def _generate_remaining(
    model: Any,
    tokenizer: Any,
    tests: list[Any],
    updates: list[tuple[int, float]],
    examples: list[dict[str, Any]],
    cached: list[dict[str, Any]],
    directory: Path,
    *,
    max_new_tokens: int,
    batch_size: int,
    logger: logging.Logger,
) -> None:
    with (directory / "responses.jsonl").open("a", encoding="utf-8") as output:
        for start in range(len(cached), len(examples), batch_size):
            batch = examples[start:start + batch_size]
            responses = _generate_boosted_batch(
                model, tokenizer, [example["input_ids"] for example in batch],
                tests, updates, max_new_tokens=max_new_tokens,
            )
            for example, response in zip(batch, responses, strict=True):
                record = {
                    **{key: value for key, value in example.items() if key != "input_ids"},
                    "student_response": response,
                }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                cached.append(record)
            output.flush()
            logger.info("Generated %d/%d boosted responses in %s", len(cached), len(examples), directory)


def _run(args: argparse.Namespace, target_device: torch.device) -> None:
    _, sft_config, kl_config = _FAMILY_MODELS[args.family]
    tokenizer_path = ROOT / load_config(ROOT / sft_config)["output_dir"]
    model_config = sft_config if args.technique == "sft" else kl_config
    model_path = ROOT / load_config(ROOT / model_config)["output_dir"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("The tokenizer must define PAD or EOS.")
        tokenizer.pad_token = tokenizer.eos_token
    student_tokenizer = AutoTokenizer.from_pretrained(model_path)
    if student_tokenizer.pad_token_id is None and student_tokenizer.eos_token_id is not None:
        student_tokenizer.pad_token = student_tokenizer.eos_token
    if (
        student_tokenizer.get_vocab() != tokenizer.get_vocab()
        or student_tokenizer.special_tokens_map != tokenizer.special_tokens_map
        or student_tokenizer.chat_template != tokenizer.chat_template
    ):
        raise ValueError("Student tokenizer does not match the prefix tokenizer.")
    train_path = ROOT / "data" / args.family / "train.jsonl"
    all_train = _read_jsonl(train_path)
    if len(all_train) != 1000:
        raise ValueError("These adapters require the original 1,000 training records.")
    _, sequences, _ = _prepare_training_records(all_train, tokenizer, args.max_prompt_length)
    train = _select_records(all_train, args.train_limit, f"{args.family} train")
    test = _select_records(
        _read_jsonl(ROOT / "data" / args.family / "test_prompts.jsonl"),
        args.test_limit, f"{args.family} test",
    )
    examples = {
        "train": _training_examples(
            train, tokenizer, ROOT / "data" / args.family / f"boost_prefixes_k{args.prefix_k}.jsonl",
            k=args.prefix_k, max_prompt_length=args.max_prompt_length,
            original_prompts_only=args.original_prompts_only,
        ),
        "test": _test_examples(
            test, tokenizer, args.teacher_reference_dir / f"{args.family}_test.jsonl",
            max_prompt_length=args.max_prompt_length,
        ),
    }
    logger = _logger(args.output_dir / "logs" / f"{args.family}_{args.technique}.log")
    output_size = AutoConfig.from_pretrained(model_path).vocab_size
    if output_size < len(tokenizer):
        raise ValueError("Student vocabulary is smaller than the tokenizer.")
    tests, updates = _load_adapter(
        args.adapter, tokenizer, sequences, output_size, target_device, logger
    )
    source_paths = (
        Path(__file__),
        ROOT / "src/metrics/run_full_experiment.py",
        ROOT / "src/boost/tests/cbow.py",
        ROOT / "src/boost/tests/common.py",
        ROOT / "src/boost/tests/context_dependent.py",
        ROOT / "src/boost/tests/frequency_band.py",
        ROOT / "src/boost/tests/token_category.py",
        ROOT / "src/utils.py",
    )
    generation_signature = {
        "adapter": _file_hash(args.adapter),
        "training_data": _file_hash(train_path),
        "implementation": [_file_hash(path) for path in source_paths],
    }
    cached_by_split = {}
    for split, inputs in examples.items():
        baseline_signature = _cache_signature(
            inputs, model_path, tokenizer_path, max_new_tokens=args.max_new_tokens,
            batch_size=args.generation_batch_size, device_name=target_device,
        )
        signature = hashlib.sha256(json.dumps(
            {**generation_signature, "inputs": baseline_signature}, sort_keys=True
        ).encode("utf-8")).hexdigest()
        cached_by_split[split] = _cached_records(args.output_dir / args.family / args.technique / split, inputs, signature)
    if any(len(cached_by_split[split]) < len(inputs) for split, inputs in examples.items()):
        logger.info("Loading %s/%s student on %s", args.family, args.technique, target_device)
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="auto").to(target_device)
        model.eval()
        if model.get_output_embeddings().weight.shape[0] != output_size:
            raise ValueError("Student output vocabulary does not match its configuration.")
        for split, inputs in examples.items():
            _generate_remaining(
                model, tokenizer, tests, updates, inputs, cached_by_split[split],
                args.output_dir / args.family / args.technique / split,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.generation_batch_size, logger=logger,
            )
        del model
    del tests
    if target_device.type == "cuda":
        torch.cuda.empty_cache()
    elif target_device.type == "mps":
        torch.mps.empty_cache()
    if not args.generation_only:
        for split, records in cached_by_split.items():
            directory = args.output_dir / args.family / args.technique / split
            report = _evaluate_split(
                logger, records, split, "boosted",
                discriminator_models=tuple(args.discriminator_models),
                seeds=tuple(args.seeds), device_name=target_device,
                cache_path=directory / "metrics_cache.json",
            )
            (directory / "metrics.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and evaluate saved BOOSTed student responses.")
    parser.add_argument("--family", choices=tuple(_FAMILY_MODELS), required=True)
    parser.add_argument("--technique", choices=("sft", "kl"), required=True)
    parser.add_argument("--adapter", type=Path, required=True)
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
    parser.add_argument("--generation-only", action="store_true", help="Save responses without evaluating metrics.")
    parser.add_argument(
        "--teacher-reference-dir", type=Path,
        default=ROOT / "results/full_boost_evaluation/all_combinations_full/teacher_references",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/boosted_evaluation")
    args = parser.parse_args()
    if min(args.train_limit, args.test_limit, args.prefix_k, args.max_prompt_length,
           args.max_new_tokens, args.generation_batch_size) < 1:
        parser.error("limits, k, lengths, and batch size must be positive")
    args.adapter = args.adapter.resolve()
    args.output_dir = args.output_dir.resolve()
    args.teacher_reference_dir = args.teacher_reference_dir.resolve()
    _run(args, device())


if __name__ == "__main__":
    main()
