import argparse
import json
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM

from src.common import ROOT, device, load_model_config, make_tokenizer


DATASET_ID = "HuggingFaceH4/ultrachat_200k"


def prompt_messages(row: dict[str, Any]) -> list[dict[str, str]] | None:
    raw_messages = row.get("messages")
    if not isinstance(raw_messages, list):
        return None

    messages = []
    for message in raw_messages:
        if (
            not isinstance(message, dict)
            or message.get("role") not in {"system", "user", "assistant"}
            or not isinstance(message.get("content"), str)
        ):
            return None
        messages.append(
            {"role": message["role"], "content": message["content"]}
        )

    while messages and messages[-1]["role"] == "assistant":
        messages.pop()
    if not messages or messages[-1]["role"] != "user":
        return None
    return messages


def prompt_fingerprint(messages: list[dict[str, str]]) -> str:
    return json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def collect_unique_prompts(
    rows,
    split: str,
    limit: int,
    seen_ids: set[str] | None = None,
    seen_fingerprints: set[str] | None = None,
) -> list[dict[str, Any]]:
    seen_ids = seen_ids if seen_ids is not None else set()
    seen_fingerprints = (
        seen_fingerprints if seen_fingerprints is not None else set()
    )
    prompts = []
    for index, row in enumerate(rows):
        messages = prompt_messages(row)
        if messages is None:
            continue
        prompt_id = str(row.get("prompt_id") or f"{split}-{index}")
        fingerprint = prompt_fingerprint(messages)
        if prompt_id in seen_ids or fingerprint in seen_fingerprints:
            continue

        seen_ids.add(prompt_id)
        seen_fingerprints.add(fingerprint)
        prompts.append({"id": prompt_id, "messages": messages})
        if len(prompts) == limit:
            break
    return prompts


def load_prompts(
    split: str,
    limit: int,
    seed: int,
    revision: str,
    seen_ids: set[str],
    seen_fingerprints: set[str],
) -> list[dict[str, Any]]:
    dataset = load_dataset(DATASET_ID, split=split, revision=revision)
    dataset = dataset.shuffle(seed=seed)
    prompts = collect_unique_prompts(
        dataset, split, limit, seen_ids, seen_fingerprints
    )
    if not prompts:
        raise ValueError(f"No usable chat prompts found in the {split} split.")
    return prompts


def generate_completions(
    prompts: list[dict[str, Any]],
    tokenizer: Any,
    model: Any,
    training_device: torch.device,
    batch_size: int,
    max_prompt_length: int,
    max_new_tokens: int,
    teacher_name: str,
    output_file: Path,
) -> None:
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    with output_file.open("w", encoding="utf-8") as data_file:
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start : start + batch_size]
            rendered_prompts = [
                tokenizer.apply_chat_template(
                    record["messages"],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for record in batch
            ]
            encoded = tokenizer(
                rendered_prompts,
                padding=True,
                truncation=True,
                max_length=max_prompt_length,
                return_tensors="pt",
            )
            encoded = {
                key: value.to(training_device) for key, value in encoded.items()
            }
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            prompt_width = encoded["input_ids"].shape[1]
            completions = tokenizer.batch_decode(
                generated[:, prompt_width:],
                skip_special_tokens=True,
            )
            for record, completion in zip(batch, completions):
                if not completion.strip():
                    raise ValueError(
                        f"Teacher generated an empty completion for {record['id']}."
                    )
                data_file.write(
                    json.dumps(
                        {
                            **record,
                            "completion": completion,
                            "teacher": teacher_name,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            print(f"Generated {min(start + len(batch), len(prompts))}/{len(prompts)}")


def prepare(args: argparse.Namespace) -> None:
    output_dir = ROOT / args.output_dir
    train_path = output_dir / "train.jsonl"
    validation_path = output_dir / "validation.jsonl"
    test_path = output_dir / "test_prompts.jsonl"
    metadata_path = output_dir / "metadata.json"
    if not args.overwrite and any(
        path.exists() for path in (train_path, validation_path, test_path, metadata_path)
    ):
        raise FileExistsError(
            f"Prepared data already exists in {output_dir}; pass --overwrite to replace it."
        )

    seen_ids: set[str] = set()
    seen_fingerprints: set[str] = set()
    train_prompts = load_prompts(
        "train_sft",
        args.train_limit + args.validation_limit,
        args.seed,
        args.dataset_revision,
        seen_ids,
        seen_fingerprints,
    )
    validation_prompts = train_prompts[args.train_limit :]
    train_prompts = train_prompts[: args.train_limit]
    test_prompts = load_prompts(
        "test_sft",
        args.test_limit,
        args.seed,
        args.dataset_revision,
        seen_ids,
        seen_fingerprints,
    )
    if len(train_prompts) != args.train_limit:
        raise ValueError(
            f"Requested {args.train_limit} training prompts, found "
            f"{len(train_prompts)}."
        )
    if len(validation_prompts) != args.validation_limit:
        raise ValueError(
            f"Requested {args.validation_limit} validation prompts, found "
            f"{len(validation_prompts)}."
        )
    if len(test_prompts) != args.test_limit:
        raise ValueError(
            f"Requested {args.test_limit} test prompts after de-duplication, "
            f"found {len(test_prompts)}."
        )

    model_config = load_model_config(ROOT / "config" / args.family / "teacher.json")
    tokenizer = make_tokenizer(model_config)
    model = AutoModelForCausalLM.from_pretrained(
        model_config["model_name_or_path"],
        torch_dtype="auto",
    ).to(device())
    model.eval()
    model.config.pad_token_id = tokenizer.pad_token_id
    training_device = next(model.parameters()).device

    output_dir.mkdir(parents=True, exist_ok=True)
    generate_completions(
        train_prompts,
        tokenizer,
        model,
        training_device,
        args.batch_size,
        args.max_prompt_length,
        args.max_new_tokens,
        model_config["model_name_or_path"],
        train_path,
    )
    generate_completions(
        validation_prompts,
        tokenizer,
        model,
        training_device,
        args.batch_size,
        args.max_prompt_length,
        args.max_new_tokens,
        model_config["model_name_or_path"],
        validation_path,
    )
    with test_path.open("w", encoding="utf-8") as data_file:
        for record in test_prompts:
            data_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    metadata = {
        "dataset": DATASET_ID,
        "dataset_revision": args.dataset_revision,
        "train_split": "train_sft",
        "validation_split": "train_sft",
        "test_split": "test_sft",
        "train_limit": args.train_limit,
        "validation_limit": args.validation_limit,
        "test_limit": args.test_limit,
        "actual_counts": {
            "train": len(train_prompts),
            "validation": len(validation_prompts),
            "test": len(test_prompts),
        },
        "seed": args.seed,
        "teacher_model": model_config["model_name_or_path"],
        "generation": {
            "strategy": "greedy",
            "max_prompt_length": args.max_prompt_length,
            "max_new_tokens": args.max_new_tokens,
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare UltraChat prompts and teacher-generated completions."
    )
    parser.add_argument("--family", choices=("qwen", "llama"), required=True)
    parser.add_argument("--train-limit", type=int, default=1000)
    parser.add_argument("--validation-limit", type=int, default=100)
    parser.add_argument("--test-limit", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-prompt-length", type=int, default=384)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--dataset-revision", default="main")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(
        args.train_limit,
        args.validation_limit,
        args.test_limit,
        args.batch_size,
        args.max_prompt_length,
        args.max_new_tokens,
    ) < 1:
        parser.error("limits and lengths must be positive integers")
    args.output_dir = f"data/{args.family}"
    prepare(args)


if __name__ == "__main__":
    main()
