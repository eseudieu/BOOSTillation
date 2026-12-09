import argparse
import json
import random
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from src.common import ROOT, chat_tokens


def augment_prefixes(
    records: list[dict[str, Any]],
    tokenizer: Any,
    *,
    k: int,
    seed: int,
    max_prompt_length: int,
) -> list[dict[str, Any]]:
    if k < 1 or max_prompt_length < 1:
        raise ValueError("k and max_prompt_length must be positive.")
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must define an end-of-response token.")

    rng = random.Random(seed)
    prefixes = []
    seen_ids: set[str] = set()
    for record in records:
        source_id = record.get("id")
        messages = record.get("messages")
        completion = record.get("completion")
        if not isinstance(source_id, str) or not source_id or source_id in seen_ids:
            raise ValueError("Every training record must have a unique non-empty id.")
        if not isinstance(messages, list) or not messages or not isinstance(completion, str):
            raise ValueError(f"Record {source_id} requires messages and a completion.")
        seen_ids.add(source_id)

        prompt = chat_tokens(tokenizer, messages, add_generation_prompt=True)
        conversation = chat_tokens(
            tokenizer,
            [*messages, {"role": "assistant", "content": completion}],
            add_generation_prompt=False,
        )
        if not prompt or conversation[: len(prompt)] != prompt:
            raise ValueError(f"Record {source_id} has an invalid chat prompt prefix.")
        completion_ids = conversation[len(prompt) :]
        try:
            eos_offset = completion_ids.index(tokenizer.eos_token_id)
        except ValueError as error:
            raise ValueError(f"Record {source_id} has no end-of-response token.") from error
        if eos_offset < k:
            raise ValueError(
                f"Record {source_id} has only {eos_offset} teacher content tokens; "
                f"cannot sample {k} distinct non-empty prefixes."
            )

        prompt = prompt[-max_prompt_length:]
        offsets = [0, *sorted(rng.sample(range(1, eos_offset + 1), k))]
        for offset in offsets:
            prefixes.append(
                {
                    "id": f"{source_id}:{offset}",
                    "source_id": source_id,
                    "teacher_prefix_length": offset,
                    "input_ids": prompt + completion_ids[:offset],
                    "target_token_id": completion_ids[offset],
                }
            )
    if not prefixes:
        raise ValueError("Training data must contain at least one record.")
    return prefixes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare teacher-augmented token prefixes for BOOST."
    )
    parser.add_argument("--family", choices=("qwen", "llama"), required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-prompt-length", type=int, default=384)
    args = parser.parse_args()
    if args.k < 1 or args.max_prompt_length < 1:
        parser.error("--k and --max-prompt-length must be positive")

    data_dir = ROOT / "data" / args.family
    output_path = data_dir / f"boost_prefixes_k{args.k}.jsonl"
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")
    records = []
    with (data_dir / "train.jsonl").open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                records.append(json.loads(line))
    tokenizer_path = ROOT / "models" / args.family / "sft"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    prefixes = augment_prefixes(
        records,
        tokenizer,
        k=args.k,
        seed=args.seed,
        max_prompt_length=args.max_prompt_length,
    )
    with output_path.open("x", encoding="utf-8") as destination:
        for prefix in prefixes:
            destination.write(json.dumps(prefix, separators=(",", ":")) + "\n")
    print(
        f"Wrote {len(prefixes)} prefixes from {len(records)} records to {output_path} "
        f"(k={args.k}, seed={args.seed}, max_prompt_length={args.max_prompt_length})."
    )


if __name__ == "__main__":
    main()
