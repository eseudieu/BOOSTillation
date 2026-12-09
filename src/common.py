import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]


def chat_tokens(
    tokenizer: Any, messages: list[dict[str, str]], *, add_generation_prompt: bool
) -> list[int]:
    token_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )
    if isinstance(token_ids, torch.Tensor):
        token_ids = token_ids.detach().cpu().tolist()
    if token_ids and isinstance(token_ids[0], list):
        token_ids = token_ids[0]
    return [int(token_id) for token_id in token_ids]


class CompletionDataset(Dataset[dict[str, Any]]):
    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Training data file does not exist: {path}")

        self.records: list[dict[str, Any]] = []
        with path.open(encoding="utf-8") as data_file:
            for line_number, line in enumerate(data_file, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON on line {line_number} of {path}"
                    ) from error
                messages = record.get("messages") if isinstance(record, dict) else None
                completion = (
                    record.get("completion") if isinstance(record, dict) else None
                )
                if not isinstance(messages, list) or not messages:
                    raise ValueError(
                        f"Line {line_number} of {path} must contain a non-empty "
                        "'messages' list"
                    )
                for message in messages:
                    if (
                        not isinstance(message, dict)
                        or message.get("role") not in {"system", "user", "assistant"}
                        or not isinstance(message.get("content"), str)
                    ):
                        raise ValueError(
                            f"Line {line_number} of {path} contains an invalid "
                            "chat message"
                        )
                if not isinstance(completion, str) or not completion.strip():
                    raise ValueError(
                        f"Line {line_number} of {path} must contain a non-empty "
                        "'completion'"
                    )
                self.records.append(
                    {
                        "id": record.get("id", str(line_number)),
                        "messages": messages,
                        "completion": completion,
                    }
                )

        if not self.records:
            raise ValueError(f"Training data file contains no records: {path}")

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]

    def __len__(self) -> int:
        return len(self.records)


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a JSON object: {path}")
    return config


def load_model_config(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    model_name = config.get("model_name_or_path")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(
            f"Set model_name_or_path in {config_path} before starting training"
        )
    tokenizer_name = config.get("tokenizer_name_or_path") or model_name
    if not isinstance(tokenizer_name, str) or not tokenizer_name.strip():
        raise ValueError(
            f"Set tokenizer_name_or_path or model_name_or_path in {config_path}"
        )
    config["model_name_or_path"] = model_name
    config["tokenizer_name_or_path"] = tokenizer_name
    return config


def make_tokenizer(model_config: dict[str, Any]) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(model_config["tokenizer_name_or_path"])
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError(
                "The tokenizer must define a pad token or an EOS token to train."
            )
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def make_dataloader(
    config: dict[str, Any], tokenizer: Any
) -> DataLoader[dict[str, torch.Tensor]]:
    data_path = ROOT / config["data_path"]
    dataset = CompletionDataset(data_path)
    max_length = config["max_length"]

    def collate(records: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        sequences: list[list[int]] = []
        labels: list[list[int]] = []
        for record in records:
            prompt_ids = tokenizer.apply_chat_template(
                record["messages"],
                tokenize=True,
                add_generation_prompt=True,
            )
            conversation_ids = tokenizer.apply_chat_template(
                [
                    *record["messages"],
                    {"role": "assistant", "content": record["completion"]},
                ],
                tokenize=True,
                add_generation_prompt=False,
            )
            if conversation_ids[: len(prompt_ids)] != prompt_ids:
                raise ValueError(
                    "The chat template's generation prompt is not a prefix of "
                    f"the completed conversation (record {record['id']})."
                )

            completion_ids = conversation_ids[len(prompt_ids) :]
            if not completion_ids:
                raise ValueError(
                    f"Record {record['id']} has no completion tokens after "
                    "tokenization."
                )
            if len(completion_ids) >= max_length:
                completion_ids = completion_ids[: max_length - 1]
                prompt_ids = prompt_ids[-1:]
            else:
                prompt_ids = prompt_ids[-(max_length - len(completion_ids)) :]

            input_ids = prompt_ids + completion_ids
            sequences.append(input_ids)
            labels.append([-100] * len(prompt_ids) + completion_ids)

        batch_length = max(len(sequence) for sequence in sequences)
        input_ids = torch.full(
            (len(sequences), batch_length),
            tokenizer.pad_token_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros_like(input_ids)
        label_ids = torch.full_like(input_ids, -100)
        for index, (sequence, target_ids) in enumerate(zip(sequences, labels)):
            sequence_length = len(sequence)
            input_ids[index, :sequence_length] = torch.tensor(sequence)
            attention_mask[index, :sequence_length] = 1
            label_ids[index, :sequence_length] = torch.tensor(target_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": label_ids,
        }

    return DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=collate,
    )


def validate_training_config(config: dict[str, Any], *, with_temperature: bool) -> None:
    for key in ("epochs", "batch_size", "max_length"):
        if not isinstance(config.get(key), int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["max_length"] < 2:
        raise ValueError("max_length must be at least 2 for causal language modeling")
    if not isinstance(config.get("learning_rate"), (int, float)) or config[
        "learning_rate"
    ] <= 0:
        raise ValueError("learning_rate must be a positive number")
    if with_temperature and (
        not isinstance(config.get("temperature"), (int, float))
        or config["temperature"] <= 0
    ):
        raise ValueError("temperature must be a positive number")


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(model: Any, tokenizer: Any, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

