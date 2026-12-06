import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]


class TextDataset(Dataset[str]):
    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Training data file does not exist: {path}")

        self.texts: list[str] = []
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
                text = record.get("text") if isinstance(record, dict) else None
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(
                        f"Line {line_number} of {path} must contain non-empty text"
                    )
                self.texts.append(text)

        if not self.texts:
            raise ValueError(f"Training data file contains no text records: {path}")

    def __getitem__(self, index: int) -> str:
        return self.texts[index]

    def __len__(self) -> int:
        return len(self.texts)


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
) -> DataLoader[str]:
    data_path = ROOT / config["data_path"]
    dataset = TextDataset(data_path)
    max_length = config["max_length"]

    def collate(texts: list[str]) -> dict[str, torch.Tensor]:
        batch = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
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

