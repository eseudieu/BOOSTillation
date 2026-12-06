import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from src.common import (
    ROOT,
    device,
    load_config,
    load_model_config,
    make_dataloader,
    make_tokenizer,
    save_checkpoint,
    validate_training_config,
)


def train(config_path: Path) -> None:
    config = load_config(config_path)
    validate_training_config(config, with_temperature=False)
    student_config = load_model_config(ROOT / config["student_config"])
    tokenizer = make_tokenizer(student_config)
    dataloader = make_dataloader(config, tokenizer)

    training_device = device()
    model_dtype = config.get("model_dtype")
    if model_dtype not in (None, "auto"):
        raise ValueError("model_dtype must be 'auto' when specified")
    model = AutoModelForCausalLM.from_pretrained(
        student_config["model_name_or_path"],
        **({"torch_dtype": model_dtype} if model_dtype else {}),
    ).to(training_device)
    model.config.pad_token_id = tokenizer.pad_token_id
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])

    for epoch in range(config["epochs"]):
        model.train()
        total_loss = 0.0
        for batch in dataloader:
            input_ids = batch["input_ids"].to(training_device)
            attention_mask = batch["attention_mask"].to(training_device)
            labels = batch["labels"].to(training_device)
            optimizer.zero_grad()
            loss = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            ).loss
            loss.backward()
            optimizer.step()
            total_loss += loss.detach().item()
        average_loss = total_loss / len(dataloader)
        print(f"epoch {epoch + 1}/{config['epochs']} loss={average_loss:.6f}")

    save_checkpoint(model, tokenizer, ROOT / config["output_dir"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Supervised fine-tune the student model."
    )
    parser.add_argument("--config", type=Path, default=ROOT / "config/sft.json")
    train(parser.parse_args().config)
