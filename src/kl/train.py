import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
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
    validate_training_config(config, with_temperature=True)
    teacher_config = load_model_config(ROOT / config["teacher_config"])
    student_config = load_model_config(ROOT / config["student_config"])
    teacher_device_name = config.get("teacher_device", "training")
    if teacher_device_name not in {"training", "cpu"}:
        raise ValueError("teacher_device must be 'training' or 'cpu'")
    teacher_tokenizer = make_tokenizer(teacher_config)
    tokenizer = make_tokenizer(student_config)
    if (
        teacher_tokenizer.get_vocab() != tokenizer.get_vocab()
        or teacher_tokenizer.special_tokens_map != tokenizer.special_tokens_map
    ):
        raise ValueError(
            "Teacher and student must use the same tokenizer vocabulary and "
            "special tokens for token-level KL distillation."
        )

    dataloader = make_dataloader(config, tokenizer)
    training_device = device()
    teacher_device = (
        torch.device("cpu")
        if teacher_device_name == "cpu"
        else training_device
    )
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_config["model_name_or_path"],
        torch_dtype="auto",
    ).to(teacher_device)
    student_dtype = config.get("student_dtype")
    if student_dtype not in (None, "auto"):
        raise ValueError("student_dtype must be 'auto' when specified")
    student = AutoModelForCausalLM.from_pretrained(
        student_config["model_name_or_path"],
        **({"torch_dtype": student_dtype} if student_dtype else {}),
    ).to(training_device)
    teacher.config.pad_token_id = tokenizer.pad_token_id
    student.config.pad_token_id = tokenizer.pad_token_id
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    optimizer = torch.optim.AdamW(student.parameters(), lr=config["learning_rate"])
    temperature = float(config["temperature"])

    for epoch in range(config["epochs"]):
        student.train()
        total_loss = 0.0
        for batch in dataloader:
            input_ids = batch["input_ids"].to(training_device)
            attention_mask = batch["attention_mask"].to(training_device)
            target_mask = batch["labels"][:, 1:].to(training_device) != -100
            optimizer.zero_grad()
            student_logits = student(
                input_ids=input_ids, attention_mask=attention_mask
            ).logits
            with torch.no_grad():
                teacher_logits = teacher(
                    input_ids=input_ids.to(teacher_device),
                    attention_mask=attention_mask.to(teacher_device),
                ).logits.to(training_device)
            if student_logits.shape != teacher_logits.shape:
                raise ValueError(
                    "Teacher and student output shapes differ; token-level KL "
                    "distillation requires matching vocabularies."
                )

            per_token_kl = F.kl_div(
                F.log_softmax(
                    student_logits[:, :-1].float() / temperature, dim=-1
                ),
                F.softmax(teacher_logits[:, :-1].float() / temperature, dim=-1),
                reduction="none",
            ).sum(dim=-1)
            loss = (
                (per_token_kl * target_mask).sum()
                / target_mask.sum().clamp_min(1)
                * temperature**2
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.detach().item()
        average_loss = total_loss / len(dataloader)
        print(f"epoch {epoch + 1}/{config['epochs']} loss={average_loss:.6f}")

    save_checkpoint(student, tokenizer, ROOT / config["output_dir"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Distill the student with teacher KL loss."
    )
    parser.add_argument("--config", type=Path, default=ROOT / "config/kl.json")
    train(parser.parse_args().config)
