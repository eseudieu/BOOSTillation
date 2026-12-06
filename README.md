# BOOSTillation

This repository contains scaffolding for comparing student-model supervised
fine-tuning (SFT), teacher-to-student KL distillation, and a separately
implemented BOOST method. The teacher and student model identifiers are
intentionally unset; add compatible causal language model sources before
training.

## Setup

From the repository root, install the small runtime dependency set:

```bash
python -m pip install -r requirements.txt
```

Set `model_name_or_path` in `config/teacher.json` and
`config/student.json`. Each can optionally set `tokenizer_name_or_path`;
otherwise its model source is used as the tokenizer source. Token-level KL
distillation requires the teacher and student tokenizers to have identical
vocabularies and special tokens.

Add your JSONL training file at `data/train.jsonl`; each line must be a JSON
object with a non-empty `text` field. See [data/README.md](data/README.md).
Training parameters and output locations are in `config/sft.json` and
`config/kl.json`.

## Training

Run commands from the repository root:

```bash
python -m src.sft.train
python -m src.kl.train
```

Use `--config path/to/config.json` to select an alternate experiment config.
SFT saves the fine-tuned student to `models/sft/`; KL saves the distilled
student to `models/kl/`. Checkpoints, the base model folders, and experiment
results are excluded from version control.

BOOST is not implemented by these scripts. The `models/boost/` directory is
reserved for that experiment's checkpoint.