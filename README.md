# BOOSTillation

This repository contains scaffolding for comparing student-model supervised
fine-tuning (SFT), teacher-to-student KL distillation, and a separately
implemented BOOST method. Two teacher/student pairs are configured:

- Qwen2.5: 3B teacher and 0.5B student
- Llama 3.2: 3B teacher and 1B student

## Setup

From the repository root, install the small runtime dependency set:

```bash
python -m pip install -r requirements.txt
```

Family-specific model settings are in `config/qwen/` and `config/llama/`.
Their `model_name_or_path` values are Hugging Face Hub IDs. Transformers
downloads model files to the Hugging Face cache on first use; the weights are
not stored in Git. Each model config can optionally set
`tokenizer_name_or_path`; otherwise its model source is used as the tokenizer
source. Token-level KL distillation requires the teacher and student
tokenizers within each family to have identical vocabularies and special
tokens.

The Llama 3.2 repositories are gated. Request/accept access to both models on
Hugging Face, then authenticate on the training machine with:

```bash
hf auth login
```

Do not put the access token in this repository.

Add your JSONL training file at `data/train.jsonl`; each line must be a JSON
object with a non-empty `text` field. See [data/README.md](data/README.md).
Training parameters are in each family's `sft.json` and `kl.json`.

## Training

Run from the repository root, selecting a family-specific config:

```bash
python -m src.sft.train --config config/qwen/sft.json
python -m src.kl.train --config config/qwen/kl.json
python -m src.sft.train --config config/llama/sft.json
python -m src.kl.train --config config/llama/kl.json
```

Family-specific outputs are saved under `models/qwen/` and `models/llama/`.
Model checkpoints and experiment results are excluded from version control.

BOOST is not implemented by these scripts. The `models/boost/` directory is
reserved for that experiment's checkpoint.