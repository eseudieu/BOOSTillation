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

Do not put the access token in this repository. Qwen2.5 uses Alibaba's Qwen
Research License, which is limited to non-commercial purposes; review the
license for your intended use.

Prepare a small UltraChat pilot set for each family. The command downloads the
`train_sft` and `test_sft` splits, samples with a fixed seed, generates greedy
completions from that family's teacher, and writes the training examples plus
held-out prompts under `data/<family>/`:

```bash
python -m src.data.prepare_ultrachat --family qwen
python -m src.data.prepare_ultrachat --family llama
```

By default this prepares 1,000 training prompts, 100 validation prompts, and
200 test prompts. Training and validation prompts are sampled from
`train_sft`; test prompts come from `test_sft`. Exact duplicate message
histories and prompt IDs are filtered across the sets. Use `--train-limit`,
`--validation-limit`, `--test-limit`, `--seed`, and `--dataset-revision` to
control the sample. The generated data is local and ignored by Git. UltraChat's
dataset card lists an MIT license and notes its conversations were generated
by ChatGPT; review the card and your intended use before relying on it. See
[data/README.md](data/README.md) for the JSONL format.

The family-specific SFT/KL configs point to the resulting
`data/<family>/train.jsonl`. Use `validation.jsonl` for model selection and
BOOST threshold tuning; keep `test_prompts.jsonl` untouched until final
evaluation. Training parameters are in each family's `sft.json` and `kl.json`.

## Training

Run from the repository root, selecting a family-specific config:

```bash
python -m src.sft.train --config config/qwen/sft.json
python -m src.kl.train --config config/qwen/kl.json
python -m src.sft.train --config config/llama/sft.json
python -m src.kl.train --config config/llama/kl.json
```

Without `--config`, the training commands use the Qwen configs in
`config/sft.json` and `config/kl.json`.

Family-specific outputs are saved under `models/qwen/` and `models/llama/`.
Model checkpoints and experiment results are excluded from version control.

BOOST is not implemented by these scripts. The `models/boost/` directory is
reserved for that experiment's checkpoint.