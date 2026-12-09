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

## Response evaluation

Compare paired teacher/student responses on held-out prompts with:

```bash
python -m src.metrics.evaluate \
  --input results/qwen/test_responses.jsonl \
  --output results/qwen/metrics.json
```

Each JSONL record must contain `teacher_response` and `student_response`, and
either a text `prompt` or a `messages` list. The loader also accepts the
project's existing `completion` field as the teacher response and
`student_completion` as the student response. Evaluation reports:

- Mean cosine similarity between masked-mean embeddings from
  `sentence-transformers/all-MiniLM-L6-v2`.
- Mean per-prompt student/teacher word-count ratio.
- Mean case-insensitive unigram F1 as lexical overlap.
- Prompt-response discriminator accuracy, empirical advantage (`accuracy -
  0.5`), and ROC AUC. By default, the discriminator uses DistilBERT and
  RoBERTa with three seeds; all responses for a prompt stay in the same
  80/20 train/test split.

The paper names response-length ratio and lexical overlap without specifying
their tokenization or aggregation formulas. This implementation uses Unicode
word tokens, averages per-prompt length ratios and unigram F1 scores, and
labels teacher responses 0 and student responses 1. The required encoder and
discriminator weights are downloaded from Hugging Face on first use and cached
locally.

### BOOST resource overhead

The `src.metrics.space` utilities compare pre/post-BOOST checkpoint bytes on
disk and in-memory parameter/buffer payload size. The `src.metrics.time`
utilities benchmark both models on the same inputs and report relative
per-input inference latency. Pass `device="cuda"` or `device="mps"` when
benchmarking asynchronous accelerator inference so timings include device
synchronization. Wrap the BOOST call with `run_boost_with_timing` to record its
wall-clock training duration:

```python
from pathlib import Path

from src.metrics.space import compare_checkpoint_sizes
from src.metrics.time import compare_inference_times, run_boost_with_timing

_, boost_training_seconds = run_boost_with_timing(boosted_model.BOOST)
space = compare_checkpoint_sizes(Path("models/pre_boost"), Path("models/post_boost"))
latency = compare_inference_times(
    pre_boost_inference, post_boost_inference, held_out_inputs, device="mps"
)
```

Inference callables should use the same generation or prediction workload and
decoding settings; `held_out_inputs` should contain the identical prompt
batches for both models.

Run the full comparison using the existing family data and SFT/KL checkpoints:

```bash
python -m src.metrics.run_full_experiment
```

This uses every training record as one BOOST prefix, all 30 BOOST tests, and
the full test-prompt split. It does not retrain the SFT/KL checkpoints. The
four separate logs and their JSON reports are written under
`results/full_boost_evaluation/`.
Existing non-BOOST response files are reused when their input records,
checkpoint files, and generation settings match. Use `--regenerate-nonboosted`
to force fresh baseline generations.

To also save full-vocabulary probabilities for teacher-forced completion tokens
on both splits, add `--save-token-distributions`. Teacher arrays are shared per
family; each technique gets separate non-BOOST and BOOST arrays. The `.npy`
arrays can be memory-mapped, and each has an `.index.json` sidecar with example
offsets and target token IDs. Prompt positions are excluded. At the default
full-run size, expect about 421 GB (392 GiB) of distribution files before
metadata. FP16 probabilities are quantized and very small values may round to
zero, so KL computed from these files is approximate rather than exact.

```bash
python -m src.metrics.run_full_experiment \
  --output-dir results/full_boost_evaluation/all_combinations_full \
  --save-token-distributions
```

For a smaller deterministic sample that omits the CBOW test:

```bash
python -m src.metrics.run_full_experiment \
  --train-limit 100 \
  --test-limit 100 \
  --disable-cbow \
  --disable-context-dependent
```

When a limit is smaller than its split, records are sampled with seed 42.
`--disable-context-dependent` excludes the entire context-dependent test group.

To run only the Qwen SFT combination, add `--families qwen --techniques sft`.