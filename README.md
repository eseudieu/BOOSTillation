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
  RoBERTa with three seeds; records sharing `source_id` (or, when absent, a
  prompt) stay in the same 80/20 train/test split.

The paper names response-length ratio and lexical overlap without specifying
their tokenization or aggregation formulas. This implementation uses Unicode
word tokens, averages per-prompt length ratios and unigram F1 scores, and
labels teacher responses 0 and student responses 1. The required encoder and
discriminator weights are downloaded from Hugging Face on first use and cached
locally.

### Pre-BOOST evaluation on augmented prefixes

Run all four students on the 6,000 prepared training prefixes and 200 test
prompts per family, without running BOOST or saving distributions:

```bash
python -m src.metrics.run_baseline_evaluation \
  --output-dir results/baseline_evaluation
```

Add `--original-prompts-only` to evaluate just the 1,000 original training
prompts rather than all 6,000 augmented prefixes. The 200 test prompts and
metric settings are unchanged. This option does not require the K=5 prefix
file and ignores `--prefix-k` for evaluation.

The command uses the K=5 prefix files, the SFT/KL checkpoints, training and
test data, and the saved test references in
`results/full_boost_evaluation/all_combinations_full/teacher_references/`.
These artifacts are ignored by Git and must be copied to the GPU machine.
Use `--teacher-reference-dir` if the reference files are elsewhere. No teacher
model is loaded. Each student generates from the selected token prefix;
the teacher response is the remaining suffix of the saved completion. Test
references are checked against prompt IDs and messages, but their original
generation settings were not recorded.

Reports and resumable response files are written to
`results/baseline_evaluation/<family>/<technique>/<train|test>/`. Re-running
with matching inputs and settings resumes generation and reuses cached metrics.
The terminal and per-student log files show response generation counts,
embedding progress, and discriminator runs, epochs, and batches.
If generation inputs or settings change, choose a new output directory.
Updating the evaluator also changes response-cache signatures, even for
unchanged test prompts, so old caches cannot be resumed with this version.
The discriminator receives the decoded prefix as context and keeps the six
variants of each training source in one partition. Defaults use both
discriminator models and all three seeds; `--discriminator-models` and
`--seeds` can select smaller development runs.

The saved teacher completions were capped at 128 tokens, so their suffixes can
be short or empty, particularly near the end. Such cases affect interpretation:
the embedding and discriminator still see the empty text, and it may make
classification artificially easy. All pairs contribute to cosine, unigram F1,
and discriminator metrics. Length ratio is undefined for teacher text without
word tokens; the report excludes those pairs from that metric and includes
`response_length_ratio_num_pairs` and `response_length_ratio_excluded_pairs`.
The K=5 files currently contain 51 such Qwen and 55 such Llama training
references.

### Evaluating saved BOOST adapters

Copy the current `src/` code and each adapter to the GPU, preserving the
paths below. For example, from the Mac (replace the SSH key path as needed):

```bash
cd /path/to/BOOSTillation
KEY="$HOME/.ssh/YOUR_PRIVATE_KEY"
HOST="ubuntu@YOUR_GPU_IP"
rsync -avR --partial --progress --exclude='__pycache__/' \
  -e "ssh -i '$KEY' -o IdentitiesOnly=yes" \
  src/ \
  results/full_boost_evaluation/qwen_sft_k5_local/qwen/sft/boost_adapter.pt \
  results/full_boost_evaluation/qwen_kl_k5_local/qwen/kl/boost_adapter.pt \
  results/full_boost_evaluation/llama_sft_k5_boost_only/llama/sft/boost_adapter.pt \
  results/full_boost_evaluation/llama_kl_k5_boost_only/llama/kl/boost_adapter.pt \
  "$HOST:~/BOOSTillation/"
```

On the GPU, activate the environment and run each combination:

```bash
cd ~/BOOSTillation
source .venv/bin/activate
python -m src.metrics.run_boosted_evaluation --family qwen --technique sft \
  --adapter results/full_boost_evaluation/qwen_sft_k5_local/qwen/sft/boost_adapter.pt
python -m src.metrics.run_boosted_evaluation --family qwen --technique kl \
  --adapter results/full_boost_evaluation/qwen_kl_k5_local/qwen/kl/boost_adapter.pt
python -m src.metrics.run_boosted_evaluation --family llama --technique sft \
  --adapter results/full_boost_evaluation/llama_sft_k5_boost_only/llama/sft/boost_adapter.pt
python -m src.metrics.run_boosted_evaluation --family llama --technique kl \
  --adapter results/full_boost_evaluation/llama_kl_k5_boost_only/llama/kl/boost_adapter.pt
```

The evaluator loads the saved CBOW weights without retraining, rebuilds the
other tests using the original 1,000 training records, and applies the saved
updates at each generated token. It uses the same 6,000 augmented training
prefixes, 200 test prompts, and metric defaults as the pre-BOOST evaluator.
Responses and reports are resumable under
`results/boosted_evaluation/<family>/<technique>/<train|test>/`; baseline
outputs are left untouched. Add `--generation-only` to save responses without
running metrics. Add `--original-prompts-only` to evaluate the same original
training prompts as a baseline run with that option; all 1,000 training
records are still used to reconstruct the saved BOOST tests.

The existing adapters do not identify their source checkpoints or training
data, so the evaluator cannot verify those pairings. Use each adapter with
its matching student checkpoint, tokenizer, and original family training data.
The notes above about truncated and empty saved teacher suffixes also apply to
these comparisons.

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
to force fresh baseline generations. To preserve previous BOOST results while
reusing their baseline responses, set `--baseline-output-dir` to the old
experiment root and `--output-dir` to a new one. Legacy responses without
generation metadata are reused with a warning and remain marked unverified.

To train BOOST on the prepared original and teacher-augmented prefixes, add
`--boost-prefix-k 5` after generating the prefix files as described in
[data/README.md](data/README.md). Prefixes from the same teacher completion
share a model forward pass. Without this option, BOOST continues to use one
prompt prefix per training record.

Add `--boost-only` to save the adapter and `boost_training.json` without
generating responses or evaluating metrics. This mode does not load test
prompts or teacher test references and cannot be combined with baseline
reuse, baseline regeneration, or distribution capture options.

Non-BOOST evaluation metrics are cached separately by response contents and
evaluation settings. Existing reports without cache metadata are not reused.
For a quicker development run, `--skip-discriminators` skips the classifier
training and explicitly reports discriminator metrics as unmeasured; the
default still runs both models and all three seeds. Alternatively, use
`--discriminator-models` and `--seeds` to select a smaller evaluation. These
development results are not directly comparable to the full evaluation.
To evaluate a saved response file later without rerunning BOOST or generation,
use `python -m src.metrics.evaluate --input <response-file> --output <report>`.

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