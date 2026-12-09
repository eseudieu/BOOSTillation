# Training data

Run the preparation tool from the repository root to download a reproducible
subset of UltraChat and generate teacher completions:

```bash
python -m src.data.prepare_ultrachat --family qwen
python -m src.data.prepare_ultrachat --family llama
```

The tool samples `train_sft` for training and validation and reserves
`test_sft` for final testing. By default it selects 1,000 training prompts,
100 validation prompts, and 200 test prompts with a fixed seed. It filters
duplicate prompt IDs and exact duplicate message histories across all three
sets, then uses the configured family teacher to greedily complete training
and validation prompts. It writes:

- `data/<family>/train.jsonl`: `id`, chat `messages`, teacher `completion`,
  and teacher model ID.
- `data/<family>/validation.jsonl`: same format as training, held out for
  model selection and threshold tuning.
- `data/<family>/test_prompts.jsonl`: held-out prompt IDs and messages only.
- `data/<family>/metadata.json`: dataset, teacher, sample, and generation
  settings.

Do not train or tune against `test_prompts.jsonl`; use it only for the final
comparison. Override sample counts with `--train-limit`,
`--validation-limit`, and `--test-limit`.

Training records have this shape:

```json
{
  "id": "prompt-id",
  "messages": [{"role": "user", "content": "Your prompt"}],
  "completion": "Teacher-generated answer",
  "teacher": "model-id"
}
```

The SFT and KL dataloader renders the conversation with the selected model
family's chat template and ignores prompt tokens in the loss. KL compares
teacher and student distributions only at assistant completion tokens.
Prepared data is excluded from Git. Keep the metadata and prompt IDs with
experiment results for reproducibility.

## BOOST prefix augmentation

Generate one original prompt prefix and K randomly selected, distinct
teacher-continuation prefixes per training record:

```bash
python -m src.data.prepare_boost_prefixes --family qwen --k 5
python -m src.data.prepare_boost_prefixes --family llama --k 5
```

The local SFT checkpoint supplies the family tokenizer. With the defaults
(`--seed 42` and `--max-prompt-length 384`), the prompt is left-truncated to
384 tokens before appending between one and the full number of teacher content
tokens. The response end token itself is never appended. Sampling is without
replacement and fails if a response has fewer than K content tokens.

Each `data/<family>/boost_prefixes_k5.jsonl` row contains `id`, `source_id`,
`teacher_prefix_length`, `input_ids`, and `target_token_id` (the next teacher
token). The offset-zero row is the original prompt prefix. The script refuses
to overwrite existing files. These are token-prefix data, not saved probability
distributions. Pass `--boost-prefix-k 5` to the full experiment runner to use
them; the runner validates each prefix against the source records and the
requested prompt length.
