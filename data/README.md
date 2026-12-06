# Training data

Run the preparation tool from the repository root to download a reproducible
subset of UltraChat and generate teacher completions:

```bash
python -m src.data.prepare_ultrachat --family qwen
python -m src.data.prepare_ultrachat --family llama
```

The tool reads `train_sft` and `test_sft`, samples them with a fixed seed, and
uses the configured family teacher to greedily complete each training prompt.
It writes:

- `data/<family>/train.jsonl`: `id`, chat `messages`, teacher `completion`,
  and teacher model ID.
- `data/<family>/test_prompts.jsonl`: held-out prompt IDs and messages only.
- `data/<family>/metadata.json`: dataset, teacher, sample, and generation
  settings.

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
