# Training data

Training scripts read JSON Lines files with one non-empty `text` field per
record. For example:

```json
{"text": "An example training passage."}
```

By default, both SFT and KL training use `data/train.jsonl`. No training data
is included in this repository.
