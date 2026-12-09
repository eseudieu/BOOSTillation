import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import torch

from src.metrics.run_baseline_evaluation import (
    _cached_records,
    _generate_remaining,
    _generate_token_batch,
    _test_examples,
    _training_examples,
)


class BaselineEvaluationTests(unittest.TestCase):
    def test_training_suffixes_match_exact_prefix_offsets_including_eos(self):
        tokenizer = MagicMock(eos_token_id=99)
        tokenizer.decode.side_effect = lambda ids, **kwargs: ",".join(map(str, ids))
        groups = [[[10, 11], [10, 11, 1], [10, 11, 1, 2]]]
        with patch(
            "src.metrics.run_baseline_evaluation._prepare_training_records",
            return_value=([], [[1, 2, 99]], [[10, 11]]),
        ), patch(
            "src.metrics.run_baseline_evaluation._load_augmented_prefix_groups",
            return_value=groups,
        ):
            examples = _training_examples(
                [{"id": "a"}], tokenizer, Path("prefixes"), k=2, max_prompt_length=2
            )
        self.assertEqual([e["teacher_response"] for e in examples], ["1,2", "2", ""])
        self.assertEqual(examples[1]["input_ids"], [10, 11, 1])
        self.assertEqual(examples[1]["prompt"], "10,11,1")
        self.assertTrue(all(e["source_id"] == "a" for e in examples))

    def test_test_references_require_matching_messages(self):
        tokenizer = MagicMock()
        tokenizer.decode.return_value = "context"
        records = [{"id": "a", "messages": [{"role": "user", "content": "question"}]}]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "references.jsonl"
            path.write_text(json.dumps({**records[0], "completion": "answer"}) + "\n")
            with patch("src.metrics.run_baseline_evaluation._prompt_token_sequences", return_value=[[1, 2]]):
                result = _test_examples(records, tokenizer, path, max_prompt_length=5)
                self.assertEqual(result[0]["teacher_response"], "answer")
                path.write_text(json.dumps({"id": "a", "messages": [], "completion": "answer"}) + "\n")
                with self.assertRaisesRegex(ValueError, "mismatched"):
                    _test_examples(records, tokenizer, path, max_prompt_length=5)

    def test_generation_left_pads_without_truncating_augmented_prefix(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))

            def generate(self, input_ids, attention_mask, **kwargs):
                self.inputs = input_ids.tolist()
                self.mask = attention_mask.tolist()
                return torch.cat((input_ids, torch.tensor([[8], [9]])), dim=1)

        model = Model()
        tokenizer = MagicMock(pad_token_id=0)
        tokenizer.batch_decode.side_effect = lambda ids, **kwargs: [str(row[0].item()) for row in ids]
        result = _generate_token_batch(model, tokenizer, [[1, 2, 3], [4]], max_new_tokens=2)
        self.assertEqual(model.inputs, [[1, 2, 3], [0, 0, 4]])
        self.assertEqual(model.mask, [[1, 1, 1], [0, 0, 1]])
        self.assertEqual(result, ["8", "9"])

    def test_cache_resumes_and_rejects_mismatched_metadata(self):
        examples = [
            {"id": str(i), "input_ids": [i], "prompt": "p", "teacher_response": "t"}
            for i in range(3)
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory)
            cached = _cached_records(path, examples, "signature")
            with patch("src.metrics.run_baseline_evaluation._generate_token_batch", return_value=["one"]):
                _generate_remaining(
                    None, None, examples[:1], cached, path,
                    max_new_tokens=2, batch_size=1, logger=MagicMock(),
                )
            cached = _cached_records(path, examples, "signature")
            with patch("src.metrics.run_baseline_evaluation._generate_token_batch", return_value=["two", "three"]) as generate:
                _generate_remaining(
                    None, None, examples, cached, path,
                    max_new_tokens=2, batch_size=2, logger=MagicMock(),
                )
            self.assertEqual(generate.call_args.args[2], [[1], [2]])
            self.assertEqual(len(_cached_records(path, examples, "signature")), 3)
            with self.assertRaisesRegex(ValueError, "settings changed"):
                _cached_records(path, examples, "changed")


if __name__ == "__main__":
    unittest.main()
