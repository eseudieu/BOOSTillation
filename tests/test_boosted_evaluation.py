import logging
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from src.boost.tests import CBOWNextTokenModel
from src.metrics.run_boosted_evaluation import (
    _file_hash,
    _generate_boosted_batch,
    _generate_remaining,
    _load_adapter,
)
from src.metrics.run_full_experiment import _BoostLogitsProcessor, _apply_updates


class BoostedEvaluationTests(unittest.TestCase):
    def test_cli_passes_original_prompts_option(self):
        from src.metrics.run_boosted_evaluation import main

        with patch.object(
            sys, "argv",
            ["boosted", "--family", "qwen", "--technique", "sft",
             "--adapter", "adapter.pt", "--original-prompts-only"],
        ), patch("src.metrics.run_boosted_evaluation._run") as run, patch(
            "src.metrics.run_boosted_evaluation.device", return_value=torch.device("cpu")
        ):
            main()
        self.assertTrue(run.call_args.args[0].original_prompts_only)

    def test_adapter_loads_cbow_weights_without_training_and_rejects_bad_updates(self):
        torch.manual_seed(7)
        cbow = CBOWNextTokenModel(output_size=4, embedding_dim=3, hidden_dim=2)
        names = ["static", "cbow_top_32"]
        payload = {
            "test_names": names,
            "updates": [(1, -0.0002)],
            "cbow_state_dict": cbow.state_dict(),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.pt"
            torch.save(payload, path)
            with patch("src.metrics.run_boosted_evaluation._build_tests") as build:
                build.side_effect = lambda *args, **kwargs: (
                    names, [lambda _: torch.ones(4), kwargs["pretrained_cbow"]],
                    kwargs["pretrained_cbow"],
                )
                tests, updates = _load_adapter(
                    path, object(), [[1, 2]], 4, torch.device("cpu"), logging.getLogger("test")
                )
            self.assertEqual(updates, [(1, -0.0002)])
            for name, value in cbow.state_dict().items():
                torch.testing.assert_close(tests[1].model.state_dict()[name], value)
            self.assertEqual(tests[1].context_window, 32)
            self.assertEqual(tests[1].top_k, 4)
            payload["updates"] = [(2, 0.1)]
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "Invalid BOOST update"):
                _load_adapter(path, object(), [[1, 2]], 4, torch.device("cpu"), logging.getLogger("test"))

    def test_processor_applies_updates_to_each_unpadded_context(self):
        seen = []
        def test(prefix):
            seen.append((prefix["input_ids"].tolist(), prefix["attention_mask"].tolist()))
            return torch.tensor([0.0, 1.0, 0.0])

        updates = [(0, 0.1), (0, -0.05)]
        mask = torch.tensor([[1, 1], [0, 1]])
        input_ids = torch.tensor([[2, 1, 0], [0, 2, 1]])
        scores = torch.tensor([[0.5, 0.0, -0.5], [0.1, 0.2, 0.3]])
        processor = _BoostLogitsProcessor(updates, [test], mask)
        result = processor(input_ids, scores)
        for row in range(2):
            expected = _apply_updates(
                torch.softmax(scores[row], dim=-1),
                {"input_ids": input_ids[row:row+1], "attention_mask": torch.cat((mask[row], torch.ones(1, dtype=torch.long))).unsqueeze(0)},
                [lambda _: torch.tensor([0.0, 1.0, 0.0])],
                updates,
            )
            torch.testing.assert_close(result[row].exp(), expected)
        self.assertEqual(seen, [([[2, 1, 0]], [[1, 1, 1]]), ([[0, 2, 1]], [[0, 1, 1]])])

    def test_generation_passes_processor_and_preserves_full_prefixes(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))

            def generate(self, input_ids, attention_mask, logits_processor, **kwargs):
                self.inputs = input_ids.tolist()
                self.mask = attention_mask.tolist()
                self.processor = logits_processor[0]
                return torch.cat((input_ids, torch.tensor([[8], [9]])), dim=1)

        model = Model()
        tokenizer = MagicMock(pad_token_id=0)
        tokenizer.batch_decode.side_effect = lambda ids, **kwargs: [str(row[0].item()) for row in ids]
        result = _generate_boosted_batch(model, tokenizer, [[1, 2, 3], [4]], [], [], max_new_tokens=2)
        self.assertEqual(model.inputs, [[1, 2, 3], [0, 0, 4]])
        self.assertEqual(model.mask, [[1, 1, 1], [0, 0, 1]])
        self.assertEqual(model.processor.updates, [])
        self.assertEqual(result, ["8", "9"])

    def test_generation_resumes_at_first_missing_response(self):
        examples = [
            {"id": str(i), "input_ids": [i], "prompt": "p", "teacher_response": "t"}
            for i in range(3)
        ]
        cached = [{**{k: v for k, v in examples[0].items() if k != "input_ids"}, "student_response": "one"}]
        with tempfile.TemporaryDirectory() as directory, patch(
            "src.metrics.run_boosted_evaluation._generate_boosted_batch",
            return_value=["two", "three"],
        ) as generate:
            _generate_remaining(
                None, None, [], [], examples, cached, Path(directory),
                max_new_tokens=2, batch_size=2, logger=MagicMock(),
            )
            self.assertEqual(generate.call_args.args[2], [[1], [2]])
            self.assertEqual([row["student_response"] for row in cached], ["one", "two", "three"])

    def test_file_hash_changes_with_adapter_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.pt"
            path.write_bytes(b"first")
            first = _file_hash(path)
            path.write_bytes(b"second")
            self.assertNotEqual(first, _file_hash(path))


if __name__ == "__main__":
    unittest.main()
