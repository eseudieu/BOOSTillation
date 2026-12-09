import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.metrics.distinguishability.discriminator import (
    binary_auc,
    binary_classification_metrics,
    _split_by_prompt,
)
from src.metrics.loss.response import (
    mean_cosine_similarity,
    mean_lexical_overlap,
    mean_response_length_ratio,
    mean_token_embedding,
)
from src.metrics.space.model import (
    compare_checkpoint_sizes,
    compare_model_tensor_sizes,
)
from src.metrics.time.model import (
    benchmark_inference_time,
    compare_inference_times,
    run_boost_with_timing,
)
from src.metrics.types import ResponsePair, load_response_pairs


class ResponseMetricTests(unittest.TestCase):
    def test_response_length_ratio_is_mean_student_to_teacher_word_count(self):
        pairs = [
            ResponsePair("one", "one two", "one two three"),
            ResponsePair("two", "one", ""),
        ]

        self.assertAlmostEqual(mean_response_length_ratio(pairs), 0.75)

    def test_response_length_ratio_rejects_empty_teacher_response(self):
        with self.assertRaisesRegex(ValueError, "Teacher responses"):
            mean_response_length_ratio([ResponsePair("p", "", "answer")])

    def test_lexical_overlap_is_case_insensitive_unigram_f1(self):
        pairs = [ResponsePair("p", "red red blue!", "RED blue green")]

        self.assertAlmostEqual(mean_lexical_overlap(pairs), 2 / 3)

    def test_mean_token_embedding_excludes_padding(self):
        embeddings = torch.tensor(
            [[[1.0, 3.0], [3.0, 5.0], [100.0, 100.0]]]
        )
        mask = torch.tensor([[1, 1, 0]])

        torch.testing.assert_close(
            mean_token_embedding(embeddings, mask),
            torch.tensor([[2.0, 4.0]]),
        )

    def test_cosine_similarity_averages_paired_embeddings(self):
        teacher = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        student = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

        self.assertAlmostEqual(mean_cosine_similarity(teacher, student), 0.5)

    def test_jsonl_loader_accepts_project_chat_record_shape(self):
        record = {
            "messages": [{"role": "user", "content": "question"}],
            "completion": "teacher answer",
            "student_completion": "student answer",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pairs.jsonl"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")

            pairs = load_response_pairs(path)

        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].prompt, "user: question")
        self.assertEqual(pairs[0].teacher_response, "teacher answer")
        self.assertEqual(pairs[0].student_response, "student answer")


class DiscriminatorMetricTests(unittest.TestCase):
    def test_auc_handles_ordering_and_tied_scores(self):
        self.assertEqual(binary_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75)
        self.assertEqual(binary_auc([0, 1], [0.5, 0.5]), 0.5)

    def test_accuracy_advantage_and_auc_follow_paper_labels(self):
        metrics = binary_classification_metrics(
            [0, 0, 1, 1], [0.1, 0.7, 0.8, 0.9]
        )

        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["advantage"], 0.25)
        self.assertAlmostEqual(metrics["auc"], 1.0)

    def test_prompt_split_keeps_all_responses_for_a_prompt_together(self):
        pairs = [
            ResponsePair(f"prompt-{index}", "teacher", "student")
            for index in range(10)
        ]

        train, test = _split_by_prompt(pairs, test_fraction=0.2, seed=42)

        self.assertFalse(train & test)
        self.assertEqual(train | test, {pair.prompt for pair in pairs})
        self.assertEqual(len(test), 2)


class ModelResourceMetricTests(unittest.TestCase):
    def test_checkpoint_size_comparison_reports_overhead(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pre = root / "pre"
            post = root / "post"
            pre.mkdir()
            post.mkdir()
            (pre / "weights.bin").write_bytes(b"1234")
            (post / "weights.bin").write_bytes(b"123456")

            metrics = compare_checkpoint_sizes(pre, post)

        self.assertEqual(metrics["pre_boost_bytes"], 4)
        self.assertEqual(metrics["post_boost_bytes"], 6)
        self.assertEqual(metrics["additional_bytes"], 2)
        self.assertEqual(metrics["post_to_pre_ratio"], 1.5)
        self.assertAlmostEqual(metrics["change_percent"], 50.0)

    def test_model_tensor_size_includes_parameters_and_buffers(self):
        before = torch.nn.Linear(2, 3, bias=False)
        after = torch.nn.Linear(4, 3, bias=False)

        metrics = compare_model_tensor_sizes(before, after)

        self.assertEqual(metrics["pre_boost_bytes"], 24)
        self.assertEqual(metrics["post_boost_bytes"], 48)
        self.assertEqual(metrics["post_to_pre_ratio"], 2.0)

    def test_inference_benchmark_runs_warmups_and_repetitions(self):
        calls = []

        metrics = benchmark_inference_time(
            calls.append, [1, 2], warmup_runs=1, repeats=2, device="cpu"
        )

        self.assertEqual(calls, [1, 1, 2, 1, 2])
        self.assertEqual(metrics["num_inputs"], 2)
        self.assertEqual(metrics["repeats"], 2)
        self.assertGreaterEqual(metrics["mean_seconds_per_input"], 0)

    def test_inference_comparison_reports_relative_latency(self):
        inputs = [torch.tensor([1]), torch.tensor([2])]
        metrics = compare_inference_times(
            lambda value: value + 1,
            lambda value: value + 2,
            inputs,
            warmup_runs=0,
            repeats=1,
            device="cpu",
        )

        self.assertIn("pre_boost", metrics)
        self.assertIn("post_boost", metrics)
        self.assertGreaterEqual(metrics["post_to_pre_latency_ratio"], 0)

    def test_boost_wrapper_returns_result_and_elapsed_time(self):
        result, elapsed = run_boost_with_timing(lambda: "done", device="cpu")

        self.assertEqual(result, "done")
        self.assertGreaterEqual(elapsed, 0)


if __name__ == "__main__":
    unittest.main()
