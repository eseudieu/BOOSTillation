import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from src.metrics.distinguishability.discriminator import (
    binary_auc,
    binary_classification_metrics,
    evaluate_discriminator_runs,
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
from src.metrics.evaluate import evaluate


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

    def test_empty_reference_is_loaded_and_excluded_only_from_length_ratio(self):
        records = [
            {"prompt": "p1", "source_id": "source", "teacher_response": "", "student_response": "x"},
            {"prompt": "p2", "source_id": "source", "teacher_response": "two words", "student_response": "one"},
            {"prompt": "p3", "teacher_response": "!", "student_response": ""},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pairs.jsonl"
            path.write_text("".join(json.dumps(record) + "\n" for record in records))
            pairs = load_response_pairs(path)
        with patch("src.metrics.evaluate.mean_sentence_embedding_cosine_similarity", return_value=0.5) as cosine:
            report = evaluate(pairs, include_discriminator=False)
        self.assertEqual(len(cosine.call_args.args[0]), 3)
        self.assertEqual(pairs[0].source_id, "source")
        self.assertEqual(report["num_pairs"], 3)
        self.assertEqual(report["response_length_ratio_student_over_teacher"], 0.5)
        self.assertEqual(report["response_length_ratio_num_pairs"], 1)
        self.assertEqual(report["response_length_ratio_excluded_pairs"], 2)

    def test_all_wordless_references_produce_null_ratio_and_keep_discriminator_pairs(self):
        pairs = [ResponsePair("p", "", "answer")]
        with patch("src.metrics.evaluate.mean_sentence_embedding_cosine_similarity", return_value=0.0), patch(
            "src.metrics.evaluate.evaluate_discriminator_runs", return_value={"mean_accuracy": 0.5}
        ) as discriminator:
            report = evaluate(pairs)
        self.assertIsNone(report["response_length_ratio_student_over_teacher"])
        self.assertEqual(report["response_length_ratio_excluded_pairs"], 1)
        self.assertEqual(discriminator.call_args.args[0], pairs)

    def test_evaluation_passes_progress_logger_to_both_metric_stages(self):
        logger = MagicMock()
        with patch("src.metrics.evaluate.mean_sentence_embedding_cosine_similarity", return_value=0.5) as cosine, patch(
            "src.metrics.evaluate.evaluate_discriminator_runs", return_value={}
        ) as discriminator:
            evaluate([ResponsePair("p", "teacher", "student")], progress_logger=logger)
        self.assertIs(cosine.call_args.kwargs["progress_logger"], logger)
        self.assertIs(discriminator.call_args.kwargs["progress_logger"], logger)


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

    def test_source_groups_keep_augmented_prefixes_together(self):
        pairs = [
            ResponsePair(f"context-{source}-{offset}", "teacher", "student", f"source-{source}")
            for source in range(10) for offset in range(6)
        ]
        train, test = _split_by_prompt(pairs, test_fraction=0.2, seed=42)
        self.assertFalse(train & test)
        self.assertEqual(len(test), 2)
        for source in range(10):
            memberships = [pair.source_id in test for pair in pairs if pair.source_id == f"source-{source}"]
            self.assertEqual(len(set(memberships)), 1)

    def test_discriminator_run_progress_includes_each_model_and_seed(self):
        logger = MagicMock()
        metrics = {"accuracy": 0.6, "advantage": 0.1, "auc": 0.7}
        with patch(
            "src.metrics.distinguishability.discriminator.evaluate_discriminator",
            return_value=metrics,
        ) as run:
            result = evaluate_discriminator_runs(
                [ResponsePair("p", "teacher", "student")],
                model_names=("one", "two"), seeds=(13, 42), progress_logger=logger,
            )
        self.assertEqual(len(result["runs"]), 4)
        self.assertEqual(run.call_count, 4)
        self.assertTrue(all(call.kwargs["progress_logger"] is logger for call in run.call_args_list))
        starts = [call.args for call in logger.info.call_args_list if call.args[0].startswith("Starting")]
        self.assertEqual([call[1:3] for call in starts], [(1, 4), (2, 4), (3, 4), (4, 4)])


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
