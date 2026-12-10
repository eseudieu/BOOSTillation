import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from src.metrics.run_full_experiment import (
    _apply_updates,
    _build_tests,
    _format_presentation_summary,
    _generate_responses,
    _grouped_next_token_distributions,
    _load_augmented_prefix_groups,
    _next_token_distributions,
    _pair_records,
    _evaluate_split,
    _read_cached_responses,
    _run_combination,
    _save_token_distributions,
    _select_records,
    _teacher_forced_examples,
    _write_jsonl,
)


class ExperimentRunnerTests(unittest.TestCase):
    def test_boost_only_saves_training_without_generating_or_evaluating_responses(self):
        class FakeBooster:
            def __init__(self, **kwargs):
                self.W = [(0, -0.0002)]

            def BOOST(self, **kwargs):
                return 1.25

        model = MagicMock()
        model.to.return_value = model
        model.get_output_embeddings.return_value.weight = torch.zeros((2, 1))
        with TemporaryDirectory() as directory, patch(
            "src.metrics.run_full_experiment.load_config",
            return_value={"output_dir": "models/example"},
        ), patch(
            "src.metrics.run_full_experiment.AutoModelForCausalLM.from_pretrained",
            return_value=model,
        ), patch(
            "src.metrics.run_full_experiment._next_token_distributions",
            return_value=[torch.tensor([0.5, 0.5])],
        ), patch.dict(
            "src.metrics.run_full_experiment.teacher_distributions_by_family",
            {"qwen": [torch.tensor([0.6, 0.4])]},
        ), patch(
            "src.metrics.run_full_experiment.BOOSTedModel", FakeBooster,
        ), patch(
            "src.metrics.run_full_experiment.checkpoint_size_bytes", return_value=100,
        ), patch(
            "src.metrics.run_full_experiment.model_tensor_size_bytes", return_value=100,
        ), patch(
            "src.metrics.run_full_experiment._generate_responses",
        ) as generate, patch(
            "src.metrics.run_full_experiment._evaluate_split",
        ) as evaluate:
            root = Path(directory)
            result = _run_combination(
                "qwen", "sft", root, MagicMock(),
                [{"id": "a", "prompt": "question"}], [[1]], [[1]], [], [],
                ["teacher"], [], MagicMock(__len__=lambda self: 2), [lambda _: None],
                ["test"], None,
                model_config_path="example.json", max_prompt_length=384,
                max_new_tokens=128, batch_size=2, max_updates=10000,
                epsilon=0.0002, training_device=torch.device("cpu"),
                discriminator_models=("model",), seeds=(42,),
                regenerate_nonboosted=False, distribution_examples=None,
                boost_prefix_groups=None, skip_discriminators=False,
                baseline_output_root=None, boost_only=True,
            )
            output = root / "qwen" / "sft"
            self.assertTrue((output / "boost_adapter.pt").is_file())
            self.assertEqual(json.loads((output / "boost_training.json").read_text()), result)
            self.assertEqual(result["resources"]["boost_training_seconds"], 1.25)
            self.assertEqual(result["num_boost_prefixes"], 1)
            self.assertFalse((output / "baseline_manifest.json").exists())
            self.assertFalse((output / "train_nonboosted.jsonl").exists())
        generate.assert_not_called()
        evaluate.assert_not_called()

    def test_grouped_distributions_match_independent_prefix_forwards(self):
        groups = [[[1, 2], [1, 2, 3], [1, 2, 3, 4]], [[5, 6], [5, 6, 7]]]
        for config_type, model_type in (
            (Qwen2Config, Qwen2ForCausalLM),
            (LlamaConfig, LlamaForCausalLM),
        ):
            with self.subTest(model=model_type.__name__):
                config = config_type(
                    vocab_size=16,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                )
                model = model_type(config).eval()
                grouped = _grouped_next_token_distributions(model, groups, MagicMock())
                independent = _next_token_distributions(
                    model, [prefix for group in groups for prefix in group], MagicMock()
                )
                for actual, expected in zip(grouped, independent, strict=True):
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_augmented_prefix_groups_reject_stale_token_ids(self):
        records = [{"id": "a"}]
        rows = [
            {"source_id": "a", "teacher_prefix_length": 0, "input_ids": [1], "target_token_id": 2},
            {"source_id": "a", "teacher_prefix_length": 1, "input_ids": [1, 2], "target_token_id": 3},
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prefixes.jsonl"
            _write_jsonl(path, rows)
            self.assertEqual(
                _load_augmented_prefix_groups(
                    path, records, [[1]], [[2, 3, 99]], k=1, eos_token_id=99
                ),
                [[[1], [1, 2]]],
            )
            rows[1]["input_ids"] = [1, 9]
            _write_jsonl(path, rows)
            with self.assertRaisesRegex(ValueError, "no longer matches"):
                _load_augmented_prefix_groups(
                    path, records, [[1]], [[2, 3, 99]], k=1, eos_token_id=99
                )

    def test_baseline_metrics_cache_checks_inputs_and_evaluation_settings(self):
        records = [{"prompt": "p", "teacher_response": "t", "student_response": "s"}]
        with TemporaryDirectory() as directory, patch(
            "src.metrics.run_full_experiment.evaluate", return_value={"num_pairs": 1}
        ) as evaluate:
            path = Path(directory) / "baseline.json"
            kwargs = {
                "discriminator_models": ("model",),
                "seeds": (42,),
                "device_name": torch.device("cpu"),
                "cache_path": path,
            }
            for _ in range(2):
                _evaluate_split(MagicMock(), records, "train", "nonboosted", **kwargs)
            self.assertEqual(evaluate.call_count, 1)
            external_kwargs = {
                **kwargs,
                "cache_path": Path(directory) / "new_baseline.json",
                "cache_read_path": path,
            }
            _evaluate_split(
                MagicMock(), records, "train", "nonboosted", **external_kwargs
            )
            self.assertEqual(evaluate.call_count, 1)
            self.assertEqual(len(list(Path(directory).glob("new_baseline_*.json"))), 1)
            _evaluate_split(
                MagicMock(), records, "train", "nonboosted",
                include_discriminator=False, **kwargs
            )
            self.assertEqual(evaluate.call_count, 2)
            changed = [{**records[0], "student_response": "changed"}]
            _evaluate_split(MagicMock(), changed, "train", "nonboosted", **kwargs)
            self.assertEqual(evaluate.call_count, 3)

    def test_select_records_is_deterministic_and_enforces_available_count(self):
        records = [{"id": index} for index in range(10)]

        selected = _select_records(records, 4, "train")

        self.assertEqual(selected, _select_records(records, 4, "train"))
        self.assertEqual(len(selected), 4)
        self.assertTrue(all(record in records for record in selected))
        with self.assertRaisesRegex(ValueError, "cannot select 11"):
            _select_records(records, 11, "train")

    def test_cached_responses_are_reused_only_for_matching_inputs(self):
        prompts = [{"id": 1, "prompt": "question"}]
        teacher_responses = ["teacher answer"]
        cached_records = _pair_records(
            prompts,
            teacher_responses,
            ["cached student answer"],
        )
        logger = MagicMock()

        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "train_nonboosted.jsonl"
            _write_jsonl(path, cached_records)

            cached = _read_cached_responses(
                path, prompts, teacher_responses, logger
            )
            stale = _read_cached_responses(
                path,
                [{"id": 1, "prompt": "changed question"}],
                teacher_responses,
                logger,
            )

        self.assertEqual(cached, ["cached student answer"])
        self.assertIsNone(stale)

    def test_teacher_forced_examples_keep_completion_alignment_after_truncation(self):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.side_effect = (
            lambda messages, **kwargs: (
                [1, 2] if kwargs["add_generation_prompt"] else [1, 2, 3, 4]
            )
        )

        examples = _teacher_forced_examples(
            [
                {
                    "id": "record-1",
                    "messages": [{"role": "user", "content": "question"}],
                    "completion": "answer",
                }
            ],
            tokenizer,
            max_prompt_length=1,
        )

        self.assertEqual(
            examples,
            [
                {
                    "id": "record-1",
                    "input_ids": [2, 3],
                    "prompt_token_count": 1,
                    "target_token_ids": [3, 4],
                }
            ],
        )

    def test_token_distributions_are_saved_as_indexed_fp16_and_reused(self):
        class PositionAwareModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.parameter = torch.nn.Parameter(torch.zeros(1))
                self.output_embeddings = SimpleNamespace(weight=torch.zeros((3, 1)))
                self.forward_calls = 0

            def get_output_embeddings(self):
                return self.output_embeddings

            def forward(
                self,
                input_ids,
                attention_mask,
                logits_to_keep=0,
                position_ids=None,
            ):
                self.forward_calls += 1
                logits = torch.zeros((*input_ids.shape, 3))
                token_values = input_ids.float()
                logits[..., 0] = token_values
                logits[..., 2] = -token_values
                if logits_to_keep:
                    logits = logits[:, -logits_to_keep:, :]
                return SimpleNamespace(logits=logits)

        model = PositionAwareModel()
        examples = [
            {
                "id": "record-1",
                "input_ids": [7, 8, 2],
                "prompt_token_count": 2,
                "target_token_ids": [2, 3],
            },
            {
                "id": "record-2",
                "input_ids": [5],
                "prompt_token_count": 1,
                "target_token_ids": [1],
            }
        ]
        logger = MagicMock()

        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "train_nonboosted.npy"
            _save_token_distributions(
                model,
                examples,
                path,
                metadata={"family": "qwen", "variant": "nonboosted"},
                pad_token_id=0,
                batch_size=2,
                logger=logger,
            )
            saved = np.load(path)
            index = json.loads(path.with_suffix(".index.json").read_text())

            _save_token_distributions(
                model,
                examples,
                path,
                metadata={"family": "qwen", "variant": "nonboosted"},
                pad_token_id=0,
                batch_size=2,
                logger=logger,
            )

        self.assertEqual(saved.shape, (3, 3))
        self.assertEqual(saved.dtype, np.float16)
        expected = torch.softmax(
            torch.tensor([[8.0, 0.0, -8.0], [2.0, 0.0, -2.0], [5.0, 0.0, -5.0]]),
            dim=-1,
        ).numpy().astype(np.float16)
        np.testing.assert_allclose(saved, expected, atol=1e-3)
        self.assertEqual(index["records"][0]["offset"], 0)
        self.assertEqual(index["records"][0]["target_token_ids"], [2, 3])
        self.assertEqual(index["records"][1]["offset"], 2)
        self.assertEqual(index["records"][1]["target_token_ids"], [1])
        self.assertEqual(model.forward_calls, 1)

    def test_build_tests_can_omit_cbow_and_context_dependent_tests(self):
        with (
            patch(
                "src.metrics.run_full_experiment.make_token_category_tests",
                return_value={"token": object()},
            ),
            patch(
                "src.metrics.run_full_experiment.make_frequency_band_tests",
                return_value={"frequency": object()},
            ),
            patch(
                "src.metrics.run_full_experiment.make_context_dependent_tests",
                return_value={"context": object()},
            ) as make_context_tests,
            patch(
                "src.metrics.run_full_experiment.make_word_start_or_punctuation_test",
                return_value=object(),
            ),
            patch("src.metrics.run_full_experiment.make_cbow_test") as make_cbow,
        ):
            names, tests, cbow_test = _build_tests(
                tokenizer=object(),
                sequences=[],
                output_size=4,
                training_device=torch.device("cpu"),
                include_cbow=False,
                include_context_dependent=False,
            )

        self.assertEqual(
            names,
            ["token", "frequency", "word_start_or_punctuation"],
        )
        self.assertEqual(len(tests), 3)
        self.assertIsNone(cbow_test)
        make_cbow.assert_not_called()
        make_context_tests.assert_not_called()

    def test_generation_projects_after_aggregating_all_updates(self):
        probabilities = torch.tensor([0.8, 0.15, 0.05])
        tests = [
            lambda _: torch.tensor([0.0, 0.0, -1.0]),
            lambda _: torch.tensor([0.0, 0.0, 1.0]),
        ]

        output = _apply_updates(
            probabilities,
            prefix=None,
            tests=tests,
            updates=[(0, 0.5), (1, 0.5)],
        )

        torch.testing.assert_close(output, probabilities)
        self.assertTrue(torch.all(output >= 0))
        self.assertAlmostEqual(output.sum().item(), 1.0)

    def test_generation_progress_includes_the_response_set_label(self):
        model = MagicMock()
        model.parameters.return_value = iter([torch.nn.Parameter(torch.zeros(1))])
        model.generate.return_value = torch.tensor([[1, 2]])
        tokenizer = MagicMock()
        tokenizer.return_value = {
            "input_ids": torch.tensor([[1]]),
            "attention_mask": torch.tensor([[1]]),
        }
        tokenizer.pad_token_id = 0
        tokenizer.batch_decode.return_value = ["response"]
        logger = MagicMock()

        _generate_responses(
            model,
            tokenizer,
            [{"messages": []}],
            max_prompt_length=8,
            max_new_tokens=2,
            batch_size=1,
            logger=logger,
            generation_label="boosted train",
            boosted_model=SimpleNamespace(W=[]),
            tests=[],
        )

        logger.info.assert_called_once_with(
            "Generated %d/%d %s responses",
            1,
            1,
            "boosted train",
        )

    def test_presentation_summary_compares_baseline_and_boosted_results(self):
        split_metrics = {
            "sentence_embedding_cosine_similarity": {"mean": 0.8},
            "lexical_overlap_unigram_f1": 0.4,
            "response_length_ratio_student_over_teacher": 1.1,
            "discriminator": {"mean_accuracy": 0.55, "mean_auc": 0.6},
        }
        boosted_metrics = {
            "sentence_embedding_cosine_similarity": {"mean": 0.82},
            "lexical_overlap_unigram_f1": 0.42,
            "response_length_ratio_student_over_teacher": 1.05,
            "discriminator": {"mean_accuracy": 0.51, "mean_auc": 0.52},
        }
        metrics = {
            "resources": {
                "boost_converged": True,
                "boost_updates": 12,
                "boost_training_seconds": 3.5,
                "adapter_bytes": 1_000_000,
            },
            "inference_latency": {
                "pre_boost": {"mean_milliseconds_per_input": 80.0},
                "post_boost": {"mean_milliseconds_per_input": 100.0},
                "latency_change_percent": 25.0,
            },
            "train_nonboosted": split_metrics,
            "train_boosted": boosted_metrics,
            "test_nonboosted": split_metrics,
            "test_boosted": boosted_metrics,
        }

        summary = _format_presentation_summary("qwen", "sft", metrics)

        self.assertIn("PRESENTATION SUMMARY: QWEN / SFT", summary)
        self.assertIn("HELD-OUT TEST (nonboosted -> boosted)", summary)
        self.assertIn("embedding cosine: 0.8000 -> 0.8200 (change +0.0200)", summary)
        self.assertIn("discriminator AUC: 0.6000 -> 0.5200", summary)

        for key in ("train_nonboosted", "train_boosted", "test_nonboosted", "test_boosted"):
            metrics[key] = {**metrics[key], "discriminator": None}
        self.assertIn(
            "discriminator: not measured",
            _format_presentation_summary("qwen", "sft", metrics),
        )


if __name__ == "__main__":
    unittest.main()
