import unittest

import torch

from src.boost.tests import (
    make_context_dependent_tests,
    make_frequency_band_tests,
    make_token_category_tests,
    make_word_start_or_punctuation_test,
)


class FakeTokenizer:
    all_special_ids = [3]

    def __len__(self) -> int:
        return 4

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return ["Ġcomplete", "ing", "!", "<|eos|>"]


class CategoryTokenizer:
    all_special_ids = [3, 15]
    tokens = [
        "Ġapple",
        "ple",
        "!",
        "<|eos|>",
        "Ġ42",
        "ĠHello",
        "Ċ",
        "Ġ?",
        "Ġrunning",
        "Ġhappiness",
        "Ġbeautiful",
        "Ġquickly",
        "Ġthe",
        "Ġabcdefgh",
        "Ġa",
        "<|unused|>",
    ]

    def __len__(self) -> int:
        return len(self.tokens)

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self.tokens[token_id] for token_id in ids]


class ContextTokenizer:
    all_special_ids: list[int] = []
    tokens = [
        "Ġ3",
        "7",
        ".",
        ",",
        "Ġkg",
        "Ġhello",
        "ĠWorld",
        "Ġworld",
        "(",
        ")",
        "[",
        "]",
        '"',
        "ĠYes",
        "ĠNo",
        "ĠThe",
        "ĠBecause",
        "Ċ",
        "Ġ-",
        "Ġitem",
        "Ġ#",
        "ĠПривет",
        "Ġмир",
        "Ġ你好",
        "ĠHello",
        "ĠWhat",
        "Ġis",
        "Ġit",
        "?",
        "ĠExplain",
        "ĠHere",
        "ĠSure",
        "Ġnot",
        "Ġonly",
        "Ġbut",
        "Ġeither",
        "Ġor",
        "Ġneither",
        "Ġnor",
        "Ġas",
        "Ġsoon",
        "Ġon",
        "Ġthe",
        "Ġother",
        "Ġhand",
    ]

    def __len__(self) -> int:
        return len(self.tokens)

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self.tokens[token_id] for token_id in ids]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        token = f"Ġ{text.strip()}"
        return [self.tokens.index(token)]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        pieces = []
        for token_id in ids:
            token = self.tokens[token_id]
            if token.startswith("Ġ") or token.startswith("▁"):
                pieces.append(" " + token[1:])
            elif token.startswith("Ċ"):
                pieces.append("\n" + token[1:])
            else:
                pieces.append(token)
        return "".join(pieces)


class WordBoundaryTestTests(unittest.TestCase):
    def test_builds_word_start_punctuation_and_special_token_mask(self) -> None:
        test = make_word_start_or_punctuation_test(FakeTokenizer(), output_size=6)

        self.assertTrue(
            torch.equal(
                test(torch.tensor([1])),
                torch.tensor([1, 0, 1, 1, 0, 0], dtype=torch.float32),
            )
        )

    def test_rejects_output_size_smaller_than_tokenizer(self) -> None:
        with self.assertRaises(ValueError):
            make_word_start_or_punctuation_test(FakeTokenizer(), output_size=3)


class TokenCategoryTests(unittest.TestCase):
    def test_builds_expected_token_category_masks(self) -> None:
        tests = make_token_category_tests(CategoryTokenizer(), output_size=18)
        expected = {
            "punctuation": [2, 7],
            "numeric": [4],
            "word_start": [0, 4, 5, 8, 9, 10, 11, 12, 13, 14],
            "continuation": [1],
            "uppercase_initial": [5],
            "lowercase_initial": [0, 1, 8, 9, 10, 11, 12, 13, 14],
            "whitespace_or_special": [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            "short_piece": [1, 2, 4, 7, 12, 14],
            "long_piece": [0, 5, 8, 9, 10, 11, 13],
            "pos_noun_heuristic": [9],
            "pos_verb_heuristic": [8],
            "pos_adjective_heuristic": [10],
            "pos_adverb_heuristic": [11],
            "pos_function_word_heuristic": [12, 14],
        }

        self.assertEqual(set(tests), set(expected))
        for name, positive_ids in expected.items():
            with self.subTest(name=name):
                mask = tests[name](torch.tensor([0, 1]))
                self.assertEqual(mask.shape, (18,))
                self.assertTrue(torch.all((mask == 0) | (mask == 1)))
                self.assertEqual(
                    torch.nonzero(mask, as_tuple=True)[0].tolist(),
                    positive_ids,
                )

    def test_context_dependent_tests_select_tokens_from_prefix_context(self) -> None:
        tokenizer = ContextTokenizer()
        tests = make_context_dependent_tests(tokenizer, output_size=len(tokenizer) + 2)

        self.assertEqual(
            set(tests),
            {
                "numeric_continuation",
                "quote_bracket_closure",
                "sentence_start",
                "markdown_structure",
                "prompt_intent",
                "language_script_continuity",
                "phrase_not_only_but",
                "phrase_either_or",
                "phrase_neither_nor",
                "phrase_as_soon_as",
                "phrase_on_the_other_hand",
            },
        )

        numeric = tests["numeric_continuation"](torch.tensor([0]))
        self.assertTrue(torch.all(numeric[[0, 1, 2, 3]] == 1))
        self.assertEqual(numeric[4].item(), 0)
        self.assertEqual(
            tests["numeric_continuation"](torch.tensor([5])).sum().item(),
            0,
        )

        closure = tests["quote_bracket_closure"](torch.tensor([8, 5]))
        self.assertEqual(closure[9].item(), 1)
        self.assertEqual(closure[11].item(), 0)
        self.assertEqual(
            tests["quote_bracket_closure"](torch.tensor([8, 5, 9])).sum().item(),
            0,
        )

        sentence_start = tests["sentence_start"](torch.tensor([5, 2]))
        self.assertEqual(sentence_start[6].item(), 1)
        self.assertEqual(sentence_start[7].item(), 0)

        markdown = tests["markdown_structure"](
            {
                "input_ids": torch.tensor([[17, 18, 0]]),
                "attention_mask": torch.tensor([[1, 1, 0]]),
            }
        )
        self.assertEqual(markdown[19].item(), 1)
        self.assertEqual(markdown[20].item(), 0)
        blank_line = tests["markdown_structure"](torch.tensor([17]))
        self.assertEqual(blank_line[18].item(), 1)
        self.assertEqual(blank_line[20].item(), 1)

        question_intent = tests["prompt_intent"](torch.tensor([25, 26, 27, 28]))
        self.assertEqual(question_intent[13].item(), 1)
        self.assertEqual(
            tests["prompt_intent"](torch.tensor([5])).sum().item(),
            0,
        )
        instruction_intent = tests["prompt_intent"](torch.tensor([29]))
        self.assertEqual(instruction_intent[30].item(), 1)

        script = tests["language_script_continuity"](torch.tensor([21]))
        self.assertEqual(script[22].item(), 1)
        self.assertEqual(script[5].item(), 0)

    def test_phrase_combination_tests_match_prefix_and_next_token(self) -> None:
        tokenizer = ContextTokenizer()
        tests = make_context_dependent_tests(tokenizer, output_size=len(tokenizer))
        cases = {
            "phrase_not_only_but": ([32, 33], 34),
            "phrase_either_or": ([35], 36),
            "phrase_neither_nor": ([37], 38),
            "phrase_as_soon_as": ([39, 40], 39),
            "phrase_on_the_other_hand": ([41, 42, 43], 44),
        }

        for name, (prefix, target_id) in cases.items():
            with self.subTest(name=name):
                mask = tests[name](torch.tensor(prefix))
                self.assertEqual(mask[target_id].item(), 1)
                self.assertEqual(mask.sum().item(), 1)
                self.assertEqual(tests[name](torch.tensor([5])).sum().item(), 0)

    def test_frequency_bands_use_training_token_counts_and_pad_model_vocab(self) -> None:
        tests = make_frequency_band_tests(
            [10, 1, 1, 20, 5, 8, 2, 1, 3, 4, 5, 6, 7, 0, 9, 0],
            output_size=18,
        )

        self.assertEqual(
            torch.nonzero(
                tests["frequency_rare"](torch.tensor([0])), as_tuple=True
            )[0].tolist(),
            [1, 2, 4, 6, 7, 8, 9, 10],
        )
        self.assertEqual(
            torch.nonzero(
                tests["frequency_common"](torch.tensor([0])), as_tuple=True
            )[0].tolist(),
            [0, 3, 5, 11, 12, 14],
        )
        self.assertEqual(
            torch.nonzero(
                tests["frequency_unseen"](torch.tensor([0])), as_tuple=True
            )[0].tolist(),
            [13, 15, 16, 17],
        )

    def test_frequency_bands_reject_invalid_counts(self) -> None:
        with self.assertRaises(ValueError):
            make_frequency_band_tests([0, 0], output_size=2)
        with self.assertRaises(ValueError):
            make_frequency_band_tests([1, -1], output_size=2)


if __name__ == "__main__":
    unittest.main()
