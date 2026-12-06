import json
import tempfile
import unittest
from pathlib import Path

from src.common import make_dataloader
from src.data.prepare_ultrachat import collect_unique_prompts, prompt_messages


class CharacterTokenizer:
    pad_token_id = 0

    def apply_chat_template(
        self, messages, *, tokenize: bool, add_generation_prompt: bool
    ):
        text = "".join(
            f"<{message['role']}>{message['content']}" for message in messages
        )
        if add_generation_prompt:
            text += "<assistant>"
        return [ord(character) for character in text] if tokenize else text


class ConversationDataTests(unittest.TestCase):
    def test_prompt_selection_deduplicates_content_across_splits(self):
        seen_ids = set()
        seen_fingerprints = set()
        train = collect_unique_prompts(
            [
                {
                    "prompt_id": "train-1",
                    "messages": [{"role": "user", "content": "same prompt"}],
                },
                {
                    "prompt_id": "train-2",
                    "messages": [{"role": "user", "content": "another prompt"}],
                },
            ],
            "train_sft",
            2,
            seen_ids,
            seen_fingerprints,
        )
        test = collect_unique_prompts(
            [
                {
                    "prompt_id": "test-1",
                    "messages": [{"role": "user", "content": "same prompt"}],
                },
                {
                    "prompt_id": "test-2",
                    "messages": [{"role": "user", "content": "held out"}],
                },
            ],
            "test_sft",
            1,
            seen_ids,
            seen_fingerprints,
        )

        self.assertEqual(len(train), 2)
        self.assertEqual([record["id"] for record in test], ["test-2"])

    def test_ultrachat_prompt_drops_final_assistant_answer(self):
        messages = prompt_messages(
            {
                "messages": [
                    {"role": "user", "content": "first question"},
                    {"role": "assistant", "content": "first answer"},
                    {"role": "user", "content": "follow-up"},
                    {"role": "assistant", "content": "source answer"},
                ]
            }
        )
        self.assertEqual(
            messages,
            [
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "first answer"},
                {"role": "user", "content": "follow-up"},
            ],
        )

    def test_only_completion_tokens_are_labeled_and_padding_is_ignored(self):
        records = [
            {
                "id": "short",
                "messages": [{"role": "user", "content": "hi"}],
                "completion": "hello",
            },
            {
                "id": "long",
                "messages": [{"role": "user", "content": "a longer prompt"}],
                "completion": "a longer answer",
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / "train.jsonl"
            data_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            dataloader = make_dataloader(
                {"data_path": str(data_path), "batch_size": 2, "max_length": 64},
                CharacterTokenizer(),
            )
            batch = next(iter(dataloader))

        labels = batch["labels"]
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        for row in range(labels.shape[0]):
            target_positions = (labels[row] != -100).nonzero().flatten()
            self.assertGreater(target_positions.numel(), 0)
            first_target = int(target_positions[0])
            self.assertTrue(torch_all_ignored(labels[row, :first_target]))
            self.assertTrue(
                (labels[row, first_target:] == input_ids[row, first_target:])[
                    attention_mask[row].bool()[first_target:]
                ].all()
            )
            self.assertTrue(torch_all_ignored(labels[row, attention_mask[row] == 0]))


def torch_all_ignored(values):
    return bool((values == -100).all())


if __name__ == "__main__":
    unittest.main()
