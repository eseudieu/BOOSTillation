import unittest

import torch

from src.boost.tests import make_cbow_test


class CBOWTest(unittest.TestCase):
    def test_trains_predictor_and_returns_top_k_vocabulary_mask(self) -> None:
        test = make_cbow_test(
            [[1, 2, 3, 4], [1, 2, 4, 3]],
            output_size=6,
            top_k=2,
            context_window=3,
            embedding_dim=4,
            hidden_dim=8,
            batch_size=2,
            epochs=2,
            device="cpu",
        )

        prefix = {
            "input_ids": torch.tensor([[5, 1, 2, 3]]),
            "attention_mask": torch.tensor([[0, 1, 1, 1]]),
        }
        logits = test.logits(prefix)
        mask = test(prefix)

        self.assertEqual(logits.shape, (6,))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(
            torch.allclose(logits, test.logits(torch.tensor([1, 2, 3])))
        )
        self.assertEqual(mask.sum().item(), 2)
        self.assertTrue(torch.all((mask == 0) | (mask == 1)))

    def test_rejects_training_data_without_next_token_pairs(self) -> None:
        with self.assertRaises(ValueError):
            make_cbow_test([[1]], output_size=2, device="cpu")


if __name__ == "__main__":
    unittest.main()
