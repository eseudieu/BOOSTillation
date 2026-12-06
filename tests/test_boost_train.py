import unittest

import torch

from src.boost.train import BOOSTedModel


class BoostedModelTests(unittest.TestCase):
    def test_reference_distribution_is_precomputed_once(self):
        batches = [
            {"x": torch.tensor([1.0, 2.0])},
            {"x": torch.tensor([3.0, 4.0])},
        ]
        p_star_calls = []

        def p_star(data):
            p_star_calls.append(data)
            return torch.full_like(data["x"], 0.5)

        model = BOOSTedModel(
            p_0=lambda data: torch.ones_like(data["x"]),
            dataloader=batches,
            F=[(lambda data: torch.zeros_like(data["x"]), 1.0)],
            eps=1.0,
            p_star=p_star,
        )

        self.assertEqual(p_star_calls, batches)
        self.assertEqual(len(model.dataloader), len(batches))
        for (data, p_star_values), expected_data in zip(model.dataloader, batches):
            self.assertIs(data, expected_data)
            torch.testing.assert_close(p_star_values, torch.full((2,), 0.5))

        elapsed_seconds = model.BOOST()
        self.assertIsInstance(elapsed_seconds, float)
        self.assertGreaterEqual(elapsed_seconds, 0.0)
        self.assertEqual(p_star_calls, batches)


if __name__ == "__main__":
    unittest.main()
