import unittest
from contextlib import redirect_stdout
from io import StringIO

import torch

from src.boost.tests.cbow import CBOWNextTokenModel, CBOWNextTokenTest
from src.boost.train import BOOSTedModel
from src.utils import project_to_simplex


class BoostedModelTests(unittest.TestCase):
    def test_shared_test_directions_preserve_distinct_values_after_mutation(self):
        mask = torch.tensor([1.0, 0.0, 0.0])
        model = BOOSTedModel(
            p_0=lambda _: torch.tensor([0.3, 0.3, 0.4]),
            dataloader=[None],
            F=[lambda _: mask],
            eps=0.1,
            p_star=lambda _: torch.tensor([0.3, 0.3, 0.4]),
        )
        cache = {}
        _, first = model._distribution_and_function_values(None, direction_cache=cache)
        _, second = model._distribution_and_function_values(None, direction_cache=cache)
        self.assertIs(first[0], second[0])

        mask.copy_(torch.tensor([0.0, 1.0, 0.0]))
        _, third = model._distribution_and_function_values(None, direction_cache=cache)
        torch.testing.assert_close(first[0], torch.tensor([1.0, 0.0, 0.0]))
        torch.testing.assert_close(third[0], torch.tensor([0.0, 1.0, 0.0]))

    def test_sparse_cbow_updates_match_dense_updates(self):
        cbow = CBOWNextTokenTest(
            CBOWNextTokenModel(output_size=4, embedding_dim=2, hidden_dim=2),
            top_k=2,
            context_window=2,
            device=torch.device("cpu"),
        )
        data = {"input_ids": torch.tensor([[1, 2]])}
        model = BOOSTedModel(
            p_0=lambda _: torch.tensor([0.4, 0.3, 0.2, 0.1]),
            dataloader=[data],
            F=[cbow],
            eps=0.01,
            p_star=lambda _: torch.full((4,), 0.25),
        )
        model.W = [(0, 0.1)]
        dense, directions = model._distribution_and_function_values(data)
        sparse, compressed = model._distribution_and_function_values(
            data, direction_cache={}, sparse_cbow=True
        )
        torch.testing.assert_close(sparse, dense)
        delta = torch.tensor([0.2, -0.3, 0.1, 0.0])
        torch.testing.assert_close(
            delta[compressed[0].indices].sum() * compressed[0].value,
            torch.dot(delta, directions[0]),
        )

    def test_sparse_cbow_audit_matches_dense_reference_over_updates(self):
        cbow = CBOWNextTokenTest(
            CBOWNextTokenModel(output_size=4, embedding_dim=2, hidden_dim=2),
            top_k=2,
            context_window=2,
            device=torch.device("cpu"),
        )
        data = {"input_ids": torch.tensor([[1, 2]])}
        start = torch.tensor([0.4, 0.3, 0.2, 0.1])
        target = torch.full((4,), 0.25)

        class CaptureAudit(BOOSTedModel):
            def AUDIT(self, advantages):
                self.captured.append(advantages.clone())
                return 0

        model = CaptureAudit(
            p_0=lambda _: start,
            dataloader=[data],
            F=[cbow],
            eps=0.01,
            p_star=lambda _: target,
        )
        model.captured = []
        dense_direction = cbow(data)
        dense_direction /= torch.linalg.vector_norm(dense_direction)
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            model.BOOST(max_updates=2)
        scores = start.clone()
        for advantages in model.captured:
            expected = torch.dot(dense_direction, scores - target)
            torch.testing.assert_close(advantages[0], expected)
            step = -0.01 if expected > 0 else 0.01
            scores = scores + step * dense_direction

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
            F=[lambda data: torch.zeros_like(data["x"])],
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

    def test_audit_advantages_average_over_prefixes(self):
        batches = [{"x": torch.tensor([1.0])}, {"x": torch.tensor([2.0])}]

        class CountingModel(BOOSTedModel):
            def AUDIT(self, advantages):
                self.audited_advantages = advantages.clone()
                return None

        model = CountingModel(
            p_0=lambda _: torch.tensor([0.8, 0.2]),
            dataloader=batches,
            F=[lambda _: torch.tensor([1.0, 0.0])],
            eps=1.0,
            p_star=lambda _: torch.tensor([0.6, 0.4]),
        )

        model.BOOST()

        torch.testing.assert_close(model.audited_advantages, torch.tensor([0.2]))

    def test_audit_shuffles_test_order_reproducibly(self):
        test = lambda _: torch.tensor([1.0, 0.0])
        model = BOOSTedModel(
            p_0=lambda _: torch.tensor([0.5, 0.5]),
            dataloader=[None],
            F=[test, test, test],
            eps=0.01,
            p_star=lambda _: torch.tensor([0.5, 0.5]),
            audit_seed=42,
        )

        selected = [model.AUDIT(torch.ones(3)) for _ in range(12)]

        self.assertEqual(set(selected), {0, 1, 2})

    def test_squared_distance_potential_decreases_each_update(self):
        class PotentialTrackingModel(BOOSTedModel):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.potentials = []

            def AUDIT(self, advantages):
                squared_error = 0.0
                n_prefixes = 0
                for data, p_star_values in self.dataloader:
                    p, _ = self._distribution_and_function_values(data)
                    squared_error += torch.sum(
                        (p - p_star_values.to(device=p.device)) ** 2
                    ).item()
                    n_prefixes += 1
                self.potentials.append(squared_error / n_prefixes)
                return super().AUDIT(advantages)

        eps = 0.01
        model = PotentialTrackingModel(
            p_0=lambda _: torch.tensor([0.4, 0.4, 0.1, 0.1]),
            dataloader=[None],
            F=[lambda _: torch.tensor([1.0, 1.0, 0.0, 0.0])],
            eps=eps,
            p_star=lambda _: torch.tensor([0.3, 0.3, 0.2, 0.2]),
        )

        output = StringIO()
        with redirect_stdout(output):
            model.BOOST(max_updates=100, log_interval=1)

        self.assertGreater(len(model.potentials), 1)
        for before, after in zip(model.potentials, model.potentials[1:]):
            self.assertLessEqual(after, before - eps**2 + 1e-6)
        for _, signed_step in model.W:
            self.assertAlmostEqual(abs(signed_step), eps)
        self.assertIn("BOOST iteration 0: potential=", output.getvalue())
        self.assertIn(
            f"BOOST iteration {len(model.W)}: potential=",
            output.getvalue(),
        )

    def test_projection_keeps_each_output_on_the_probability_simplex(self):
        projected = project_to_simplex(torch.tensor([-0.2, 1.3]))

        torch.testing.assert_close(projected, torch.tensor([0.0, 1.0]))
        self.assertTrue(torch.all(projected >= 0))
        self.assertAlmostEqual(projected.sum().item(), 1.0)

    def test_model_projects_after_aggregating_all_updates(self):
        initial = torch.tensor([0.8, 0.15, 0.05])
        model = BOOSTedModel(
            p_0=lambda _: initial,
            dataloader=[None],
            F=[
                lambda _: torch.tensor([0.0, 0.0, -1.0]),
                lambda _: torch.tensor([0.0, 0.0, 1.0]),
            ],
            eps=0.1,
            p_star=lambda _: torch.full((3,), 1 / 3),
        )
        model.W = [(0, 0.5), (1, 0.5)]

        output = model(None)

        torch.testing.assert_close(output, initial)
        self.assertTrue(torch.all(output >= 0))
        self.assertAlmostEqual(output.sum().item(), 1.0)

    def test_boost_updates_without_changing_model_parameters(self):
        model_parameters = torch.nn.Parameter(torch.tensor([0.8, 0.2]))
        batch = {"p_star": torch.tensor([0.6, 0.4])}
        model = BOOSTedModel(
            p_0=lambda _: model_parameters,
            dataloader=[batch],
            F=[lambda _: torch.tensor([1.0, 0.0])],
            eps=0.01,
            p_star=lambda data: data["p_star"],
        )
        original_parameters = model_parameters.detach().clone()

        model.BOOST(max_updates=100)

        torch.testing.assert_close(model_parameters.detach(), original_parameters)
        self.assertGreater(len(model.W), 0)
        self.assertLess(
            torch.sum((model(batch) - batch["p_star"]) ** 2).item(),
            torch.sum((original_parameters - batch["p_star"]) ** 2).item(),
        )

    def test_boost_respects_requested_update_cap(self):
        class NeverConvergeModel(BOOSTedModel):
            audit_count = 0

            def AUDIT(self, advantages):
                self.audit_count += 1
                return 0

        model = NeverConvergeModel(
            p_0=lambda _: torch.tensor([0.8, 0.2]),
            dataloader=[{"p_star": torch.tensor([0.6, 0.4])}],
            F=[lambda _: torch.tensor([1.0, 0.0])],
            eps=0.01,
            p_star=lambda data: data["p_star"],
        )

        with self.assertRaisesRegex(RuntimeError, "did not converge within 2 updates"):
            model.BOOST(max_updates=2)

        self.assertEqual(model.audit_count, 3)
        self.assertEqual(len(model.W), 2)


if __name__ == "__main__":
    unittest.main()
