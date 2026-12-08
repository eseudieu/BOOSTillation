from collections.abc import Callable, Sequence
from math import isfinite
import random
from time import perf_counter

import torch


class BOOSTedModel:
    """Apply additive BOOST updates while keeping outputs on the simplex."""

    def __init__(
        self,
        p_0: Callable,
        dataloader,
        F: Sequence[Callable],
        eps: float,
        p_star: Callable,
        *,
        audit_seed: int | None = None,
    ):
        if not isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive.")
        self.p_0 = p_0
        self.eps = eps
        self.F = list(F)
        self._audit_rng = random.Random(audit_seed)
        if not all(callable(test) for test in self.F):
            raise TypeError("Each BOOST test must be callable.")
        # Keep ordered steps because projection makes their order significant.
        self.W: list[tuple[int, float]] = []

        self.dataloader = []
        with torch.no_grad():
            for data in dataloader:
                p_star_values = self._as_vector(p_star(data))
                self._validate_distribution(p_star_values, "p_star")
                p_star_values = p_star_values / p_star_values.sum()
                self.dataloader.append((data, p_star_values.cpu()))
        if not self.dataloader:
            raise ValueError("dataloader must contain at least one batch.")

    @staticmethod
    def _as_vector(values, device=None) -> torch.Tensor:
        vector = torch.as_tensor(values, device=device)
        if vector.ndim != 1 or vector.numel() == 0:
            raise ValueError("Model, target, and test outputs must be 1D vectors.")
        return vector.to(dtype=torch.float32)

    @staticmethod
    def _validate_distribution(values: torch.Tensor, name: str) -> None:
        if not torch.isfinite(values).all() or torch.any(values < 0):
            raise ValueError(f"{name} must contain finite, non-negative values.")
        if not torch.isclose(
            values.sum(),
            values.new_tensor(1.0),
            rtol=1e-4,
            atol=1e-5,
        ):
            raise ValueError(f"{name} must sum to 1.")

    @staticmethod
    def _project_to_simplex(values: torch.Tensor) -> torch.Tensor:
        sorted_values = torch.sort(values, descending=True).values
        cumulative = sorted_values.cumsum(dim=0) - 1
        indices = torch.arange(
            1, values.numel() + 1, device=values.device, dtype=values.dtype
        )
        active = sorted_values - cumulative / indices > 0
        rho = int(active.sum().item())
        threshold = cumulative[rho - 1] / rho
        return (values - threshold).clamp_min(0)

    def _distribution_and_function_values(self, X):
        p = self._as_vector(self.p_0(X))
        if not torch.isfinite(p).all() or torch.any(p < 0):
            raise ValueError("p_0 must contain finite, non-negative values.")
        mass = p.sum()
        if mass <= 0:
            raise ValueError("p_0 must have positive total mass.")
        p = p / mass

        function_values = []
        for test in self.F:
            values = self._as_vector(test(X), device=p.device)
            if values.shape != p.shape:
                raise ValueError("Each test output must match the model output shape.")
            if not torch.isfinite(values).all() or torch.any(values.abs() > 1):
                raise ValueError("Test outputs must be finite and bounded by 1.")
            norm = torch.linalg.vector_norm(values)
            if norm > 0:
                # Unit-L2 normalization bounds each prefix's quadratic update term.
                values = values / norm
            function_values.append(values)

        for test_index, signed_step in self.W:
            p = self._project_to_simplex(
                p + signed_step * function_values[test_index]
            )

        return p, function_values

    def __call__(self, X):
        return self._distribution_and_function_values(X)[0]

    def AUDIT(self, advantages) -> int | None:
        advantages = self._as_vector(advantages)
        if advantages.numel() != len(self.F):
            raise ValueError("There must be one advantage per test.")

        order = list(range(len(self.F)))
        self._audit_rng.shuffle(order)
        values = advantages.detach().cpu().tolist()
        return next(
            (index for index in order if abs(values[index]) > self.eps),
            None,
        )

    def BOOST(
        self,
        max_updates: int | None = None,
        log_interval: int | None = None,
    ) -> float:
        """Return when every test's mean prefix-level advantage is at most eps."""
        if max_updates is not None and max_updates < 1:
            raise ValueError("max_updates must be positive when specified.")
        if log_interval is not None and log_interval < 1:
            raise ValueError("log_interval must be positive when specified.")

        start_time = perf_counter()
        updates = 0
        current_distributions = []
        test_values_by_prefix = []
        for data, p_star_values in self.dataloader:
            with torch.no_grad():
                p, function_values = self._distribution_and_function_values(data)
            if p.shape != p_star_values.shape:
                raise ValueError("Model and target output shapes must match.")
            current_distributions.append(p)
            test_values_by_prefix.append(function_values)

        n_prefixes = len(self.dataloader)

        def potential() -> float:
            total = 0.0
            for (_, p_star_values), p in zip(
                self.dataloader, current_distributions
            ):
                target = p_star_values.to(device=p.device, dtype=p.dtype)
                total += torch.sum((p - target) ** 2).item()
            return total / n_prefixes

        if log_interval is not None:
            print(f"BOOST iteration 0: potential={potential():.10g}", flush=True)

        while True:
            advantages = torch.zeros(
                len(self.F),
                device=current_distributions[0].device,
                dtype=current_distributions[0].dtype,
            )
            for (data, p_star_values), p, function_values in zip(
                self.dataloader, current_distributions, test_values_by_prefix
            ):
                delta_p = p - p_star_values.to(device=p.device, dtype=p.dtype)
                for test_index, values in enumerate(function_values):
                    advantages[test_index] += torch.dot(values, delta_p)

            if not n_prefixes:
                raise ValueError("The BOOST domain must contain at least one point.")
            advantages /= n_prefixes

            test_index = self.AUDIT(advantages)
            if test_index is None:
                if log_interval is not None and updates % log_interval:
                    print(
                        f"BOOST iteration {updates}: "
                        f"potential={potential():.10g}",
                        flush=True,
                    )
                return perf_counter() - start_time
            if max_updates is not None and updates >= max_updates:
                raise RuntimeError(
                    f"BOOST did not converge within {max_updates} updates."
                )

            signed_step = -self.eps if advantages[test_index] > 0 else self.eps
            updated_distributions = []
            with torch.no_grad():
                for p, function_values in zip(
                    current_distributions, test_values_by_prefix
                ):
                    updated_distributions.append(
                        self._project_to_simplex(
                            p + signed_step * function_values[test_index]
                        )
                    )
            self.W.append((test_index, signed_step))
            current_distributions = updated_distributions
            updates += 1
            if log_interval is not None and updates % log_interval == 0:
                print(
                    f"BOOST iteration {updates}: potential={potential():.10g}",
                    flush=True,
                )
