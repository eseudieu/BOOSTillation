from collections.abc import Callable, Sequence
from math import isfinite
import random
from time import perf_counter
from typing import NamedTuple
import weakref

import torch

from src.boost.tests.cbow import CBOWNextTokenTest
from src.utils import as_vector, project_to_simplex, validate_distribution


class _SparseDirection(NamedTuple):
    indices: torch.Tensor
    value: torch.Tensor


def _add_direction(
    scores: torch.Tensor, direction: torch.Tensor | _SparseDirection, step: float
) -> None:
    if isinstance(direction, _SparseDirection):
        scores.index_add_(
            0, direction.indices, direction.value.expand(direction.indices.numel()) * step
        )
    else:
        scores.add_(direction * step)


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
        self.W: list[tuple[int, float]] = []

        self.dataloader = []
        with torch.no_grad():
            for data in dataloader:
                p_star_values = as_vector(p_star(data))
                validate_distribution(p_star_values, "p_star")
                p_star_values = p_star_values / p_star_values.sum()
                self.dataloader.append((data, p_star_values.cpu()))
        if not self.dataloader:
            raise ValueError("dataloader must contain at least one batch.")

    def _distribution_and_function_values(
        self, X, *, direction_cache=None, sparse_cbow: bool = False
    ):
        p = as_vector(self.p_0(X))
        if not torch.isfinite(p).all() or torch.any(p < 0):
            raise ValueError("p_0 must contain finite, non-negative values.")
        mass = p.sum()
        if mass <= 0:
            raise ValueError("p_0 must have positive total mass.")
        p = p / mass

        function_values = []
        for test_index, test in enumerate(self.F):
            if sparse_cbow and type(test) is CBOWNextTokenTest:
                logits = test.logits(X)
                if logits.shape != p.shape:
                    raise ValueError("Each test output must match the model output shape.")
                indices = torch.topk(logits, test.top_k).indices.to(device=p.device)
                norm = torch.linalg.vector_norm(
                    torch.ones(indices.numel(), device=p.device, dtype=torch.float32)
                )
                value = norm.reciprocal() if indices.numel() else norm
                function_values.append(_SparseDirection(indices, value))
                continue
            raw_values = test(X)
            cache_key = id(raw_values)
            cacheable = (
                direction_cache is not None
                and isinstance(raw_values, torch.Tensor)
                and not torch.is_inference(raw_values)
            )
            if cacheable:
                cached = direction_cache.get(cache_key)
                if (
                    cached is not None
                    and cached[0]() is raw_values
                    and cached[1] == raw_values._version
                    and cached[2].device == p.device
                    and cached[2].shape == p.shape
                ):
                    function_values.append(cached[2])
                    continue
            values = as_vector(raw_values, device=p.device)
            if values.shape != p.shape:
                raise ValueError("Each test output must match the model output shape.")
            if not torch.isfinite(values).all() or torch.any(values.abs() > 1):
                raise ValueError("Test outputs must be finite and bounded by 1.")
            norm = torch.linalg.vector_norm(values)
            if norm > 0:
                # Unit-L2 normalization bounds each prefix's quadratic update term.
                values = values / norm
            elif cacheable and values is raw_values:
                values = values.clone()
            if cacheable:
                def discard(_reference, key=cache_key, cache=direction_cache):
                    cache.pop(key, None)

                direction_cache[cache_key] = (
                    weakref.ref(raw_values, discard),
                    raw_values._version,
                    values,
                )
            function_values.append(values)

        for test_index, signed_step in self.W:
            direction = function_values[test_index]
            if isinstance(direction, _SparseDirection):
                _add_direction(p, direction, signed_step)
            else:
                p = p + signed_step * direction

        return p, function_values

    def __call__(self, X):
        scores, _ = self._distribution_and_function_values(X)
        return project_to_simplex(scores)

    def AUDIT(self, advantages) -> int | None:
        advantages = as_vector(advantages)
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
        direction_cache = {}
        for data, p_star_values in self.dataloader:
            with torch.no_grad():
                p, function_values = self._distribution_and_function_values(
                    data, direction_cache=direction_cache, sparse_cbow=True
                )
            current_distributions.append(p)
            test_values_by_prefix.append(function_values)
        direction_cache.clear()

        n_prefixes = len(self.dataloader)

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
                    if isinstance(values, _SparseDirection):
                        advantages[test_index] += (
                            delta_p[values.indices].sum() * values.value
                        )
                    else:
                        advantages[test_index] += torch.dot(values, delta_p)

            if not n_prefixes:
                raise ValueError("The BOOST domain must contain at least one point.")
            advantages /= n_prefixes

            test_index = self.AUDIT(advantages)
            if test_index is None:
                if log_interval is not None and updates % log_interval:
                    print(f"BOOST iteration {updates}: converged", flush=True,)
                return perf_counter() - start_time
            if max_updates is not None and updates >= max_updates:
                raise RuntimeError(f"BOOST did not converge within {max_updates} updates.")

            signed_step = -self.eps if advantages[test_index] > 0 else self.eps
            with torch.no_grad():
                for p, function_values in zip(
                    current_distributions, test_values_by_prefix
                ):
                    _add_direction(p, function_values[test_index], signed_step)
            self.W.append((test_index, signed_step))
            updates += 1
