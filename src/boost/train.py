from typing import Tuple, List
from collections.abc import Callable
from time import perf_counter

import torch

class BOOSTedModel:
    def __init__(
        self,
        p_0,
        dataloader,
        F: List[Tuple[Callable, float]],
        eps: float,
        p_star: Callable,
    ):
        if eps <= 0:
            raise ValueError("eps must be positive.")
        self.p_0 = p_0
        self.a = 1 # Coefficient for p_0

        # Distinguishing advantage threshold
        self.eps = eps

        self.F = F
        # List of tuples of function and corresponding proportion to p_0
        self.W = [0 for _ in F] # Weights for each function in F

        self.dataloader = []
        with torch.no_grad():
            for data in dataloader:
                p_star_values = self._as_vector(p_star(data)).detach().cpu()
                self.dataloader.append((data, p_star_values))
        if not self.dataloader:
            raise ValueError("dataloader must contain at least one batch.")

    @staticmethod
    def _as_vector(values, device=None):
        vector = torch.as_tensor(values, device=device)
        assert(vector.ndim == 1)

        if not vector.is_floating_point():
            vector = vector.float()

        return vector

    def _distribution_and_function_values(self, X):
        # Each model and distinguishing function returns one value per sample.
        p_0 = self._as_vector(self.p_0(X))
        assert(torch.all(p_0 >= 0))
        scores = self.a * p_0.clamp_min(torch.finfo(p_0.dtype).tiny).log()

        function_values = []
        for W_t, (F_t, _) in zip(self.W, self.F):
            values = self._as_vector(F_t(X), device=scores.device).to(
                dtype=scores.dtype
            )
            assert(values.shape == scores.shape)
            function_values.append(values)
            scores = scores + W_t * values

        return torch.softmax(scores, dim=0), function_values

    def __call__(self, X):
        return self._distribution_and_function_values(X)[0]

    def AUDIT(self, advantages, n_samples) -> int | None:
        advantages = self._as_vector(advantages)

        assert(advantages.numel() == len(self.F))
        assert(n_samples > 0)

        violations = torch.nonzero(
            advantages.abs() > self.eps * n_samples, as_tuple=True
        )[0]
        if violations.numel() == 0:
            return None
        
        return int(violations[0].item())

    def BOOST(self) -> float:
        start_time = perf_counter()
        while True:
            advantages = None
            n_samples = 0
            for data, p_star_values in self.dataloader:
                # Compute p - p*
                with torch.no_grad():
                    p, function_values = self._distribution_and_function_values(data)
                assert(p.shape == p_star_values.shape)

                delta_p = p - p_star_values.to(device=p.device, dtype=p.dtype)
                if advantages is None:
                    advantages = torch.zeros(
                        len(self.F), device=p.device, dtype=p.dtype
                    )
                for t, values in enumerate(function_values):
                    advantages[t] += torch.dot(values, delta_p)
                n_samples += delta_p.numel()

            assert(n_samples > 0)
            t = self.AUDIT(advantages, n_samples)
            if t is None:
                return perf_counter() - start_time

            eta = int(torch.sign(self.eps * advantages[t]).item())
            self.W[t] -= eta
            self.a -= eta * self.F[t][1]