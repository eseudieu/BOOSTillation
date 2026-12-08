from collections.abc import Mapping, Sequence
import math

import torch
from torch import nn
from torch.nn import functional as F

from .common import Prefix


class CBOWNextTokenModel(nn.Module):
    """A small mean-pooled context model with vocabulary-sized output logits."""

    def __init__(
        self,
        output_size: int,
        embedding_dim: int,
        hidden_dim: int,
    ):
        super().__init__()
        self.embedding = nn.Embedding(output_size, embedding_dim)
        self.output = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_size),
        )

    def forward(
        self,
        context_ids: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        embedded = self.embedding(context_ids)
        weights = context_mask.to(dtype=embedded.dtype).unsqueeze(-1)
        pooled = (embedded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        return self.output(pooled)


class CBOWNextTokenTest:
    """Use a trained CBOW predictor's top-k next-token set as a BOOST test."""

    def __init__(
        self,
        model: CBOWNextTokenModel,
        *,
        top_k: int,
        context_window: int,
        device: torch.device,
    ):
        self.model = model
        self.top_k = top_k
        self.context_window = context_window
        self.device = device

    def _context(self, prefix: Prefix) -> tuple[torch.Tensor, torch.Tensor]:
        attention_mask = None
        if isinstance(prefix, Mapping):
            if "input_ids" not in prefix:
                raise ValueError("A prefix mapping must contain input_ids.")
            token_ids = torch.as_tensor(prefix["input_ids"])
            attention_mask = prefix.get("attention_mask")
        else:
            token_ids = torch.as_tensor(prefix)

        if token_ids.ndim == 2:
            if token_ids.shape[0] != 1:
                raise ValueError("CBOW tests require one prefix at a time.")
            token_ids = token_ids[0]
        if token_ids.ndim != 1:
            raise ValueError("A prefix must be a 1D token sequence.")

        if attention_mask is not None:
            attention_mask = torch.as_tensor(attention_mask)
            if attention_mask.ndim == 2:
                if attention_mask.shape[0] != 1:
                    raise ValueError("CBOW tests require one prefix at a time.")
                attention_mask = attention_mask[0]
            if attention_mask.shape != token_ids.shape:
                raise ValueError("attention_mask must match input_ids.")
            token_ids = token_ids[
                attention_mask.to(device=token_ids.device, dtype=torch.bool)
            ]

        token_ids = token_ids.detach().to(device="cpu", dtype=torch.long)
        if token_ids.numel() == 0:
            raise ValueError("CBOW tests require a non-empty prefix.")
        if torch.any(token_ids < 0) or torch.any(
            token_ids >= self.model.embedding.num_embeddings
        ):
            raise ValueError("Prefix token IDs must be within the CBOW vocabulary.")

        token_ids = token_ids[-self.context_window :]
        context = torch.zeros(self.context_window, dtype=torch.long)
        mask = torch.zeros(self.context_window, dtype=torch.bool)
        context[-token_ids.numel() :] = token_ids
        mask[-token_ids.numel() :] = True
        return (
            context.unsqueeze(0).to(self.device),
            mask.unsqueeze(0).to(self.device),
        )

    def logits(self, prefix: Prefix) -> torch.Tensor:
        """Return the model's next-token logits for one token-ID prefix."""
        context_ids, context_mask = self._context(prefix)
        with torch.no_grad():
            return self.model(context_ids, context_mask).squeeze(0).cpu()

    def __call__(self, prefix: Prefix) -> torch.Tensor:
        logits = self.logits(prefix)
        top_ids = torch.topk(logits, self.top_k).indices
        mask = torch.zeros_like(logits)
        mask[top_ids] = 1
        return mask


def _training_examples(
    training_sequences: Sequence[Sequence[int] | torch.Tensor],
    output_size: int,
    context_window: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    contexts: list[list[int]] = []
    context_lengths: list[int] = []
    targets: list[int] = []
    for sequence in training_sequences:
        token_ids = torch.as_tensor(sequence)
        if token_ids.ndim != 1:
            raise ValueError("Each training sequence must be 1D.")
        if (
            token_ids.dtype == torch.bool
            or token_ids.is_floating_point()
            or token_ids.is_complex()
        ):
            raise ValueError("Training sequences must contain integer token IDs.")
        sequence_ids = token_ids.detach().cpu().tolist()
        if any(token_id < 0 or token_id >= output_size for token_id in sequence_ids):
            raise ValueError("Training token IDs must be within output_size.")

        for target_position in range(1, len(sequence_ids)):
            context_ids = sequence_ids[
                max(0, target_position - context_window) : target_position
            ]
            padded_context = [0] * (context_window - len(context_ids)) + context_ids
            contexts.append(padded_context)
            context_lengths.append(len(context_ids))
            targets.append(sequence_ids[target_position])

    if not targets:
        raise ValueError(
            "Training sequences must contain at least one next-token pair."
        )

    context_tensor = torch.tensor(contexts, dtype=torch.long)
    target_tensor = torch.tensor(targets, dtype=torch.long)
    context_mask = torch.arange(context_window).unsqueeze(0) >= (
        context_window - torch.tensor(context_lengths, dtype=torch.long).unsqueeze(1)
    )
    return context_tensor, context_mask, target_tensor


def _default_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_cbow_test(
    training_sequences: Sequence[Sequence[int] | torch.Tensor],
    output_size: int,
    *,
    top_k: int = 32,
    context_window: int = 32,
    embedding_dim: int = 64,
    hidden_dim: int = 128,
    batch_size: int = 128,
    epochs: int = 1,
    learning_rate: float = 1e-3,
    seed: int = 42,
    device: str | torch.device | None = None,
) -> CBOWNextTokenTest:
    """Train a CBOW next-token predictor and return its top-k BOOST test.

    Each sequence contributes one example for every token after its first:
    preceding token IDs are the context and the next token ID is the label.
    The returned test produces a binary vocabulary mask for the predictor's
    top-k logits at each prefix. Training uses full-vocabulary cross-entropy.
    """
    if output_size < 1:
        raise ValueError("output_size must be positive.")
    if not 1 <= top_k <= output_size:
        raise ValueError("top_k must be between 1 and output_size.")
    if context_window < 1 or embedding_dim < 1 or hidden_dim < 1:
        raise ValueError("context_window and model dimensions must be positive.")
    if batch_size < 1 or epochs < 1:
        raise ValueError("batch_size and epochs must be positive.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive.")

    contexts, context_mask, targets = _training_examples(
        training_sequences,
        output_size,
        context_window,
    )
    training_device = (
        torch.device(device) if device is not None else _default_device()
    )
    rng = torch.Generator(device="cpu").manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = CBOWNextTokenModel(output_size, embedding_dim, hidden_dim)
    model.to(training_device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    for _ in range(epochs):
        order = torch.randperm(targets.numel(), generator=rng)
        for start in range(0, targets.numel(), batch_size):
            batch_indices = order[start : start + batch_size]
            batch_contexts = contexts[batch_indices].to(training_device)
            batch_mask = context_mask[batch_indices].to(training_device)
            batch_targets = targets[batch_indices].to(training_device)

            optimizer.zero_grad()
            logits = model(batch_contexts, batch_mask)
            loss = F.cross_entropy(logits, batch_targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("CBOW training produced a non-finite loss.")
            loss.backward()
            optimizer.step()

    model.eval()
    return CBOWNextTokenTest(
        model,
        top_k=top_k,
        context_window=context_window,
        device=training_device,
    )
