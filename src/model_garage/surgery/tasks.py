"""
Scoring tasks: one number per item, the same items for every arm.

The built-in tasks are teacher-forced. They read the probability the model gives to a
known continuation, so there is no sampling, no generation length to choose, and the
same model always gets the same score. A task never truncates an item silently: an
item longer than ``max_tokens`` is an error.

Prompt and target are tokenised separately and their ids joined, so the tokeniser
cannot merge characters across the boundary between them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from typing import Protocol

import torch
import torch.nn as nn

from model_garage.surgery.checks import model_device


class Task(Protocol):
    """What the experiment runner needs from a scoring task."""

    name: str
    n_items: int
    binary: bool

    def score(self, model: nn.Module) -> torch.Tensor:
        """One float64 score per item, in a fixed item order, on the CPU."""

    def fingerprint(self) -> str:
        """A hash of the items and settings, so two results can be checked to match."""


def _encode(tokenizer, text, special: bool) -> list[int]:
    """Token ids for a piece of text. A list of ids is taken as already tokenised."""
    if not isinstance(text, str):
        return [int(t) for t in text]
    return list(tokenizer(text, add_special_tokens=special)["input_ids"])


def _check_groups(groups: Sequence[str] | None, n_items: int) -> list[str] | None:
    """Per-item source labels: items from separate sources are separate measurements."""
    if groups is None:
        return None
    labels = [str(g) for g in groups]
    if len(labels) != n_items:
        raise ValueError(f"{len(labels)} group labels were given for {n_items} items")
    return labels


def _hash(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


class LogProbTask:
    """
    Log-probability the model gives to each target, given its prompt.

    ``items`` are ``(prompt, target)`` pairs. The score of an item is the mean (or sum)
    of the log-probabilities of the target's tokens. If the target should start with a
    space, put the space in the target.

    Either side can be given as a list of token ids instead of text, and is then used
    as it is. That is how to score a continuation another model produced, token for
    token, without decoding it and tokenising it again.
    """

    binary = False

    def __init__(
        self,
        tokenizer,
        items: Sequence[tuple[str, str]],
        *,
        name: str = "logprob",
        batch_size: int = 8,
        reduction: str = "mean",
        max_tokens: int | None = None,
        groups: Sequence[str] | None = None,
    ) -> None:
        if reduction not in ("mean", "sum"):
            raise ValueError("reduction must be 'mean' or 'sum'")
        if not items:
            raise ValueError("a task needs at least one item")
        self.name = name
        self.batch_size = int(batch_size)
        self.reduction = reduction
        self.items = [
            (
                p if isinstance(p, str) else [int(x) for x in p],
                t if isinstance(t, str) else [int(x) for x in t],
            )
            for p, t in items
        ]
        pad = getattr(tokenizer, "pad_token_id", None)
        if pad is None:
            pad = getattr(tokenizer, "eos_token_id", None)
        self._pad = 0 if pad is None else int(pad)
        start = getattr(tokenizer, "bos_token_id", None)
        if start is None:
            start = getattr(tokenizer, "eos_token_id", None)
        self._encoded: list[tuple[list[int], list[int]]] = []
        for i, (prompt, target) in enumerate(self.items):
            prompt_ids = _encode(tokenizer, prompt, True)
            target_ids = _encode(tokenizer, target, False)
            if not target_ids:
                raise ValueError(f"item {i}: the target has no tokens")
            if not prompt_ids:
                if start is None:
                    raise ValueError(
                        f"item {i}: the prompt has no tokens and the tokenizer has no start token"
                    )
                prompt_ids = [int(start)]
            if max_tokens is not None and len(prompt_ids) + len(target_ids) > max_tokens:
                raise ValueError(
                    f"item {i} has {len(prompt_ids) + len(target_ids)} tokens, more than "
                    f"max_tokens={max_tokens}; items are never truncated"
                )
            self._encoded.append((prompt_ids, target_ids))
        self.n_items = len(self._encoded)
        self.groups = _check_groups(groups, self.n_items)

    def fingerprint(self) -> str:
        return _hash(
            {
                "kind": "logprob",
                "reduction": self.reduction,
                "ids": self._encoded,
                "groups": self.groups,
            }
        )

    def describe(self) -> dict:
        return {
            "name": self.name,
            "kind": "logprob",
            "n_items": self.n_items,
            "binary": self.binary,
            "reduction": self.reduction,
            "fingerprint": self.fingerprint(),
        }

    def score(self, model: nn.Module) -> torch.Tensor:
        device = model_device(model)
        was_training = model.training
        model.eval()
        scores = torch.empty(self.n_items, dtype=torch.float64)
        # Longest first, so each batch pads as little as possible. The order is fixed.
        order = sorted(range(self.n_items), key=lambda i: -sum(map(len, self._encoded[i])))
        try:
            for start in range(0, self.n_items, self.batch_size):
                batch = order[start : start + self.batch_size]
                rows = [self._encoded[i][0] + self._encoded[i][1] for i in batch]
                width = max(len(r) for r in rows)
                ids = torch.full((len(rows), width), self._pad, dtype=torch.long)
                mask = torch.zeros((len(rows), width), dtype=torch.long)
                for r, row in enumerate(rows):
                    ids[r, : len(row)] = torch.tensor(row, dtype=torch.long)
                    mask[r, : len(row)] = 1
                with torch.no_grad():
                    logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
                for r, item in enumerate(batch):
                    prompt_ids, target_ids = self._encoded[item]
                    first = len(prompt_ids) - 1  # this position predicts the first target token
                    rows_r = logits[r, first : first + len(target_ids)].to(torch.float32)
                    log_probs = torch.log_softmax(rows_r, dim=-1)
                    wanted = torch.tensor(target_ids, device=log_probs.device).unsqueeze(1)
                    token_scores = log_probs.gather(1, wanted).squeeze(1).to(torch.float64)
                    value = token_scores.mean() if self.reduction == "mean" else token_scores.sum()
                    scores[item] = value.item()
        finally:
            model.train(was_training)
        return scores


class ChoiceTask:
    """
    Multiple choice by continuation probability.

    ``items`` are ``(prompt, choices, answer_index)``. Each choice is scored by the mean
    log-probability of its own text after the prompt, so a longer choice is not
    penalised for its length and the answer letter is never what is scored.

    ``metric="accuracy"`` gives 1.0 when the right choice scores strictly higher than
    every other choice (a tie is wrong), else 0.0. ``metric="margin"`` gives the right
    choice's score minus the best wrong choice's score.
    """

    def __init__(
        self,
        tokenizer,
        items: Sequence[tuple[str, Sequence[str], int]],
        *,
        name: str = "choice",
        batch_size: int = 8,
        metric: str = "accuracy",
        max_tokens: int | None = None,
        groups: Sequence[str] | None = None,
    ) -> None:
        if metric not in ("accuracy", "margin"):
            raise ValueError("metric must be 'accuracy' or 'margin'")
        if not items:
            raise ValueError("a task needs at least one item")
        self.name = name
        self.metric = metric
        self.binary = metric == "accuracy"
        flat: list[tuple[str, str]] = []
        self._spans: list[tuple[int, int, int]] = []
        for i, (prompt, choices, answer) in enumerate(items):
            choices = list(choices)
            if len(choices) < 2:
                raise ValueError(f"item {i} has fewer than two choices")
            if not 0 <= int(answer) < len(choices):
                raise ValueError(f"item {i}: answer index {answer} is not one of the choices")
            self._spans.append((len(flat), len(flat) + len(choices), int(answer)))
            flat.extend((prompt, choice) for choice in choices)
        self._inner = LogProbTask(
            tokenizer, flat, name=name, batch_size=batch_size, max_tokens=max_tokens
        )
        self.n_items = len(self._spans)
        self.groups = _check_groups(groups, self.n_items)

    def fingerprint(self) -> str:
        return _hash(
            {
                "kind": "choice",
                "metric": self.metric,
                "inner": self._inner.fingerprint(),
                "spans": self._spans,
                "groups": self.groups,
            }
        )

    def describe(self) -> dict:
        return {
            "name": self.name,
            "kind": "choice",
            "metric": self.metric,
            "n_items": self.n_items,
            "binary": self.binary,
            "fingerprint": self.fingerprint(),
        }

    def score(self, model: nn.Module) -> torch.Tensor:
        flat = self._inner.score(model)
        scores = torch.empty(self.n_items, dtype=torch.float64)
        for i, (lo, hi, answer) in enumerate(self._spans):
            choice_scores = flat[lo:hi]
            right = choice_scores[answer].item()
            others = torch.cat([choice_scores[:answer], choice_scores[answer + 1 :]])
            best_wrong = others.max().item()
            if self.metric == "accuracy":
                scores[i] = 1.0 if right > best_wrong else 0.0
            else:
                scores[i] = right - best_wrong
        return scores


class CallableTask:
    """
    Wrap any scoring function ``fn(model) -> one score per item``.

    Use it to plug in an evaluator from elsewhere. The function must score the model
    it is given: the runner counts the forward passes of the edited module during
    scoring and marks the result invalid if there were none.
    """

    def __init__(
        self,
        name: str,
        n_items: int,
        fn: Callable[[nn.Module], Sequence[float] | torch.Tensor],
        *,
        binary: bool = False,
        fingerprint: str = "",
    ) -> None:
        self.name = name
        self.n_items = int(n_items)
        self.binary = bool(binary)
        self._fn = fn
        self._fingerprint = fingerprint
        self.groups = None

    def fingerprint(self) -> str:
        return self._fingerprint

    def describe(self) -> dict:
        return {
            "name": self.name,
            "kind": "callable",
            "n_items": self.n_items,
            "binary": self.binary,
            "fingerprint": self._fingerprint,
        }

    def score(self, model: nn.Module) -> torch.Tensor:
        return torch.as_tensor(self._fn(model), dtype=torch.float64).reshape(-1).cpu()
