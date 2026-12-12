"""
Checks that an edit is real: checksums of the weights, a probe of the outputs, and a
save-and-reload ("recompile") comparison.

The checksum is not cryptographic. It is three float64 sums per tensor (plain, squared,
and weighted by position), computed on the tensor's own device. It is there to catch a
weight that changed when it should not have, or did not change when it should have.
Exact comparisons (``torch.equal``) are used wherever two tensors are both at hand.

A checksum is compared only with another one taken in the same process. Its last digits
depend on the order in which the machine adds, so they change with the device and the
number of threads. The identifier that goes into a result file is ``weights_digest``,
which reads the stored bits and is the same everywhere.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn

_CHUNK = 1 << 22
_GOLDEN = 0.6180339887498949

Checksum = tuple[float, float, float]


def checksum(tensor: torch.Tensor) -> Checksum:
    """Three float64 sums of a tensor: plain, squared, and weighted by position."""
    flat = tensor.detach().reshape(-1)
    total = squares = weighted = 0.0
    offset = 0
    for chunk in flat.split(_CHUNK):
        values = chunk.to(torch.float64)
        position = torch.arange(
            offset, offset + values.numel(), device=values.device, dtype=torch.float64
        )
        # A weight in [0.5, 1.5) that never repeats with a fixed period, so two unequal
        # elements cannot trade places without changing the sum.
        ramp = (position * _GOLDEN).frac() + 0.5
        total += values.sum().item()
        squares += (values * values).sum().item()
        weighted += (values * ramp).sum().item()
        offset += values.numel()
    return (total, squares, weighted)


def state_checksums(model: nn.Module) -> dict[str, Checksum]:
    """A checksum for every parameter of the model, by canonical name."""
    return {name: checksum(param) for name, param in model.named_parameters()}


def changed_params(before: dict[str, Checksum], after: dict[str, Checksum]) -> list[str]:
    """Names whose checksum differs between two states (or that exist in only one)."""
    names = set(before) | set(after)
    return sorted(n for n in names if before.get(n) != after.get(n))


def state_id(checksums: dict[str, Checksum]) -> str:
    """
    A short identifier of a set of checksums.

    It follows the checksums, so it changes with the device and the number of threads.
    Result files up to 0.2.0 carry it; later ones carry ``weights_digest``.
    """
    payload = json.dumps(sorted((k, list(v)) for k, v in checksums.items()))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


DIGEST_METHOD = "sha256-bytes/1"
_SAME_WIDTH_INTEGER = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def weights_digest(model: nn.Module) -> str:
    """
    An identifier of a model's weights that is the same on every machine.

    SHA-256 over each parameter's name, dtype, shape and stored bytes (little-endian),
    in order of name, cut to 16 hex characters. It does no arithmetic on the weights, so
    the device and the number of threads cannot change it. Two models have the same
    digest only when every parameter has the same name, type, shape and bits.
    """
    digest = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda item: item[0]):
        tensor = param.detach()
        digest.update(f"{name}|{tensor.dtype}|{tuple(tensor.shape)}|".encode())
        if tensor.dtype == torch.bool:
            tensor = tensor.to(torch.uint8)
        elif tensor.is_complex():
            tensor = torch.view_as_real(tensor)
        bits = tensor.contiguous().view(_SAME_WIDTH_INTEGER[tensor.element_size()])
        for chunk in bits.reshape(-1).split(_CHUNK):
            block = chunk.cpu().numpy()
            if sys.byteorder != "little":
                block = block.byteswap()
            digest.update(block.tobytes())
    return digest.hexdigest()[:16]


def model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def model_dtype(model: nn.Module) -> torch.dtype:
    return next(model.parameters()).dtype


@dataclass(frozen=True)
class Probe:
    """A fixed batch of token ids used to compare a model's outputs before and after."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor


def make_probe(model: nn.Module, *, batch: int = 2, length: int = 12, seed: int = 0) -> Probe:
    """A reproducible batch of random token ids from the model's own vocabulary."""
    vocab = model.get_input_embeddings().num_embeddings
    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(0, vocab, (batch, length), generator=generator)
    return Probe(input_ids, torch.ones_like(input_ids))


def run_probe(model: nn.Module, probe: Probe) -> torch.Tensor:
    """The model's logits on the probe, as float64 on the CPU."""
    device = model_device(model)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            out = model(
                input_ids=probe.input_ids.to(device),
                attention_mask=probe.attention_mask.to(device),
            )
    finally:
        model.train(was_training)
    return out.logits.detach().to(torch.float64).cpu()


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a - b).abs().max().item()


def default_rtol(dtype: torch.dtype) -> float:
    """Relative tolerance for "the same function" at a given weight precision."""
    if dtype == torch.float64:
        return 1e-9
    if dtype == torch.float32:
        return 1e-4
    return 5e-2  # half and bfloat16: cast the model to float32 for a strict check


def _load_kwargs(dtype: torch.dtype) -> dict:
    import transformers

    major = int(transformers.__version__.split(".")[0])
    return {"dtype": dtype} if major >= 5 else {"torch_dtype": dtype}


def recompile_check(
    model: nn.Module,
    probe: Probe | None = None,
    *,
    directory: str | None = None,
    loader: Callable[[str], nn.Module] | None = None,
    reload_device: str | torch.device | None = None,
    compare_outputs: bool | None = None,
    rtol: float = 1e-6,
) -> dict:
    """
    Save the model, load it again, and compare weights and outputs with the one in memory.

    An edited model that does not survive this cannot be shipped as a model: the edit
    lived only in this process. ``loader`` replaces the default
    ``type(model).from_pretrained`` (tests use it to load a tampered copy).

    ``reload_device`` puts the reloaded copy on another device, for a model that does
    not fit twice on one. The weights are then still compared exactly, but the outputs
    are not compared, because two devices do not round alike; the report says so.
    ``compare_outputs`` overrides that choice.
    """
    probe = probe or make_probe(model)
    reference = run_probe(model, probe)
    dtype = model_dtype(model)
    device = model_device(model)
    other = torch.device(reload_device) if reload_device is not None else device
    same_device = (other == device) if compare_outputs is None else bool(compare_outputs)

    def _compare(path: str) -> dict:
        model.save_pretrained(path, safe_serialization=True)
        if loader is not None:
            reloaded = loader(path)
        else:
            reloaded = type(model).from_pretrained(path, **_load_kwargs(dtype))
        reloaded = reloaded.to(other)
        ours = dict(model.named_parameters())
        theirs = dict(reloaded.named_parameters())
        mismatched = sorted(set(ours) ^ set(theirs))
        for name in sorted(set(ours) & set(theirs)):
            a, b = ours[name], theirs[name]
            if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a, b.to(a.device)):
                mismatched.append(name)
        diff = max_abs_diff(reference, run_probe(reloaded, probe)) if same_device else None
        del reloaded
        scale = max(reference.abs().max().item(), 1e-30)
        state_equal = not mismatched
        return {
            "state_equal": state_equal,
            "n_params": len(ours),
            "mismatched": mismatched[:20],
            "logits_max_abs_diff": diff,
            "outputs_compared": same_device,
            "equal": state_equal and (diff is None or diff <= rtol * scale),
        }

    if directory is not None:
        return _compare(directory)
    with tempfile.TemporaryDirectory(prefix="garage-recompile-") as tmp:
        return _compare(tmp)
