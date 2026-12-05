"""
Find where a model keeps its parts.

The layout is read from the model's module structure and tensor shapes, never from its
name. Three weight layouts are supported:

- ``gpt2``: fused ``c_attn`` (query, key, value side by side) stored as ``Conv1D``
  (weight is ``[in, out]``), and ``c_fc`` / ``c_proj`` in the MLP.
- ``llama``: separate ``q_proj`` / ``k_proj`` / ``v_proj`` / ``o_proj`` and a gated MLP
  (``gate_proj`` / ``up_proj`` / ``down_proj``). Llama, Mistral, Gemma and Qwen use it.
- ``phi3``: fused ``qkv_proj`` and fused ``gate_up_proj``.

Anything else raises :class:`UnsupportedArchitecture` with what was found, so an
experiment cannot run on a guess.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass

import torch.nn as nn


class UnsupportedArchitecture(ValueError):
    """The model's structure is not one the harness can address part by part."""


# Where the list of transformer layers can live, most common first.
_LAYER_PATHS = (
    "transformer.h",
    "model.layers",
    "model.language_model.layers",
    "language_model.model.layers",
)


@dataclass(frozen=True)
class AttentionGeometry:
    """Head counts and sizes of one attention layer, taken from tensor shapes."""

    n_heads: int
    n_kv_heads: int
    head_dim: int

    @property
    def heads_per_kv(self) -> int:
        """How many query heads share one key/value head (1 means none are shared)."""
        return self.n_heads // self.n_kv_heads

    @property
    def shares_kv(self) -> bool:
        return self.n_kv_heads != self.n_heads

    def kv_group(self, head: int) -> int:
        """The key/value head that query head ``head`` reads from."""
        return head // self.heads_per_kv

    def heads_in_group(self, group: int) -> list[int]:
        lo = group * self.heads_per_kv
        return list(range(lo, lo + self.heads_per_kv))


@dataclass(frozen=True)
class ModelLayout:
    """Where the parts of one model are, and how its attention and MLP are shaped."""

    style: str  # "gpt2" | "llama" | "phi3"
    layers_path: str
    attn_name: str
    mlp_name: str
    n_layers: int
    hidden_size: int
    attention: AttentionGeometry
    mlp_width: int

    def layer_path(self, layer: int) -> str:
        self.check_layer(layer)
        return f"{self.layers_path}.{layer}"

    def attn_path(self, layer: int) -> str:
        return f"{self.layer_path(layer)}.{self.attn_name}"

    def mlp_path(self, layer: int) -> str:
        return f"{self.layer_path(layer)}.{self.mlp_name}"

    def check_layer(self, layer: int) -> None:
        if not 0 <= layer < self.n_layers:
            raise IndexError(f"layer {layer} is out of range: the model has {self.n_layers}")

    def check_head(self, head: int) -> None:
        if not 0 <= head < self.attention.n_heads:
            raise IndexError(
                f"head {head} is out of range: each layer has {self.attention.n_heads}"
            )

    def check_neuron(self, neuron: int) -> None:
        if not 0 <= neuron < self.mlp_width:
            raise IndexError(f"neuron {neuron} is out of range: each MLP has {self.mlp_width}")

    def describe(self) -> dict:
        return {
            "style": self.style,
            "layers_path": self.layers_path,
            "n_layers": self.n_layers,
            "hidden_size": self.hidden_size,
            "n_heads": self.attention.n_heads,
            "n_kv_heads": self.attention.n_kv_heads,
            "head_dim": self.attention.head_dim,
            "mlp_width": self.mlp_width,
        }


def _find_layers(model: nn.Module) -> tuple[str, nn.ModuleList]:
    for path in _LAYER_PATHS:
        try:
            module = model.get_submodule(path)
        except AttributeError:
            continue
        if isinstance(module, nn.ModuleList) and len(module) > 0:
            return path, module
    raise UnsupportedArchitecture(
        "could not find the list of transformer layers; looked at " + ", ".join(_LAYER_PATHS)
    )


def _divide(total: int, by: int, what: str) -> int:
    if by <= 0 or total % by != 0:
        raise UnsupportedArchitecture(f"{what}: {total} is not a multiple of {by}")
    return total // by


def _config_heads(model: nn.Module) -> int:
    config = getattr(model, "config", None)
    for key in ("num_attention_heads", "n_head"):
        value = getattr(config, key, None)
        if isinstance(value, int) and value > 0:
            return value
    raise UnsupportedArchitecture("the model config does not state the number of attention heads")


_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def detect_layout(model: nn.Module) -> ModelLayout:
    """Read a model's layout from its modules and tensor shapes (remembered per model)."""
    cached = _CACHE.get(model)
    if cached is None:
        cached = _read_layout(model)
        _CACHE[model] = cached
    return cached


def _read_layout(model: nn.Module) -> ModelLayout:
    layers_path, layers = _find_layers(model)
    layer0 = layers[0]
    n_heads = _config_heads(model)

    if hasattr(layer0, "attn") and hasattr(layer0.attn, "c_attn"):
        style, attn_name = "gpt2", "attn"
        attn = layer0.attn
        hidden, fused = attn.c_attn.weight.shape  # Conv1D: [in, out]
        if fused != 3 * hidden:
            raise UnsupportedArchitecture(f"c_attn is {hidden}x{fused}, expected x{3 * hidden}")
        geometry = AttentionGeometry(n_heads, n_heads, _divide(hidden, n_heads, "head size"))
    elif hasattr(layer0, "self_attn") and hasattr(layer0.self_attn, "qkv_proj"):
        style, attn_name = "phi3", "self_attn"
        attn = layer0.self_attn
        hidden = attn.o_proj.weight.shape[0]
        head_dim = _divide(attn.o_proj.weight.shape[1], n_heads, "head size")
        kv_rows = attn.qkv_proj.weight.shape[0] - n_heads * head_dim
        n_kv = _divide(kv_rows, 2 * head_dim, "key/value heads")
        geometry = AttentionGeometry(n_heads, n_kv, head_dim)
    elif hasattr(layer0, "self_attn") and all(
        hasattr(layer0.self_attn, name) for name in ("q_proj", "k_proj", "v_proj", "o_proj")
    ):
        style, attn_name = "llama", "self_attn"
        attn = layer0.self_attn
        hidden = attn.o_proj.weight.shape[0]
        head_dim = _divide(attn.q_proj.weight.shape[0], n_heads, "head size")
        if attn.o_proj.weight.shape[1] != n_heads * head_dim:
            raise UnsupportedArchitecture("o_proj does not take one slice per query head")
        if attn.k_proj.weight.shape[0] != attn.v_proj.weight.shape[0]:
            raise UnsupportedArchitecture("k_proj and v_proj have different head counts")
        n_kv = _divide(attn.k_proj.weight.shape[0], head_dim, "key/value heads")
        geometry = AttentionGeometry(n_heads, n_kv, head_dim)
    else:
        found = sorted(name for name, _ in layer0.named_children())
        raise UnsupportedArchitecture(
            f"layer 0 of {layers_path} has an attention layout the harness does not know; "
            f"its children are {found}"
        )

    _divide(geometry.n_heads, geometry.n_kv_heads, "query heads per key/value head")
    stated_kv = getattr(getattr(model, "config", None), "num_key_value_heads", None)
    if isinstance(stated_kv, int) and stated_kv != geometry.n_kv_heads:
        raise UnsupportedArchitecture(
            f"config says {stated_kv} key/value heads, the weights have {geometry.n_kv_heads}"
        )

    mlp = getattr(layer0, "mlp", None)
    if mlp is None:
        raise UnsupportedArchitecture("layer 0 has no 'mlp' module")
    if style == "gpt2" and hasattr(mlp, "c_fc") and hasattr(mlp, "c_proj"):
        mlp_width = mlp.c_fc.weight.shape[1]
    elif style == "phi3" and hasattr(mlp, "gate_up_proj") and hasattr(mlp, "down_proj"):
        mlp_width = _divide(mlp.gate_up_proj.weight.shape[0], 2, "MLP width")
    elif style == "llama" and all(
        hasattr(mlp, name) for name in ("gate_proj", "up_proj", "down_proj")
    ):
        mlp_width = mlp.gate_proj.weight.shape[0]
    else:
        found = sorted(name for name, _ in mlp.named_children())
        raise UnsupportedArchitecture(
            f"the MLP of a {style}-style layer has children {found}, which the harness does "
            "not know"
        )

    # The geometry was read from layer 0. Every other layer must have the same shapes,
    # or a slice computed from it would land on the wrong weights.
    def shapes(layer: nn.Module) -> dict[str, tuple[int, ...]]:
        found = {}
        for sub in (attn_name, "mlp"):
            module = getattr(layer, sub, None)
            if module is None:
                continue
            found.update({f"{sub}.{n}": tuple(p.shape) for n, p in module.named_parameters()})
        return found

    reference = shapes(layer0)
    for index, layer in enumerate(layers):
        if shapes(layer) != reference:
            raise UnsupportedArchitecture(
                f"layer {index} does not have the same attention and MLP shapes as layer 0"
            )

    return ModelLayout(
        style=style,
        layers_path=layers_path,
        attn_name=attn_name,
        mlp_name="mlp",
        n_layers=len(layers),
        hidden_size=hidden,
        attention=geometry,
        mlp_width=mlp_width,
    )
