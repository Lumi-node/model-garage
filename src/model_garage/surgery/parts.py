"""
Name a part of a model and resolve it to the exact weights it owns.

A part is a set of *parameter slices*: a parameter name plus a range along each
dimension. A whole layer is every parameter under the layer's module. One attention
head is the head's rows of the query, key and value projections and its columns of the
output projection. One MLP neuron is its row going in and its column coming out.

Resolving a part also records what the part does **not** own. An attention head in a
model with grouped key/value heads shares its keys and values with other heads, and an
output head tied to the input embedding is the same tensor as the embedding. Those
facts travel with the part, so a result cannot claim a cleaner swap than was done.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import torch
import torch.nn as nn

from model_garage.surgery.layout import ModelLayout, UnsupportedArchitecture, detect_layout

KINDS = (
    "attention_head",
    "kv_group",
    "attention_layer",
    "mlp_block",
    "mlp_neuron",
    "layer",
    "embedding",
    "output_head",
    "final_norm",
    "whole_model",
)

ParamTable = Mapping[str, torch.Tensor]


def param_table(model: nn.Module) -> dict[str, torch.Tensor]:
    """The model's parameters by canonical name (tied tensors appear once)."""
    table = dict(model.named_parameters())
    for name, param in table.items():
        if param.device.type == "meta":
            raise UnsupportedArchitecture(
                f"parameter {name} is offloaded (meta device); load the whole model onto one "
                "device before surgery"
            )
    return table


@dataclass(frozen=True)
class ParamSlice:
    """A range of one parameter: ``index`` holds ``(start, stop)`` or ``None`` per dimension."""

    name: str
    index: tuple[tuple[int, int] | None, ...]
    role: str = "all"

    def as_index(self) -> tuple[slice, ...]:
        return tuple(slice(None) if r is None else slice(r[0], r[1]) for r in self.index)

    def view(self, table: ParamTable) -> torch.Tensor:
        """A live view of this slice in the model the table came from."""
        try:
            param = table[self.name]
        except KeyError:
            raise KeyError(f"the model has no parameter named {self.name}") from None
        if param.dim() != len(self.index):
            raise UnsupportedArchitecture(
                f"{self.name} has {param.dim()} dimensions, the slice expects {len(self.index)}"
            )
        for size, r in zip(param.shape, self.index, strict=True):
            if r is not None and not 0 <= r[0] < r[1] <= size:
                raise UnsupportedArchitecture(
                    f"slice {self.label} is outside {self.name} with shape {tuple(param.shape)}"
                )
        return param[self.as_index()]

    @property
    def label(self) -> str:
        dims = ", ".join(":" if r is None else f"{r[0]}:{r[1]}" for r in self.index)
        return f"{self.name}[{dims}]"


@dataclass(frozen=True)
class PartRef:
    """The name of a part: its kind and where it sits. Resolve it with :func:`resolve`."""

    kind: str
    layer: int | None = None
    index: int | None = None
    with_shared_kv: bool = False

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown part kind {self.kind!r}; known kinds: {', '.join(KINDS)}")

    @classmethod
    def head(cls, layer: int, head: int, *, with_shared_kv: bool = False) -> PartRef:
        """One attention head. ``with_shared_kv`` also takes the key/value head it shares."""
        return cls("attention_head", layer, head, with_shared_kv)

    @classmethod
    def kv_group(cls, layer: int, group: int) -> PartRef:
        """One shared key/value head (only in models with grouped key/value heads)."""
        return cls("kv_group", layer, group)

    @classmethod
    def attention(cls, layer: int) -> PartRef:
        return cls("attention_layer", layer)

    @classmethod
    def mlp(cls, layer: int) -> PartRef:
        return cls("mlp_block", layer)

    @classmethod
    def neuron(cls, layer: int, neuron: int) -> PartRef:
        return cls("mlp_neuron", layer, neuron)

    @classmethod
    def whole_layer(cls, layer: int) -> PartRef:
        return cls("layer", layer)

    @classmethod
    def embedding(cls) -> PartRef:
        return cls("embedding")

    @classmethod
    def output_head(cls) -> PartRef:
        return cls("output_head")

    @classmethod
    def final_norm(cls) -> PartRef:
        return cls("final_norm")

    @classmethod
    def whole_model(cls) -> PartRef:
        return cls("whole_model")

    @property
    def label(self) -> str:
        if self.kind == "attention_head":
            return f"L{self.layer}.H{self.index}" + ("+kv" if self.with_shared_kv else "")
        if self.kind == "kv_group":
            return f"L{self.layer}.KV{self.index}"
        if self.kind == "attention_layer":
            return f"L{self.layer}.attn"
        if self.kind == "mlp_block":
            return f"L{self.layer}.mlp"
        if self.kind == "mlp_neuron":
            return f"L{self.layer}.N{self.index}"
        if self.kind == "layer":
            return f"L{self.layer}"
        return self.kind

    def describe(self) -> dict:
        out: dict = {"kind": self.kind, "label": self.label}
        if self.layer is not None:
            out["layer"] = self.layer
        if self.index is not None:
            out["index"] = self.index
        if self.with_shared_kv:
            out["with_shared_kv"] = True
        return out


@dataclass(frozen=True)
class Part:
    """A resolved part: the slices it owns, the module that runs it, and its caveats."""

    ref: PartRef
    slices: tuple[ParamSlice, ...]
    module_path: str
    notes: tuple[str, ...] = ()

    def numel(self, table: ParamTable) -> int:
        return sum(s.view(table).numel() for s in self.slices)

    def param_names(self) -> list[str]:
        return sorted({s.name for s in self.slices})


def _module_slices(table: ParamTable, prefix: str) -> tuple[ParamSlice, ...]:
    names = [n for n in table if n == prefix or n.startswith(prefix + ".")]
    if not names:
        raise UnsupportedArchitecture(f"no parameters found under module {prefix!r}")
    return tuple(ParamSlice(n, (None,) * table[n].dim()) for n in names)


def _out_side(
    table: ParamTable, module: str, lo: int, hi: int, role: str, conv1d: bool
) -> list[ParamSlice]:
    """The slice ``[lo:hi]`` of a projection's outputs: weight rows (or Conv1D columns) and bias."""
    index: list[tuple[int, int] | None] = [None, None]
    index[1 if conv1d else 0] = (lo, hi)
    out = [ParamSlice(f"{module}.weight", tuple(index), role)]
    if f"{module}.bias" in table:
        out.append(ParamSlice(f"{module}.bias", ((lo, hi),), role))
    return out


def _in_side(module: str, lo: int, hi: int, role: str, conv1d: bool) -> list[ParamSlice]:
    """The slice ``[lo:hi]`` of a projection's inputs: weight columns (or Conv1D rows)."""
    index: list[tuple[int, int] | None] = [None, None]
    index[0 if conv1d else 1] = (lo, hi)
    return [ParamSlice(f"{module}.weight", tuple(index), role)]


def _query_output_slices(
    layout: ModelLayout, table: ParamTable, layer: int, head: int
) -> list[ParamSlice]:
    """The slices only this head owns: its query rows and its output-projection columns."""
    attn = layout.attn_path(layer)
    hd = layout.attention.head_dim
    lo, hi = head * hd, (head + 1) * hd
    if layout.style == "gpt2":
        return _out_side(table, f"{attn}.c_attn", lo, hi, "q", True) + _in_side(
            f"{attn}.c_proj", lo, hi, "o", True
        )
    if layout.style == "phi3":
        return _out_side(table, f"{attn}.qkv_proj", lo, hi, "q", False) + _in_side(
            f"{attn}.o_proj", lo, hi, "o", False
        )
    return _out_side(table, f"{attn}.q_proj", lo, hi, "q", False) + _in_side(
        f"{attn}.o_proj", lo, hi, "o", False
    )


def _key_value_slices(
    layout: ModelLayout, table: ParamTable, layer: int, group: int
) -> list[ParamSlice]:
    """The key and value rows of one key/value head."""
    attn = layout.attn_path(layer)
    geo = layout.attention
    hd = geo.head_dim
    lo, hi = group * hd, (group + 1) * hd
    if layout.style == "gpt2":
        h = layout.hidden_size
        return _out_side(table, f"{attn}.c_attn", h + lo, h + hi, "k", True) + _out_side(
            table, f"{attn}.c_attn", 2 * h + lo, 2 * h + hi, "v", True
        )
    if layout.style == "phi3":
        k0 = geo.n_heads * hd
        v0 = k0 + geo.n_kv_heads * hd
        return _out_side(table, f"{attn}.qkv_proj", k0 + lo, k0 + hi, "k", False) + _out_side(
            table, f"{attn}.qkv_proj", v0 + lo, v0 + hi, "v", False
        )
    return _out_side(table, f"{attn}.k_proj", lo, hi, "k", False) + _out_side(
        table, f"{attn}.v_proj", lo, hi, "v", False
    )


def _per_head_param_names(layout: ModelLayout, layer: int) -> set[str]:
    attn = layout.attn_path(layer)
    modules = {
        "gpt2": ("c_attn", "c_proj"),
        "phi3": ("qkv_proj", "o_proj"),
        "llama": ("q_proj", "k_proj", "v_proj", "o_proj"),
    }[layout.style]
    names = {f"{attn}.{m}.weight" for m in modules}
    # Biases on the output side of the query/key/value projections are per head too.
    names |= {f"{attn}.{m}.bias" for m in modules if m not in ("c_proj", "o_proj")}
    return names


def shared_attention_params(layout: ModelLayout, table: ParamTable, layer: int) -> list[str]:
    """Parameters of an attention layer that belong to no single head (biases, norms)."""
    attn = layout.attn_path(layer)
    per_head = _per_head_param_names(layout, layer)
    return sorted(n for n in table if n.startswith(attn + ".") and n not in per_head)


def _neuron_slices(
    layout: ModelLayout, table: ParamTable, layer: int, neuron: int
) -> list[ParamSlice]:
    mlp = layout.mlp_path(layer)
    lo, hi = neuron, neuron + 1
    if layout.style == "gpt2":
        return _out_side(table, f"{mlp}.c_fc", lo, hi, "up", True) + _in_side(
            f"{mlp}.c_proj", lo, hi, "down", True
        )
    if layout.style == "phi3":
        w = layout.mlp_width
        return (
            _out_side(table, f"{mlp}.gate_up_proj", lo, hi, "gate", False)
            + _out_side(table, f"{mlp}.gate_up_proj", w + lo, w + hi, "up", False)
            + _in_side(f"{mlp}.down_proj", lo, hi, "down", False)
        )
    return (
        _out_side(table, f"{mlp}.gate_proj", lo, hi, "gate", False)
        + _out_side(table, f"{mlp}.up_proj", lo, hi, "up", False)
        + _in_side(f"{mlp}.down_proj", lo, hi, "down", False)
    )


def _name_of_param(model: nn.Module, tensor: torch.Tensor) -> str:
    for name, param in model.named_parameters():
        if param is tensor:
            return name
    raise UnsupportedArchitecture("a model tensor is not among the model's named parameters")


def _name_of_module(model: nn.Module, module: nn.Module) -> str:
    for name, candidate in model.named_modules():
        if candidate is module:
            return name
    raise UnsupportedArchitecture("a model module is not among the model's named modules")


def _final_norm_path(model: nn.Module, layout: ModelLayout) -> str:
    parent = layout.layers_path.rsplit(".", 1)[0]
    for name in ("ln_f", "norm", "final_layernorm"):
        path = f"{parent}.{name}"
        try:
            model.get_submodule(path)
        except AttributeError:
            continue
        return path
    raise UnsupportedArchitecture(f"no final normalisation layer found beside {layout.layers_path}")


def resolve(
    model: nn.Module,
    ref: PartRef,
    *,
    layout: ModelLayout | None = None,
    table: ParamTable | None = None,
) -> Part:
    """Turn a part's name into the parameter slices it owns in ``model``."""
    layout = layout or detect_layout(model)
    table = table if table is not None else param_table(model)
    geo = layout.attention
    notes: list[str] = []

    if ref.kind == "attention_head":
        layout.check_layer(ref.layer)
        layout.check_head(ref.index)
        slices = _query_output_slices(layout, table, ref.layer, ref.index)
        group = geo.kv_group(ref.index)
        if not geo.shares_kv:
            slices += _key_value_slices(layout, table, ref.layer, group)
        elif ref.with_shared_kv:
            slices += _key_value_slices(layout, table, ref.layer, group)
            others = [h for h in geo.heads_in_group(group) if h != ref.index]
            notes.append(
                f"key/value head {group} is included and is shared with heads {others} of the "
                "same layer, so this edit also changes them"
            )
        else:
            notes.append(
                f"partial head: key/value head {group} is shared by heads "
                f"{geo.heads_in_group(group)} and is not part of this edit (query rows and "
                "output columns only)"
            )
        shared = shared_attention_params(layout, table, ref.layer)
        if shared:
            notes.append(
                "shared by all heads of the layer, not part of this edit: " + ", ".join(shared)
            )
        return Part(ref, tuple(slices), layout.attn_path(ref.layer), tuple(notes))

    if ref.kind == "kv_group":
        layout.check_layer(ref.layer)
        if not geo.shares_kv:
            raise ValueError(
                "this model has one key/value head per query head; use PartRef.head instead"
            )
        if not 0 <= ref.index < geo.n_kv_heads:
            raise IndexError(f"key/value head {ref.index} is out of range ({geo.n_kv_heads})")
        slices = _key_value_slices(layout, table, ref.layer, ref.index)
        notes.append(f"read by query heads {geo.heads_in_group(ref.index)} of the same layer")
        return Part(ref, tuple(slices), layout.attn_path(ref.layer), tuple(notes))

    if ref.kind == "mlp_neuron":
        layout.check_layer(ref.layer)
        layout.check_neuron(ref.index)
        slices = _neuron_slices(layout, table, ref.layer, ref.index)
        return Part(ref, tuple(slices), layout.mlp_path(ref.layer))

    if ref.kind in ("attention_layer", "mlp_block", "layer"):
        path = {
            "attention_layer": layout.attn_path,
            "mlp_block": layout.mlp_path,
            "layer": layout.layer_path,
        }[ref.kind](ref.layer)
        return Part(ref, _module_slices(table, path), path)

    if ref.kind == "final_norm":
        path = _final_norm_path(model, layout)
        return Part(ref, _module_slices(table, path), path)

    if ref.kind == "embedding":
        module = model.get_input_embeddings()
        name = _name_of_param(model, module.weight)
        out = model.get_output_embeddings()
        if out is not None and out.weight is module.weight:
            notes.append("tied to the output head: this edit also changes the output head")
        return Part(
            ref,
            (ParamSlice(name, (None,) * module.weight.dim()),),
            _name_of_module(model, module),
            tuple(notes),
        )

    if ref.kind == "output_head":
        module = model.get_output_embeddings()
        if module is None:
            raise UnsupportedArchitecture("the model has no output head (get_output_embeddings)")
        slices = [ParamSlice(_name_of_param(model, module.weight), (None,) * module.weight.dim())]
        bias = getattr(module, "bias", None)
        if isinstance(bias, torch.Tensor):
            slices.append(ParamSlice(_name_of_param(model, bias), (None,) * bias.dim()))
        if module.weight is model.get_input_embeddings().weight:
            notes.append("tied to the input embedding: this edit also changes the embedding")
        return Part(ref, tuple(slices), _name_of_module(model, module), tuple(notes))

    # whole_model
    return Part(ref, tuple(ParamSlice(n, (None,) * p.dim()) for n, p in table.items()), "")


def resolve_all(model: nn.Module, refs: Iterable[PartRef]) -> list[Part]:
    """Resolve several parts of one model with one pass over its parameters."""
    layout = detect_layout(model)
    table = param_table(model)
    return [resolve(model, ref, layout=layout, table=table) for ref in refs]


def heads(
    model: nn.Module, layers: Iterable[int] | None = None, *, with_shared_kv: bool = False
) -> list[PartRef]:
    """Every attention head of the given layers (all layers by default)."""
    layout = detect_layout(model)
    chosen = range(layout.n_layers) if layers is None else layers
    return [
        PartRef.head(layer, h, with_shared_kv=with_shared_kv)
        for layer in chosen
        for h in range(layout.attention.n_heads)
    ]


def kv_groups(model: nn.Module, layers: Iterable[int] | None = None) -> list[PartRef]:
    """Every shared key/value head (empty when each query head has its own)."""
    layout = detect_layout(model)
    if not layout.attention.shares_kv:
        return []
    chosen = range(layout.n_layers) if layers is None else layers
    return [
        PartRef.kv_group(layer, g) for layer in chosen for g in range(layout.attention.n_kv_heads)
    ]


def attention_layers(model: nn.Module) -> list[PartRef]:
    return [PartRef.attention(i) for i in range(detect_layout(model).n_layers)]


def mlp_blocks(model: nn.Module) -> list[PartRef]:
    return [PartRef.mlp(i) for i in range(detect_layout(model).n_layers)]


def whole_layers(model: nn.Module) -> list[PartRef]:
    return [PartRef.whole_layer(i) for i in range(detect_layout(model).n_layers)]


def neurons(model: nn.Module, layer: int) -> list[PartRef]:
    return [PartRef.neuron(layer, n) for n in range(detect_layout(model).mlp_width)]
