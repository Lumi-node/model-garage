"""Tests for finding a model's parts: layout detection and part resolution."""

import pytest
import torch
import torch.nn as nn

from model_garage.surgery import (
    PartRef,
    UnsupportedArchitecture,
    detect_layout,
    heads,
    kv_groups,
    param_table,
    resolve,
    whole_layers,
)
from model_garage.surgery.selfcheck import coverage_check
from tests.unit._tiny import KINDS, tiny

EXPECTED = {
    # kind: (style, n_heads, n_kv_heads, head_dim, mlp_width)
    "gpt2": ("gpt2", 4, 4, 8, 128),
    "llama": ("llama", 4, 4, 8, 48),
    "llama-gqa": ("llama", 4, 2, 8, 48),
    "phi3": ("phi3", 4, 4, 8, 48),
    "gemma3": ("llama", 4, 1, 16, 48),
}


@pytest.mark.parametrize("kind", KINDS)
def test_layout_is_read_from_the_weights(kind):
    layout = detect_layout(tiny(kind))
    style, n_heads, n_kv, head_dim, width = EXPECTED[kind]
    assert layout.style == style
    assert layout.n_layers == 3
    assert (layout.attention.n_heads, layout.attention.n_kv_heads) == (n_heads, n_kv)
    assert layout.attention.head_dim == head_dim
    assert layout.mlp_width == width


def test_head_size_does_not_assume_hidden_over_heads():
    # Gemma-3 has head_dim 16 with hidden 40 and 4 heads: 40 / 4 would be wrong.
    layout = detect_layout(tiny("gemma3"))
    assert layout.hidden_size == 40
    assert layout.attention.head_dim == 16


def test_unknown_structure_is_refused():
    with pytest.raises(UnsupportedArchitecture):
        detect_layout(nn.Sequential(nn.Linear(4, 4)))


@pytest.mark.parametrize("kind", KINDS)
def test_every_attention_and_mlp_weight_belongs_to_exactly_one_part(kind):
    model = tiny(kind)
    for layer in range(3):
        report = coverage_check(model, layer)
        assert report["passed"], report


@pytest.mark.parametrize("kind", ["gpt2", "llama", "phi3"])
def test_a_head_with_its_own_keys_and_values_owns_all_four_projections(kind):
    model = tiny(kind)
    part = resolve(model, PartRef.head(1, 2))
    assert {s.role for s in part.slices} == {"q", "k", "v", "o"}
    weights = [s for s in part.slices if s.name.endswith("weight")]
    # query, key, value rows and output columns: 4 slices of head_dim x hidden
    assert sum(s.view(param_table(model)).numel() for s in weights) == 4 * 8 * 32
    assert not any("partial head" in note for note in part.notes)


@pytest.mark.parametrize("kind", ["llama-gqa", "gemma3"])
def test_a_head_that_shares_keys_and_values_says_so(kind):
    model = tiny(kind)
    part = resolve(model, PartRef.head(1, 1))
    assert {s.role for s in part.slices} == {"q", "o"}
    assert any("partial head" in note for note in part.notes)

    with_kv = resolve(model, PartRef.head(1, 1, with_shared_kv=True))
    assert {s.role for s in with_kv.slices} == {"q", "k", "v", "o"}
    assert any("also changes them" in note for note in with_kv.notes)


def test_gemma_shared_norms_are_named_as_not_part_of_a_head():
    part = resolve(tiny("gemma3"), PartRef.head(0, 0))
    shared = " ".join(part.notes)
    assert "q_norm.weight" in shared and "k_norm.weight" in shared


def test_kv_group_only_exists_where_keys_and_values_are_shared():
    assert kv_groups(tiny("llama")) == []
    assert len(kv_groups(tiny("llama-gqa"))) == 3 * 2
    with pytest.raises(ValueError):
        resolve(tiny("llama"), PartRef.kv_group(0, 0))


def test_tied_output_head_is_reported():
    tied = resolve(tiny("gpt2"), PartRef.output_head())
    assert any("tied to the input embedding" in n for n in tied.notes)
    assert tied.slices[0].name == "transformer.wte.weight"
    assert any(
        "tied to the output head" in n for n in resolve(tiny("gpt2"), PartRef.embedding()).notes
    )

    untied = resolve(tiny("llama"), PartRef.output_head())
    assert untied.notes == ()
    assert untied.slices[0].name == "lm_head.weight"
    assert untied.module_path == "lm_head"


@pytest.mark.parametrize("kind", KINDS)
def test_whole_parts_cover_their_module(kind):
    model = tiny(kind)
    table = param_table(model)
    layout = detect_layout(model)
    layer = resolve(model, PartRef.whole_layer(1))
    prefix = layout.layer_path(1) + "."
    assert {s.name for s in layer.slices} == {n for n in table if n.startswith(prefix)}
    attn = resolve(model, PartRef.attention(1))
    mlp = resolve(model, PartRef.mlp(1))
    assert {s.name for s in attn.slices} | {s.name for s in mlp.slices} <= {
        s.name for s in layer.slices
    }
    assert {s.name for s in resolve(model, PartRef.whole_model()).slices} == set(table)
    assert resolve(model, PartRef.final_norm()).slices


def test_out_of_range_parts_are_refused():
    model = tiny("llama")
    with pytest.raises(IndexError):
        resolve(model, PartRef.head(3, 0))
    with pytest.raises(IndexError):
        resolve(model, PartRef.head(0, 4))
    with pytest.raises(IndexError):
        resolve(model, PartRef.neuron(0, 48))
    with pytest.raises(ValueError):
        PartRef("attention_hat", 0, 0)


def test_labels_and_enumeration():
    model = tiny("llama-gqa")
    assert PartRef.head(2, 3).label == "L2.H3"
    assert PartRef.head(2, 3, with_shared_kv=True).label == "L2.H3+kv"
    assert PartRef.neuron(0, 7).label == "L0.N7"
    assert len(heads(model)) == 12
    assert len(heads(model, layers=[1])) == 4
    assert [r.label for r in whole_layers(model)] == ["L0", "L1", "L2"]


def test_param_slice_view_is_live():
    model = tiny("llama")
    table = param_table(model)
    part = resolve(model, PartRef.head(0, 1))
    view = part.slices[0].view(table)
    with torch.no_grad():
        view.fill_(7.0)
    assert bool((model.model.layers[0].self_attn.q_proj.weight[8:16] == 7.0).all())
    assert not bool((model.model.layers[0].self_attn.q_proj.weight[0:8] == 7.0).any())
