# How it works

Six pictures, in the order a new reader asks the questions.

## 1. What is inside a model?

--8<-- "overrides/partials/figures/diagram_parts.html"

A transformer language model is a stack of identical layers between an embedding and an
output head. Each layer has a row of attention heads and an MLP. Those are the parts Model
Garage edits. Each one is named in a line of code:

```python
from model_garage.surgery import PartRef

PartRef.head(layer=12, head=7)        # one attention head
PartRef.neuron(layer=12, neuron=15)   # one MLP neuron
PartRef.mlp(layer=12)                 # the whole MLP block of a layer
PartRef.whole_layer(12)               # everything in the layer
```

## 2. What is a part, in the weights?

--8<-- "overrides/partials/figures/diagram_head_weights.html"

A model's weights are a few hundred matrices, and an attention head is not one of them. A
layer has one query matrix, one key matrix, one value matrix and one output matrix, shared
by all its heads. Each head owns a band of each:

- **Rows of the query, key and value matrices.** They compute this head's queries, keys and
  values from the layer's input.
- **Columns of the output matrix.** They read this head's result back into the model.

A neuron is the same idea in the MLP: one row of the matrix going in and one column of the
matrix coming out.

`resolve` shows the exact slices a part owns in a given model:

```python
from transformers import AutoModelForCausalLM
from model_garage.surgery import PartRef, resolve

model = AutoModelForCausalLM.from_pretrained("gpt2")
part = resolve(model, PartRef.head(layer=3, head=5))
for s in part.slices:
    print(s.role, s.label)
```

```text
q transformer.h.3.attn.c_attn.weight[:, 320:384]
q transformer.h.3.attn.c_attn.bias[320:384]
o transformer.h.3.attn.c_proj.weight[320:384, :]
k transformer.h.3.attn.c_attn.weight[:, 1088:1152]
k transformer.h.3.attn.c_attn.bias[1088:1152]
v transformer.h.3.attn.c_attn.weight[:, 1856:1920]
v transformer.h.3.attn.c_attn.bias[1856:1920]
```

GPT-2 keeps its query, key and value matrices side by side in one tensor, `c_attn`, and
stores it the other way round from the picture, so the head's bands are columns there. The
harness knows three such layouts and finds the same slices in each. What a part does *not*
own travels with it too: `part.notes` says here that the output bias is shared by every head
of the layer and is not part of the edit.

## 3. What does a swap do?

--8<-- "overrides/partials/figures/diagram_swap.html"

A swap copies a part from a **donor** model into the same place in a **target** model. The
two must have the same architecture and size: a base model and its fine-tune, or two
fine-tunes of one base. Nothing is trained.

Three things are checked on every swap:

- **Read back.** The target's part is compared with the donor's after the write, and again
  after scoring.
- **Nothing else changed.** Every weight tensor the edit did not name must keep its
  checksum.
- **Restored.** After scoring, the target is put back, and that is checked as well.

## 4. What else can be done to a part?

--8<-- "overrides/partials/figures/diagram_edits.html"

Six edits, all with the same three checks. Each can be applied, read back and undone on its
own, without the experiment runner.

## 5. How do I know the edit meant anything?

--8<-- "overrides/partials/figures/diagram_controls.html"

Almost any change to a model moves its score a little. A swap that lowers a benchmark by a
point has shown nothing until it is compared with changes that should *not* carry its
effect. Those are sham edits, and there are two kinds:

- A **location sham** makes the same swap at other places. If those do as much, the effect
  does not belong to the parts you chose.
- A **noise sham** changes the same places by the same amount in a random direction. If
  that does as much, the effect does not come from what the donor learned.

The [second study](../studies/gemma-270m-layer9-swaps.md) is a worked case: a swap that is
significant against the untouched model (p = 0.0001) and ordinary among its shams (p = 0.38).

## 6. What happens in one run?

--8<-- "overrides/partials/figures/diagram_run.html"

`Experiment.run` does all of this for one edit and writes a result file. A run is **valid**
only if every check passed. An edit that wrote the values that were already there makes the
run invalid even though nothing crashed, and a sham that changed nothing is not counted as a
control.

A valid run is one measurement. A result is called **established** only when it also holds
on a second, independent set of items. The [studies](../studies/index.md) say which results
have reached that bar and which have not.

## Next

- [Quick start](quick-start.md): run a head swap with its controls in a few minutes.
- [Surgery guide](../guides/surgery.md): every part, edit, task and option.

## The inspection tools

The package began as a set of smaller tools for looking inside a model, and they are still
in it: `ModelLoader`, `ModelRegistry`, `PyTorchExtractor`, `LayerInjector`, `HookManager`
and `SnapshotCapture`, and the `garage` command line. They do not edit weights and have no
controls. Their tests run on GPT-2 and DistilGPT-2 only; the other model families have
mappings that have not been tested end to end. See the guides on
[extraction](../guides/extraction.md), [injection](../guides/injection.md),
[analysis](../guides/analysis.md) and [composition](../guides/composition.md).
