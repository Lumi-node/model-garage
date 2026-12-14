# Quick start

A head swap with its controls, on two small public models. A CPU is enough, and nothing is
trained.

The same steps are in a notebook, with a chart of the result:
[`examples/quick_start.ipynb`](https://github.com/Lumi-node/model-garage/blob/main/examples/quick_start.ipynb)
([open it in Colab](https://colab.research.google.com/github/Lumi-node/model-garage/blob/main/examples/quick_start.ipynb)).

## 1. Install

```bash
pip install model-garage
```

Python 3.10 or later. PyTorch and Transformers are installed with it.

## 2. Check the model

Before trusting an edit to a model, check that the harness slices it correctly:

```bash
python -m model_garage.surgery.selfcheck gpt2
```

```text
layout: gpt2, 12 layers, 12 heads (12 key/value) of size 64, MLP width 3072, weights torch.float32
note: the output head is tied to the input embedding: they are one tensor
[PASS] coverage L0
[PASS] head exchange L0  whole 7.63e-05, partial 6.08e+00, tolerance 1.21e-02
[PASS] key/value pairing L0  values against outputs 0.00e+00, balanced scaling 0.00e+00, tolerance 1.21e-02
[PASS] neuron exchange L0  whole 7.63e-05, partial 5.75e+00, tolerance 1.21e-02
...
[PASS] state restored
selfcheck: PASS
```

The self-check needs no data. Exchanging two whole heads only relabels them, so the model's
outputs must not move ("whole"); exchanging only part of them must move the outputs
("partial"). If the slicing were wrong, the first number would be large.

## 3. Run a head swap

This copies one attention head of a GPT-2 fine-tuned on film reviews into plain GPT-2, and
scores both on twelve one-line reviews. It is `examples/06_head_swap.py` in the repository.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_garage.surgery import (
    ChoiceTask,
    Experiment,
    PartRef,
    SwapEdit,
    location_shams,
    noise_shams,
)

BASE = "gpt2"
FINE_TUNE = "lvwerra/gpt2-imdb"  # GPT-2 fine-tuned on film reviews

target = AutoModelForCausalLM.from_pretrained(BASE).eval()
donor = AutoModelForCausalLM.from_pretrained(FINE_TUNE).eval()
tokenizer = AutoTokenizer.from_pretrained(BASE)

# What to score: the model must prefer the right word after each prompt.
REVIEWS = [
    ("A dull, lifeless film with nothing to say.", "negative"),
    ("I laughed the whole way through and left smiling.", "positive"),
    ("The plot makes no sense and the acting is worse.", "negative"),
    ("A warm, funny story with a wonderful cast.", "positive"),
    ("Two hours of my life that I will never get back.", "negative"),
    ("Beautifully shot, and the ending moved me to tears.", "positive"),
    ("Clumsy, loud and boring from start to finish.", "negative"),
    ("One of the best films I have seen in years.", "positive"),
    ("The jokes fall flat and the pacing drags.", "negative"),
    ("Sharp writing and a brilliant lead performance.", "positive"),
    ("A tired sequel that nobody asked for.", "negative"),
    ("Charming, clever and full of heart.", "positive"),
]
CHOICES = [" positive", " negative"]  # each choice starts with its space
items = [
    (f"Review: {text}\nSentiment:", CHOICES, CHOICES.index(" " + label)) for text, label in REVIEWS
]
task = ChoiceTask(tokenizer, items, metric="margin")

# The edit: head 5 of layer 3, copied from the fine-tune into the base.
heads = [PartRef.head(layer=3, head=5)]
swap = SwapEdit(donor, heads, donor_name=FINE_TUNE)

# The controls: the same swap at other heads, and random changes of the same size.
shams = location_shams(donor, target, heads, n=8, seed=0)
shams += noise_shams(target, swap, n=4, seed=0)

result = Experiment(
    target,
    task,
    name="head-swap-L3H5",
    part="attention_head",
    operation="swap",
    source=FINE_TUNE,
    target=BASE,
).run(swap, shams=shams, folds=3, recompile=True)

print(result.summary())
result.save("results/head_swap_L3H5.json")
```

On a desktop CPU it takes about half a minute and prints:

```text
head-swap-L3H5: swap of attention_head, lvwerra/gpt2-imdb -> gpt2
  valid: True
  items: 12, item folds: 3, shams: 12
  baseline mean 0.5172, treatment mean 0.5212
  effect +0.0040  (95% CI +0.0020 to +0.0062, paired p = 0.004883)
  sham effects: mean +0.0008, range -0.0012 to +0.0023; treatment against shams p = 0.07692
```

The last digits may differ on your machine, and the paired p with them: PyTorch adds in a
different order with a different number of CPU threads. On two machines this run gave
0.0049 with 1 and 4 threads and 0.0054 with 16.

## 4. Read the result

--8<-- "overrides/partials/figures/diagram_run.html"

| Line | What it says |
|---|---|
| `valid: True` | Every check passed: the identity edit changed nothing, the head read back as the donor's before and after scoring, no other weight moved, the model was restored, and the edited model came back the same from disk |
| `baseline mean`, `treatment mean` | The score before and after. Here the score is the margin: the log-probability of the right word minus that of the wrong one |
| `effect ... paired p` | The change against the untouched model, item by item |
| `sham effects ... treatment against shams p` | The same change against 12 edits that should not carry it: 8 swaps of other heads, and 4 random changes of the same size to this head |

Read the last line first. Against the untouched model this swap looks clear (p = 0.005).
Against its shams it moved the score more than any of the twelve, and that is the most
twelve shams can say: with `k` shams the smallest possible p is `1/(k+1)`, here 1/13 = 0.077.

Twelve sentences and twelve shams make a demonstration, not a finding. The same checks and
the same two comparisons are in every result file:

```python
result.valid                      # True
result.checks["failed"]           # []
result.evidence["sham_control"]   # True
result.stats                      # effect, interval and both p-values, also per fold
```

The run also wrote `results/head_swap_L3H5.json`, with every number above and every check
behind them. [Reading a result file](../guides/result-file.md) goes through it section by
section.

## 5. Make it a real experiment

- **Real items, from more than one source.** Give the task benchmark questions, and label
  each item with its source (`groups=`). The result then reports every source on its own:
  a second independent source is what a replication is here.
- **More shams.** `n=20` location shams and `n=10` noise shams allow p down to 0.03.
- **Other parts.** `PartRef.mlp(3)` for the MLP block of a layer, `PartRef.whole_layer(3)`
  for the layer, or `[PartRef.head(3, h) for h in range(12)]` for all of its heads.
- **Your own models.** Any base model and its fine-tune with one of the three supported
  weight layouts. Run the self-check on them first.

The [surgery guide](../guides/surgery.md) covers each of these, and
[How it works](concepts.md) explains the method in six pictures.

## A tour of the inspection tools

The package also has tools for looking inside a model without editing its weights. They are
older than the harness, have no controls, and are tested on GPT-2 and DistilGPT-2 only.

### Open a model

=== "Python"

    ```python
    from model_garage import ModelLoader

    loader = ModelLoader()
    model, tokenizer, info = loader.load("gpt2")
    print(f"Loaded {info['model_id']}: {info['total_params']:,} parameters")
    ```

=== "CLI"

    ```bash
    garage open gpt2
    ```

### Decompose it into parts

```python
from model_garage import ModelRegistry

registry = ModelRegistry()
spec = registry.register("gpt2", model)

print(f"{len(spec.parts)} extractable parts:")
for name, part in list(spec.parts.items())[:5]:
    print(f"  {name}: {part.part_type.value} [{part.input_dim}d]")
```

The registry analyzes the model architecture and catalogs every extractable component — the attention block and FFN of each layer, embeddings, normalization layers, and the output head.

### Extract a component

```python
from model_garage.extract.pytorch import PyTorchExtractor

extractor = PyTorchExtractor("gpt2")
extractor.load_model()

# Pull out attention from layer 6
attn = extractor.extract_component("self_attention", layer_idx=6)
print(f"Extracted: {sum(p.numel() for p in attn.parameters()):,} parameters")

# It's a real nn.Module — test it in isolation
from model_garage.extract.pytorch import ComponentTester
tester = ComponentTester()
result = tester.test_attention(attn)
print(f"Test: {'PASS' if result['success'] else 'FAIL'}")
```

!!! tip "Real Modules"
    Extracted components are real `nn.Module` objects with full parameters.
    You can run them, analyze them, save them, or transplant them into another model.

### Inject a change at run time

```python
import torch
from model_garage.inject.layer import LayerInjector

input_ids = tokenizer("The meaning of life is", return_tensors="pt").input_ids

# Inject scaling at layer 6
with LayerInjector(model) as injector:
    injector.inject_scaling("transformer.h.6", scale=0.9)
    with torch.no_grad():
        output = model.generate(input_ids, max_new_tokens=20)
print(tokenizer.decode(output[0]))
```

Injections are applied as context managers — they modify the forward pass temporarily and clean up automatically when the `with` block exits.

### Capture hidden states

```python
from model_garage.snapshot.capture import SnapshotCapture

capture = SnapshotCapture(model)
snapshots = capture.run(
    input_ids,
    layers=["transformer.h.0", "transformer.h.6", "transformer.h.11"]
)

for name, snap in snapshots.items():
    print(f"{name}: mean={snap.mean_activation:.4f}, sparsity={snap.sparsity:.2%}")
```

### Compare two models

```python
model_b, _, _ = loader.load("distilgpt2")
registry.register("distilgpt2", model_b)

comparison = registry.compare("gpt2", "distilgpt2")
print(f"Same hidden dim: {comparison['hidden_dims'][0] == comparison['hidden_dims'][1]}")
print(f"Compatible: {comparison['compatible_parts']}")
```

The [extraction](../guides/extraction.md), [injection](../guides/injection.md) and
[analysis](../guides/analysis.md) guides go further, and the
[examples](https://github.com/Lumi-node/model-garage/tree/main/examples) directory has
complete scripts.
