<h1 align="center">Model Garage</h1>

<p align="center">
  <strong>Take a model apart. Change one part. Measure what it did.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/model-garage/"><img src="https://img.shields.io/pypi/v/model-garage?style=flat-square&color=c2410c" alt="PyPI"></a>
  <a href="https://github.com/Lumi-node/model-garage/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Lumi-node/model-garage/ci.yml?branch=main&style=flat-square&label=tests" alt="Tests"></a>
  <a href="https://github.com/Lumi-node/model-garage/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue?style=flat-square" alt="License"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/pypi/pyversions/model-garage?style=flat-square" alt="Python"></a>
</p>

Model Garage edits the weights of language models part by part: attention heads, MLP
neurons, MLP blocks, whole layers, the embedding and the output head. Every edit runs as an
experiment, with a baseline, sham controls, a read-back that the edit was applied and a
save-and-reload check. A change that any random edit would have made is reported as that.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/parts-dark.svg">
    <img src="docs/assets/figures/parts-light.svg" alt="The parts of a transformer that Model Garage can edit: output head, whole layer, attention head, key/value group, MLP block, MLP neuron and embedding" width="520">
  </picture>
</p>

<p align="center">
  <a href="https://lumi-node.github.io/model-garage/">Documentation</a> ·
  <a href="https://lumi-node.github.io/model-garage/guides/surgery/">Guide</a> ·
  <a href="https://lumi-node.github.io/model-garage/studies/">Studies</a>
</p>

## Install

```bash
pip install model-garage
```

Python 3.10 or later. The surgery harness is in version 0.2.0, which is not on PyPI yet.
Until it is, install from GitHub:

```bash
pip install git+https://github.com/Lumi-node/model-garage.git
```

## A head swap

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from model_garage.surgery import (
    ChoiceTask, Experiment, PartRef, SwapEdit, location_shams, noise_shams,
)

target = AutoModelForCausalLM.from_pretrained("base-model", dtype=torch.float32).eval()
donor = AutoModelForCausalLM.from_pretrained("its-fine-tune", dtype=torch.float32).eval()
tokenizer = AutoTokenizer.from_pretrained("base-model")

# (prompt, choices, index of the right choice)
items = [("Question: Which is a mammal?\nAnswer:", [" a trout", " a bat", " a wasp"], 1), ...]
task = ChoiceTask(tokenizer, items, metric="margin")

heads = [PartRef.head(layer=3, head=5)]
swap = SwapEdit(donor, heads, donor_name="its-fine-tune")

# controls: the same swap at other places, and random changes of the same size
shams = location_shams(donor, target, heads, n=20, seed=0)
shams += noise_shams(target, swap, n=10, seed=0)

result = Experiment(
    target, task, name="head-swap-L3H5", part="attention_head", operation="swap",
).run(swap, shams=shams, folds=3, recompile=True)

print(result.summary())
result.save("results/head_swap_L3H5.json")
```

The target model is edited in place and restored after every arm.

## What every run checks

| Arm or check | What it shows |
|---|---|
| **Baseline**, scored twice | The untouched model, and how much the scorer moves by itself |
| **Identity** | The part written back into itself changes nothing |
| **Treatment**, read back | The edited weights equal the donor's, before and after scoring |
| **Location shams** | The same edit at other places: is it these parts, or any parts? |
| **Noise shams** | The same place changed by the same amount at random: is it the donor's content? |
| **Nothing else changed** | Every other weight tensor keeps its checksum; the model is restored after each arm |
| **Save and reload** | The edited model survives a round trip to disk |

A run is `valid` only if the checks pass. An edit that changed nothing is an invalid run, not
a null result.

## What it has measured

Two studies on public models and public benchmarks. The full write-ups, with every number
and the data behind each figure, are on the [studies pages](https://lumi-node.github.io/model-garage/studies/).

### Where a fine-tune's change sits

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/head-sets-dark.svg">
    <img src="docs/assets/figures/head-sets-light.svg" alt="Share of the gap to the fine-tune closed by sets of 256 heads: most-changed 41.6%, twenty random sets 14.4% to 31.8%, least-changed 2.2%" width="720">
  </picture>
</p>

Copying parts of MediPhi into its base, Phi-3.5-mini, shows how much of the fine-tune comes
with each part (84 edits, 750 medical questions from three sources).

- **The 256 heads the fine-tune changed most close 41.6% of the gap** to the fine-tune's own
  answers. Twenty random sets of 256 heads close 14.4% to 31.8%, and the 256 least-changed
  heads close 2.2%. This holds in each of the three question sources (p = 0.04 each).
- All 1,024 heads close 71.2% and all 32 MLP blocks close 67.9%: the two overlap.
- **Not shown:** that any head carries a skill. MediPhi is no more accurate than its base on
  these questions (54.9% against 54.8%), so the measure is behaviour, not ability.

### A result the controls took away

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/sham-cloud-dark.svg">
    <img src="docs/assets/figures/sham-cloud-light.svg" alt="The effect of one MLP swap, minus 0.052, sits inside the range of 25 sham edits, minus 0.131 to plus 0.057" width="720">
  </picture>
</p>

Copying the layer-9 MLP block of gemma-3-270m-it into gemma-3-270m changes the ARC-Easy score
by −0.052. Against the untouched model that is p = 0.0001. Against 25 sham edits it is
p = 0.38: a random edit of the same size does as much. Of five parts swapped at that layer,
three look significant against the baseline alone, and none stands out from its controls on
both question sets.

## Parts and edits

| Part | Named as | What it owns |
|---|---|---|
| Attention head | `PartRef.head(layer, head)` | Query, key and value rows; output columns |
| Key/value group | `PartRef.kv_group(layer, group)` | One key/value head shared by several query heads |
| Attention layer | `PartRef.attention(layer)` | The whole attention module of a layer |
| MLP neuron | `PartRef.neuron(layer, n)` | One row going in and one column coming out |
| MLP block | `PartRef.mlp(layer)` | The whole feed-forward block of a layer |
| Whole layer | `PartRef.whole_layer(layer)` | Attention, MLP and norms |
| Embedding, output head, final norm | `PartRef.embedding()`, `.output_head()`, `.final_norm()` | The ends of the model |

| Edit | What it does |
|---|---|
| `SwapEdit` | Copy a part from a donor model, in place or to another position, whole or blended |
| `ExchangeEdit` | Exchange two parts inside one model |
| `AblateEdit` | Set a part to zero |
| `ScaleEdit` | Multiply some of a part's weights by a factor |
| `NoiseEdit` | Add random noise of a chosen size |
| `IdentityEdit` | Write a part back into itself |

## Models checked

The self-check tests the slicing on a model before you trust an edit to it: exchanging two
whole heads must leave the outputs unchanged, and exchanging only part of them must not.

```bash
python -m model_garage.surgery.selfcheck gpt2
```

| Model | Weight layout | Layers × heads | Key/value heads | Self-check |
|---|---|---|---|---|
| gpt2 | `gpt2` | 12 × 12 | one per head | pass |
| distilgpt2 | `gpt2` | 6 × 12 | one per head | pass |
| gemma-3-270m | `llama` | 18 × 4 | 1 shared by 4 heads | pass |
| gemma-3-270m-it | `llama` | 18 × 4 | 1 shared by 4 heads | pass |
| functiongemma-270m-it | `llama` | 18 × 4 | 1 shared by 4 heads | pass |
| Phi-3.5-mini-instruct | `phi3` | 32 × 32 | one per head | pass |
| MediPhi | `phi3` | 32 × 32 | one per head | pass |

Other models with one of these three layouts should work. Run the self-check first.

## What it is not

- **Not for models of different shapes.** Parts move between models of one architecture and
  size: a base model and its fine-tunes, or two fine-tunes of one base.
- **Not an activation toolkit.** It edits weights, not activations at run time. For hooks,
  activation patching and sparse autoencoders, use TransformerLens, nnsight or pyvene.
- **Not a merging tool.** mergekit combines whole models and ranges of layers into a new
  model. Model Garage changes one part at a time and reports what that part did.

## Also in the package

The package began as a set of smaller tools, which are still here. They are tested on GPT-2
and DistilGPT-2 only.

| Tool | What it does |
|---|---|
| `garage open`, `extract`, `analyze`, `compare` | A command line for inspecting a model and its components |
| `HookManager`, `SnapshotCapture` | Capture hidden states at a layer |
| `PyTorchExtractor` | Pull a component out as an `nn.Module` |
| `LayerInjector` | Insert a module or a scaling between two layers |
| `ModelRegistry` | Record a model's components and compare two models |

## Earlier drafts

Three early write-ups are in [research/](research/): hidden-state injection ("blades"), MoE
router calibration and neuron sparsity. They are preliminary and have not been peer-reviewed. Two of the
three headline results did not hold up, and each page says what stands and what does not.
They predate the harness and are being re-run through it.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). A new weight layout for the harness, or a study on a
new pair of models, is the most useful contribution.

## License

Apache License 2.0. See [LICENSE](LICENSE).
