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
experiment: a baseline, the part written back into itself, and a read-back that the edit was
applied. Sham edits and a save-and-reload check are added in the same call, and the result
file says which of them a run had. Beside its shams, a change that any random edit would
have made is reported as that.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/parts-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/parts-light.svg" alt="The parts of a transformer that Model Garage can edit: output head, whole layer, attention head, key/value group, MLP block, MLP neuron and embedding" width="520">
  </picture>
</p>

<p align="center">
  <a href="https://lumi-node.github.io/model-garage/">Documentation</a> ·
  <a href="https://lumi-node.github.io/model-garage/getting-started/concepts/">How it works</a> ·
  <a href="https://lumi-node.github.io/model-garage/getting-started/quick-start/">Quick start</a> ·
  <a href="https://lumi-node.github.io/model-garage/studies/">Studies</a>
</p>

## How it works

**A part is a set of weights.** An attention head is not one matrix. It is a band of rows in
the layer's query, key and value matrices and a band of columns in its output matrix. The
harness finds those slices in each model.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/head-weights-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/head-weights-light.svg" alt="One attention head in the weights: a band of rows in the query, key and value matrices of its layer, and a band of columns in the output matrix" width="720">
  </picture>
</p>

**A swap copies them from another model.** The donor and the target have the same
architecture and size, usually a base model and its fine-tune. Nothing is trained. The edit
is read back, every other weight is checked, and the target is restored afterwards.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/swap-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/swap-light.svg" alt="A swap copies one part from a donor model into the same place in a target model; the edit is read back, nothing else may change, and the target is restored" width="720">
  </picture>
</p>

**Controls say whether it meant anything.** Almost any change moves a score a little. The
same swap is made at other places, and the same place is changed by the same amount at
random. An effect counts only if it stands out from both.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/controls-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/controls-light.svg" alt="Two kinds of sham edit: location shams make the same swap at other heads, noise shams change the same head by the same amount at random" width="720">
  </picture>
</p>

The documentation has [all six pictures](https://lumi-node.github.io/model-garage/getting-started/concepts/), with the code
for each.

## Install

```bash
pip install model-garage
```

Python 3.10 or later. PyTorch and Transformers are installed with it.

## Try it

This copies one attention head of a GPT-2 fine-tuned on film reviews into plain GPT-2, with
its controls. Both models are small and public, and a CPU is enough.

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

About half a minute on a desktop CPU:

```text
head-swap-L3H5: swap of attention_head, lvwerra/gpt2-imdb -> gpt2
  valid: True
  items: 12, item folds: 3, shams: 12
  baseline mean 0.5172, treatment mean 0.5212
  effect +0.0040  (95% CI +0.0020 to +0.0062, paired p = 0.004883)
  sham effects: mean +0.0008, range -0.0012 to +0.0023; treatment against shams p = 0.07692
```

The last digits may differ on your machine. Read the last line first. Against the untouched
model the swap looks clear (p = 0.005).
Against its twelve shams it moved the score more than any of them, which is all twelve shams
can say: p = 1/13. Twelve sentences make a demonstration, not a finding. The
[quick start](https://lumi-node.github.io/model-garage/getting-started/quick-start/) goes through the output line by line and
shows how to turn this into a real experiment.

The same steps are in a notebook, with a chart of the result:
[`examples/quick_start.ipynb`](https://github.com/Lumi-node/model-garage/blob/main/examples/quick_start.ipynb)
([open it in Colab](https://colab.research.google.com/github/Lumi-node/model-garage/blob/main/examples/quick_start.ipynb)).
The run writes one JSON file;
[Reading a result file](https://lumi-node.github.io/model-garage/guides/result-file/) explains every section of it.

## What a run checks

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/run-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/run-light.svg" alt="One run: baseline scored twice, identity edit, the treatment with read-back and restore, the sham edits, then the statistics and the result file" width="720">
  </picture>
</p>

| Arm or check | In | What it shows |
|---|---|---|
| **Baseline**, scored twice | every run | The untouched model, and how much the scorer moves by itself |
| **Identity** | every run | The part written back into itself changes nothing |
| **Treatment**, read back | every run | The edited weights equal the donor's, before and after scoring |
| **Location shams** | runs given them (`shams=`) | The same edit at other places: is it these parts, or any parts? |
| **Noise shams** | runs given them (`shams=`) | The same place changed by the same amount at random: is it the donor's content? |
| **Nothing else changed** | every run | Every other weight tensor keeps its checksum; the model is restored after each arm |
| **Save and reload** | runs that ask (`recompile=True`) | The edited model survives a round trip to disk |

A run is `valid` only if the checks it ran pass. An edit that changed nothing is an invalid
run, not a null result. A run without shams can be valid: its result file then says
`evidence.sham_control: false`, and no study here calls such a result established.

## What it has measured

<!-- results:start (generated from studies/_pages/readme-results.md by scripts/build_site_figures.py; edit that file) -->
Four studies on public models and public data. The full write-ups, with every number
and the data behind each figure, are on the [studies pages](https://lumi-node.github.io/model-garage/studies/).

### Where a fine-tune's change sits

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/head-sets-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/head-sets-light.svg" alt="Share of the gap to the fine-tune closed by sets of 256 heads: most-changed 41.6%, twenty random sets 14.4% to 31.8%, least-changed 2.2%" width="720">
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
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/sham-cloud-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/sham-cloud-light.svg" alt="The effect of one MLP swap, minus 0.052, sits inside the range of 25 sham edits, minus 0.131 to plus 0.057" width="720">
  </picture>
</p>

Copying the layer-9 MLP block of gemma-3-270m-it into gemma-3-270m changes the ARC-Easy score
by −0.052. Against the untouched model that is p = 0.0001. Against 25 sham edits it is
p = 0.38: a random edit of the same size does as much. Of five parts swapped at that layer,
three look significant against the baseline alone, and none stands out from its controls on
both question sets.

### The same test on a second pair

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/two-pairs-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/two-pairs-light.svg" alt="In Phi-3.5-mini the 256 most-changed heads close 41.6% of the gap, beyond all twenty random sets at 14.4% to 31.8%. In GPT-2 the 36 most-changed heads close 5.5%, inside the twenty random sets at minus 9.2% to 9.8%" width="720">
  </picture>
</p>

The first study's test, run on GPT-2 and its fine-tune gpt2-imdb (81 swaps on each of two
measures, 750 review openings from three sources). The rule for "it holds" was written down
before the run.

- **It did not hold.** The 36 heads the fine-tune changed most close 5.5% of the gap. Twenty
  random sets of 36 heads close −9.2% to 9.8%, and five of them reach as far
  (p = 0.28, 0.36 and 0.20 in the three sources).
- In this pair the heads carry little of the fine-tune at all: all 144 close 7.6%, the MLP
  blocks 54.9%, and the embedding with the final norm 50.7%.
- **Not shown:** why the two pairs differ. The first result holds on its pair; on this
  evidence it is not a general property of fine-tunes.
- The scripts are in [`studies/gpt2-imdb-head-swap/`](https://github.com/Lumi-node/model-garage/tree/main/studies/gpt2-imdb-head-swap), so the
  study can be run again.

### Which parts carry a skill

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/skill-neurons-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/skill-neurons-light.svg" alt="Scored on real review text, the 9,216 most-changed neurons carry 32.9% of the fine-tune's gain, beyond all 24 random sets at 24.4% to 29.7%. Scored on the fine-tune's own continuations they carry 25.5%, inside the 24 random sets at 14.3% to 28.7%" width="720">
  </picture>
</p>

gpt2-imdb predicts the text of film reviews better than GPT-2 does, including reviews it did
not train on. Copying its parts into GPT-2 shows which parts carry that gain (118 swaps on
each of two measures, 1,600 review openings, three sources of unseen film reviews and two
controls). The rules for "it holds" were written down before the run.

- **The MLP blocks carry 65.0% of the gain and the heads 28.4%.** Each is beyond all 24
  random changes of the same size, in every source (p = 0.04).
- **The quarter of the MLP neurons the fine-tune changed most carries 32.9%.** 24 random
  quarters carry 24.4% to 29.7%, and none reaches it in any source (p = 0.034). The margin
  is small.
- The embedding with the output head and final norm does not pass its rule (9.8%).
- **Not shown:** that the skill sits only in these parts, or that this holds beyond one pair
  and one skill. Scored on the fine-tune's own continuations, the measure of the earlier
  studies, the same neurons do not stand out (25.5% against 14.3% to 28.7%).
- The scripts are in [`studies/gpt2-imdb-skill-swap/`](https://github.com/Lumi-node/model-garage/tree/main/studies/gpt2-imdb-skill-swap), so the
  study can be run again.
<!-- results:end -->

## Parts and edits

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/edits-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/edits-light.svg" alt="The six edits on one part: swap copies it from a donor, exchange trades two parts, ablate sets it to zero, scale multiplies it, noise adds a random change, identity writes it back unchanged" width="720">
  </picture>
</p>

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

Three early write-ups are in [research/](https://github.com/Lumi-node/model-garage/tree/main/research): hidden-state injection ("blades"), MoE
router calibration and neuron sparsity. They are preliminary and have not been peer-reviewed. Two of the
three headline results did not hold up, and each page says what stands and what does not.
They predate the harness and are being re-run through it.

## Contributing

See [CONTRIBUTING.md](https://github.com/Lumi-node/model-garage/blob/main/CONTRIBUTING.md). A new weight layout for the harness, or a study on a
new pair of models, is the most useful contribution.

## License

Apache License 2.0. See [LICENSE](https://github.com/Lumi-node/model-garage/blob/main/LICENSE).
