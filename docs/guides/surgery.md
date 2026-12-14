# Surgery Harness

Swap, exchange, ablate or perturb a part of a model, and measure the result with the arms
that make it worth reading.

An edit to a model can look like a result and be nothing: the edit was never applied, the
scorer ran a different copy of the model, or any change of that size would have done the
same. The harness runs the same checks around every edit so those cases are reported
instead of published.

## What a run contains

--8<-- "overrides/partials/figures/diagram_run.html"

| Arm or check | What it shows |
|---|---|
| **Baseline**, scored twice | The untouched model's score, and how much the scorer moves on its own |
| **Identity** | The part written back into itself changes nothing (exactly, when the scorer is deterministic; otherwise within the scorer's own noise) |
| **Treatment** | The edit, read back from the model before and after scoring |
| **Location shams** (when given) | The same edit at other places: is it *these* parts, or any parts? |
| **Noise shams** (when given) | The same place changed by the same amount at random: is it the donor's *content*? |
| **Module ran** | The edited module's forward pass was counted during scoring |
| **Nothing else changed** | Every weight tensor the edit did not declare has the checksum it had before |
| **Restored** | After each arm the model is exactly what it was |
| **Recompile** (optional) | The edited model survives save and reload |
| **Folds** (with `folds=k`) | The effect on disjoint sets of items, as a check that a few items do not carry it |

Every run can be saved as one JSON file; [Reading a result file](result-file.md) explains
each section of it.

The shams are the edits passed as `shams=`; a run given none has none, can still be valid,
and says `evidence.sham_control: false` in its result. The recompile check runs with
`recompile=True`.

A run is `valid` only if the required checks pass. A run that is not valid says which
check failed. Two cases are invalid even though every arm ran cleanly:

- **A treatment that changed nothing.** If the donor's part equals the target's (a layer the
  fine-tune never touched, or `alpha=0`), the effect is exactly zero and proves nothing.
- **Shams that changed nothing** are not controls. They are left out of the sham statistics
  and counted in `checks.shams_that_changed_nothing`; a run whose shams all changed nothing
  has `evidence.sham_control: false`.

The two kinds of sham answer different questions:

--8<-- "overrides/partials/figures/diagram_controls.html"

## A head swap

--8<-- "overrides/partials/figures/diagram_swap.html"

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from model_garage.surgery import (
    ChoiceTask, Experiment, PartRef, SwapEdit, location_shams, noise_shams,
)

BASE, FINE_TUNE = "gpt2", "lvwerra/gpt2-imdb"   # GPT-2, and GPT-2 fine-tuned on film reviews
target = AutoModelForCausalLM.from_pretrained(BASE).eval()
donor = AutoModelForCausalLM.from_pretrained(FINE_TUNE).eval()
tokenizer = AutoTokenizer.from_pretrained(BASE)

# (prompt, choices, index of the right choice); each choice starts with its space
CHOICES = [" positive", " negative"]
film_items = [
    ("Review: A dull, lifeless film with nothing to say.\nSentiment:", CHOICES, 1),
    ("Review: I laughed the whole way through and left smiling.\nSentiment:", CHOICES, 0),
    ("Review: The plot makes no sense and the acting is worse.\nSentiment:", CHOICES, 1),
    ("Review: A warm, funny story with a wonderful cast.\nSentiment:", CHOICES, 0),
    ("Review: Two hours of my life that I will never get back.\nSentiment:", CHOICES, 1),
    ("Review: Beautifully shot, and the ending moved me to tears.\nSentiment:", CHOICES, 0),
]
task = ChoiceTask(tokenizer, film_items, metric="margin")

refs = [PartRef.head(layer=3, head=5)]
treatment = SwapEdit(donor, refs, donor_name=FINE_TUNE)
shams = location_shams(donor, target, refs, n=8, seed=0)    # other heads of the donor
shams += noise_shams(target, treatment, n=4, seed=0)        # same head, random change

result = Experiment(
    target, task, name="head-swap-L3H5", part="attention_head", operation="swap",
    source=FINE_TUNE, target=BASE,
).run(treatment, shams=shams, folds=3, recompile=True)

print(result.summary())
result.save("results/head_swap_L3H5.json")
```

The target model is edited in place and restored after every arm. If an arm leaves it
changed, the run stops with `SurgeryIntegrityError`.

Six sentences make an example, not a measurement. The [quick start](../getting-started/quick-start.md)
goes through the output of a run like this line by line.

## Parts

`PartRef` names a part; the harness resolves it to the exact weights the part owns.

--8<-- "overrides/partials/figures/diagram_head_weights.html"

| Constructor | Part |
|---|---|
| `PartRef.head(layer, head)` | One attention head: its query, key and value rows and its output columns |
| `PartRef.kv_group(layer, group)` | One shared key/value head (models with grouped key/value heads) |
| `PartRef.attention(layer)` | The whole attention module of a layer |
| `PartRef.mlp(layer)` | The whole MLP of a layer |
| `PartRef.neuron(layer, n)` | One MLP neuron: its row going in and its column coming out |
| `PartRef.whole_layer(layer)` | Everything in the layer, norms included |
| `PartRef.embedding()`, `PartRef.output_head()`, `PartRef.final_norm()` | The ends of the model |
| `PartRef.whole_model()` | Every weight |

Two facts travel with a resolved part as notes, and end up in the result file:

- **Shared keys and values.** Where several query heads read one key/value head (grouped
  query attention), a single head owns only its query rows and output columns.
  `PartRef.head(..., with_shared_kv=True)` also takes the shared key/value head, and says
  which other heads that changes.
- **Tied output head.** Where the output head is the same tensor as the input embedding,
  swapping one swaps the other.

## Edits

--8<-- "overrides/partials/figures/diagram_edits.html"

| Edit | What it does |
|---|---|
| `SwapEdit(donor, refs)` | Copy parts from a donor of the same shape. `mapping=[(donor_part, target_part)]` moves a part to another place; `alpha` blends instead of replacing |
| `ExchangeEdit([(a, b)])` | Exchange two parts inside one model |
| `AblateEdit(refs)` | Set a part to zero (`roles=["o"]` zeroes only a head's output columns) |
| `NoiseEdit(refs, relative=0.1)` | Add random noise of a chosen size (rescaled after rounding to the weights' precision, so it is the size asked for in bfloat16 too) |
| `ScaleEdit([(refs, {"q": 0.5, "k": 2.0})])` | Multiply some slices of a part by a factor |
| `IdentityEdit(refs)` | Write a part back into itself |

Shapes and dtypes must match exactly; a mismatch raises `ShapeMismatch` before anything is
written. Every edit has `apply`, `readback` and `revert`, and can be used without the
runner. `apply` is all or nothing: if it fails part-way, what was written is put back. The
original weights are kept on the CPU. An edit belongs to the model it was applied to.

## Scoring

The built-in tasks are teacher-forced: they read the probability of a known continuation,
so the same model always gets the same score and there is no generation length to choose.

- `LogProbTask(tokenizer, [(prompt, target), ...])`: mean log-probability of the target.
- `ChoiceTask(tokenizer, [(prompt, choices, answer), ...])`: each choice is scored by its
  own text. `metric="accuracy"` or `metric="margin"`.
- `CallableTask(name, n_items, fn)`: any function that returns one score per item.

Items are never truncated. An item longer than `max_tokens` is an error.

A prompt or a target can also be given as a list of token ids, which is used as it is. That
is how to score what another model wrote, token for token: record the donor's own greedy
continuation once, then score every edited model by the probability it gives to those
tokens. The untouched target is then 0% of the way to the donor and the fully swapped model
is 100%, whether or not the donor is better at any benchmark.

## Replication

The edits here are deterministic: no training, no sampling. Running the same edit twice
gives the same numbers, so one run reports `evidence.seeds: 1`.

`folds=k` splits the items into `k` disjoint sets and reports the effect on each. That shows
whether the effect holds across the items or is carried by a few of them. Folds are parts of
one measurement: they are reported as `evidence.item_folds` and are **not** counted as seeds.

Replicating a deterministic swap means measuring it again on something independent. Give the
task items from more than one source and label each item with its source:

```python
product_items = [
    ("Review: It broke after two days and the seller never replied.\nSentiment:", CHOICES, 1),
    ("Review: Works perfectly and arrived a day early.\nSentiment:", CHOICES, 0),
    ("Review: Cheap plastic, and it does not fit as described.\nSentiment:", CHOICES, 1),
    ("Review: Sturdy, quiet and easy to set up.\nSentiment:", CHOICES, 0),
    ("Review: The battery lasts an hour at most. Avoid.\nSentiment:", CHOICES, 1),
    ("Review: The best purchase I have made this year.\nSentiment:", CHOICES, 0),
]
task = ChoiceTask(
    tokenizer, film_items + product_items, metric="margin",
    groups=["film"] * len(film_items) + ["product"] * len(product_items),
)
```

The result then reports every source on its own under `stats.groups`, counts them in
`evidence.independent_measurements`, and says in `evidence.measurements_agree` whether the
effect has the same sign in all of them. A second pair of models is a second experiment.

## Many edits against one baseline

`Experiment.run` scores the baseline for one treatment. To map a model (every layer, many
head sets), open a session: the baseline is scored once, each edit is scored once under a
name, and results are assembled from the named arms, so one arm can be the treatment of one
result and a sham of another.

```python
experiment = Experiment(
    target, task, name="attention-map", part="attention_layer", operation="swap",
    source=FINE_TUNE, target=BASE,
)
n_layers = target.config.num_hidden_layers

with experiment.open(checkpoint_dir="results/arms") as session:
    session.identity([PartRef.attention(i) for i in range(n_layers)])
    for i in range(n_layers):
        session.arm(f"L{i}", SwapEdit(donor, [PartRef.attention(i)]))
    results = {
        i: session.result(f"L{i}", shams=[f"L{j}" for j in range(n_layers) if j != i],
                          name=f"attention-L{i}", folds=3)
        for i in range(n_layers)
    }
```

`result.save(path, scores="compact")` leaves the per-item scores of the sham and identity
arms out of a result file; in a session they are kept once, in the arm files.

With `checkpoint_dir` each finished arm is written to disk at once. A later session picks
those arms up instead of scoring them again, but only if the baseline scores, the model's
weights, the task and the edit are identical to the ones the arm was scored against.

For a model that does not fit twice on one device, `session.arm(..., recompile=True,
reload_device="cpu")` loads the saved copy elsewhere. The weights are still compared
exactly; the outputs are not, and the result says so.

## Check a new model first

```bash
python -m model_garage.surgery.selfcheck path/or/hub-id --recompile
```

The self-check needs no data. For three layers of the model it checks that:

- every attention and MLP weight belongs to exactly one part;
- exchanging two whole heads, which only relabels them, leaves the outputs unchanged, and
  exchanging only their query rows does not (the negative control);
- where query heads share key/value heads, exchanging two whole groups leaves the outputs
  unchanged;
- a head's value and key rows are the ones it uses: zeroing its value rows gives the same
  outputs as zeroing its output columns, and halving its queries while doubling its keys
  changes nothing;
- the same exchange holds for sixteen pairs of MLP neurons;
- the weights are restored afterwards, and (with `--recompile`) the model survives save and
  reload.

The exit code is 0 only if everything passed.

It has been run in float32 and passes on `gpt2`, `distilgpt2`, `gemma-3-270m`,
`gemma-3-270m-it`, `functiongemma-270m-it`, `Phi-3.5-mini-instruct` and `MediPhi`.

Three weight layouts are supported: GPT-2, Llama-style and Phi-3. The Llama-style layout
(separate `q_proj`, `k_proj`, `v_proj` and `o_proj`, and a gated MLP) was checked on Gemma 3
models (the 270m models listed above) and, in the unit tests, on tiny randomly initialised
Llama and Gemma 3 models. Mistral and Qwen are expected to share the layout, but the harness
has not been run on them. A model with another layout is refused with a message that says
what was found.

## What it does not do

- It does not move a part between models of different shapes. That needs a trained
  interface, which is a different experiment.
- It does not edit activations (injection, steering). Those are in
  [Injection](injection.md).
- It does not decide whether an effect matters. It reports the effect, its interval, where
  it falls among the shams, and whether the run was valid.
