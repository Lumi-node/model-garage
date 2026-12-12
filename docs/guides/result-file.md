# Reading a result file

Every run of the harness writes one JSON file. It is written for a reader who did not run
the experiment: it records what was changed, shows that the change was in the model when
the model was scored, and puts the effect beside its controls.

--8<-- "overrides/partials/figures/diagram_result_file.html"

The examples on this page read `results/head_swap_L3H5.json`, the file the
[quick start](../getting-started/quick-start.md) writes. It is plain JSON, so nothing but
Python is needed.

<!-- docs-check: run examples/06_head_swap.py -->

```python
import json

with open("results/head_swap_L3H5.json") as f:
    result = json.load(f)

print(result["name"], "|", result["operation"], "of", result["part"])
print(result["source"], "->", result["target"])
```

```text
head-swap-L3H5 | swap of attention_head
lvwerra/gpt2-imdb -> gpt2
```

The output shown under each block is from one run. In your file the last digits may differ.

If you ran the experiment yourself, the object `run()` returned has the same sections under
the same names: `result.valid`, `result.checks`, `result.evidence`, `result.stats`.

## 1. `valid`: can this run be used at all?

```python
print(result["valid"])
print(result["checks"]["failed"])
```

```text
True
[]
```

`valid` is `true` only when every required check passed. When it is `false`, stop reading:
`checks.failed` names what went wrong, and the numbers further down describe a run that
did not do what it says.

## 2. `checks`: what was verified?

Seven checks decide `valid`:

| Check | `true` means |
|---|---|
| `identity_unchanged` | Writing the part back into itself changed no score and no output |
| `treatment_changed_weights` | The edit wrote values that were not already there |
| `treatment_readback` | The edited weights were read back from the model, before and after scoring, and were the intended ones |
| `treatment_modules_ran` | The edited part of the model was used while the items were scored |
| `no_undeclared_changes` | No weight outside the edit changed |
| `shams_readback` | Every sham edit also read back and was used |
| `recompile_equal` | The edited model, saved and loaded again, had the same weights and gave the same outputs |

`null` means a check was not asked for (a run without shams, or without `recompile=True`).
It does not count against the run. It does mean the file cannot vouch for that point.

Four more entries are for information:

| Entry | What it says |
|---|---|
| `baseline_repeatable` | The untouched model, scored twice, gave the same scores. If not, `noise_floor` at the top of the file says how far apart they were |
| `treatment_changed_outputs` | The edit moved the model's outputs on a fixed test input. An edit can be applied correctly and change nothing that matters |
| `shams_that_changed_nothing` | The number of shams that wrote the values already there. They are not controls and are left out of the statistics |
| `state_restored` | After every arm the model was back to its starting weights. Always `true` in a file: a run that cannot restore the model stops with an error and writes no result |

## 3. `evidence`: what kind of evidence is it?

```python
evidence = result["evidence"]
print(evidence["n_items"], "items,", evidence["seeds"], "run,",
      evidence["independent_measurements"], "source of items")
print("sham control:", evidence["sham_control"], "| read-back:", evidence["readback"])
```

```text
12 items, 1 run, 1 source of items
sham control: True | read-back: True
```

This section is the short description to hold a claim against.

| Field | Meaning |
|---|---|
| `n_items` | How many items were scored |
| `seeds` | 1 for any swap: the edit is deterministic, so a second run gives the same numbers |
| `item_folds`, `fold_sign_consistent` | The items split into folds, and whether the effect has the same sign in each. A consistency check: folds are not counted as seeds |
| `independent_measurements`, `measurement_labels`, `measurements_agree` | How many separate sources the items came from, their names, and whether the effect has the same sign in all of them |
| `baseline`, `identity`, `sham_control`, `readback`, `recompile` | Which controls the run had, each `true` only if it also passed |
| `trained` | `false`: the harness edits weights, it does not train |

A second source of items is what a repeat means for a deterministic edit. The quick-start
run has one source, so however clean it is, it is a demonstration. The
[surgery guide](surgery.md#replication) shows how to give a run its sources.

## 4. `stats`: how big is the effect?

```python
pooled = result["stats"]["pooled"]
low, high = pooled["ci95"]
print(f"effect {pooled['effect']:+.4f}, 95% interval {low:+.4f} to {high:+.4f}")
print(f"against the untouched model: p = {pooled['p_permutation']:.4f}")
print(f"against {pooled['sham_effects']['n']} shams: p = {pooled['p_vs_shams']:.4f}")
print("sham effects:", " ".join(f"{x:+.4f}" for x in sorted(pooled["sham_effect_values"])))
```

```text
effect +0.0040, 95% interval +0.0020 to +0.0062
against the untouched model: p = 0.0049
against 12 shams: p = 0.0769
sham effects: -0.0012 -0.0005 -0.0002 +0.0005 +0.0008 +0.0009 +0.0010 +0.0011 +0.0011 +0.0019 +0.0020 +0.0023
```

| Field | Meaning |
|---|---|
| `baseline_mean`, `treatment_mean` | The mean score over the items, before and after the edit |
| `effect` | The mean change, item by item |
| `ci95` | A 95% bootstrap interval for the effect |
| `p_permutation` | Against the untouched model: a paired sign-flip test of "the mean change is zero" |
| `sham_effect_values`, `sham_effects` | The effect of every sham edit, then their mean, spread and range |
| `p_vs_shams` | Against the shams: how many shams moved the score at least as far as the treatment did, counting the treatment itself, as a share. With `k` shams it cannot go below `1/(k+1)` |
| `effect_minus_sham_mean` | The effect with the average sham effect taken off |

The two p-values answer different questions, and the second is the harder one to pass. Here
the swap is clear against the untouched model (p = 0.005). Against its shams it moved the
score further than all twelve, and 1/13 = 0.077 is the smallest value twelve shams can give.
The file cannot say more than that, and neither should a sentence written from it.

`stats.folds` has the same fields for each fold, and `stats.groups` for each source of
items when the task names them. A task that scores right or wrong also has `mcnemar`: the
items gained, the items lost, and the exact p-value of that split.

## 5. `arms`: what exactly was changed?

```python
treatment = result["arms"]["treatment"]
receipt = treatment["receipt"]
print(treatment["edit"])
print(receipt["params"])
print(receipt["changed_elements"], "of", receipt["numel"], "numbers changed")
print("read back after scoring:", treatment["readback_after_scoring"]["method"])
print([(sham["edit"]["kind"], sham["edit"]["parts"][0]) for sham in result["arms"]["shams"]])
```

```text
{'kind': 'swap', 'parts': ['L3.H5'], 'alpha': 1.0, 'donor': 'lvwerra/gpt2-imdb'}
['transformer.h.3.attn.c_attn.bias', 'transformer.h.3.attn.c_attn.weight', 'transformer.h.3.attn.c_proj.weight']
196800 of 196800 numbers changed
read back after scoring: exact match with the donor
[('swap', 'L2.H9'), ('swap', 'L0.H1'), ('swap', 'L3.H9'), ('swap', 'L3.H4'), ('swap', 'L9.H4'), ('swap', 'L9.H1'), ('swap', 'L5.H2'), ('swap', 'L6.H2'), ('noise', 'L3.H5'), ('noise', 'L3.H5'), ('noise', 'L3.H5'), ('noise', 'L3.H5')]
```

`arms` holds the baseline, the identity arm, the treatment and every sham. Each has its
`scores`, one per item in the same order, so any two arms can be compared item by item.
Each arm that edits the model also has:

| Field | Meaning |
|---|---|
| `edit` | What was asked for: the kind of edit, the parts, the donor |
| `receipt` | What was written: the weights touched, how many numbers changed, and the size of the change (`delta_norm`) beside the size of what was there (`old_norm`). Its `notes` name anything left alone on purpose, such as a bias shared by every head of a layer |
| `readback_after_apply`, `readback_after_scoring` | The weights compared with the intended ones, twice |
| `module_calls` | How many times the edited part ran during scoring |
| `probe_max_abs_diff` | How far the edit moved the outputs on the fixed test input |
| `undeclared_changes` | Weights outside the edit that changed. Empty in a valid run |
| `recompile` | For the treatment, when asked for: the save-and-load comparison |

A file saved with `scores="compact"` keeps the per-item scores of the baseline and the
treatment only. `scores_kept` at the top of the file says which kind it is.

## 6. `task`, `model`, `env`: is this the same test as another file?

```python
print(result["task"]["fingerprint"], result["model"]["state_id"])
print(result["env"]["torch"], result["env"]["transformers"])
```

- `task.fingerprint` is a hash of the items, as token ids, and of the scoring settings.
  Two files with the same fingerprint were scored on the same items in the same way.
- `model.state_id` is a hash of every weight of the model before the run: each
  parameter's name, type, shape and stored bytes. Two files with the same `state_id`
  started from the same weights, on any machine. `model.state_id_method` names how it was
  made.
- `env` has the versions of Model Garage, Python, PyTorch and transformers, the number of
  CPU threads PyTorch used, the seed of the fold split and the number of resamples behind
  the interval and the p-value.

Effects from two files can be set side by side only when both hashes match.

!!! note "Files written by version 0.2.0"
    They have no `state_id_method` and no `env.model_garage`. Their `state_id` was made
    from sums of the weights, and the last digits of a sum depend on the machine and on
    the number of CPU threads. So in those files an equal `state_id` still means the same
    weights, but a different one does not mean different weights. Compare
    `task.fingerprint` and the model names instead, or run again with 0.2.1.

The scores themselves also move in their last digits between machines, because PyTorch
adds in a different order with a different number of CPU threads. In the quick-start run,
on one machine, no score moved by more than 0.00011 between 1 thread and 16. With 12 items
that is enough to move the p-value against the untouched model from 0.0049 to 0.0054: of
the 4,096 ways to flip the signs, 20 are as extreme as the result in one run and 22 in the
other. The run is valid in both, every check gives the same answer, the effect is +0.0040
and the swap is beyond all 12 of its shams. `env.torch_threads` and `model.device` say
which setting a file came from.

## Before repeating a number from a file

1. `valid` is `true`.
2. `evidence.sham_control` and `evidence.readback` are `true`.
3. `stats.pooled.p_vs_shams` is small, and there are enough shams for it to be: 19 for
   0.05.
4. `evidence.independent_measurements` is 2 or more, and `measurements_agree` is `true`.
5. `ci95` is narrow enough for the size of effect being claimed.

The quick-start file passes the first two. That is the difference between a run that
worked and a result: the [first study](../studies/phi35-mediphi-head-swap.md) shows a run
that passes all five.
