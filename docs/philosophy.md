# Approach

A language model is a machine with parts: attention heads, MLP neurons, MLP blocks, layers,
an embedding and an output head. Model Garage is for taking a model apart into those parts,
editing them, moving them between models, and putting the model back together, while
measuring at every step what a change did.

The name comes from the workshop. A mechanic can pull one part, swap it for another and find
out by test what it was doing. The same should be possible for a model.

## Parts and operations

| | |
|---|---|
| **Parts** | Attention head, key/value group, attention layer, MLP neuron, MLP block, whole layer, embedding, output head |
| **Operations** | Swap, exchange, ablate, scale, add noise, write back unchanged; save and reload |

Each part is resolved to the exact weights it owns, and every operation can be read back
from the model and undone.

## The standard

Editing a model is easy. Knowing whether the edit did anything is not. An edit can look like
a result and be nothing: it was never applied, the scorer ran a different copy of the model,
or any change of that size would have done the same.

So every edit runs as an experiment, and a result is called **established** only with:

1. a baseline,
2. sham controls,
3. a read-back that the edit was applied,
4. a second independent measurement.

Results that fall short are reported with the evidence they have. Results the controls took
away are published next to the ones that held. See the [studies](studies/index.md).

## Where it stands

- **Shown:** where one fine-tune's change sits among the attention heads of its base model.
  In a second pair, [which parts carry](studies/gpt2-imdb-skill-swap.md) a fine-tune's gain
  on text it did not train on: the MLP blocks most of it, the heads part of it, and the
  neurons it changed most a little more than random neurons.
- **Not yet shown:** that either holds beyond its own pair; a skill carried between models
  that are not a base and its fine-tune; a model rebuilt from sorted parts.
- **Tested and not found:** the same pattern in a second pair of models. The
  [same test](studies/gpt2-imdb-head-swap.md) on GPT-2 and gpt2-imdb did not repeat it.
- **Withdrawn:** the conclusions of the [earlier drafts](research/index.md) that did not hold
  up when they were checked.
