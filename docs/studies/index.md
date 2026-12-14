# Studies

Each study is a set of weight edits run through the [surgery harness](../guides/surgery.md)
on public models and public data. The figures and the numbers on these pages are generated
from the result data in the repository's
[`studies/`](https://github.com/Lumi-node/model-garage/tree/main/studies) folder: a numeral
typed into a page by hand stops the build, unless the page declares it as a fixed fact.

## The standard

A result is called **established** only when all four hold:

| Requirement | Why |
|---|---|
| A baseline | The untouched model, scored twice, so the scorer's own movement is known |
| Sham controls | The same edit at other places, and random changes of the same size at the same place |
| A read-back | The edited weights are compared with the donor's; an edit that changed nothing is an invalid run |
| A second independent measurement | The edits are deterministic, so a repeat means a second source of questions or a second pair of models, not a second seed |

Anything less is reported with the evidence it has. Results that the controls took away are
listed next to the ones that held.

## The studies

| Study | Models | Edits | Outcome |
|---|---|---|---|
| [Where a fine-tune's change sits](phi35-mediphi-head-swap.md) | Phi-3.5-mini-instruct, MediPhi | 84 | The 256 most-changed heads close 41.6% of the gap to the fine-tune; random sets of 256 close 14.4% to 31.8%. **Established** for this pair |
| [A result the controls took away](gemma-270m-layer9-swaps.md) | gemma-3-270m, gemma-3-270m-it | 5 swaps, 24 to 40 shams each | Three swaps look significant against the baseline. None stands out from its controls on both question sets |
| [The same test on a second pair](gpt2-imdb-head-swap.md) | GPT-2, gpt2-imdb | 81 swaps on each of two measures | **The first study's result did not repeat.** The 36 most-changed heads close 5.5% of the gap; random sets of 36 close −9.2% to 9.8%, and 5 of 20 reach as far |
| [Which parts carry a skill](gpt2-imdb-skill-swap.md) | GPT-2, gpt2-imdb | 118 swaps on each of two measures | On film reviews the fine-tune did not train on, the MLP blocks carry 65.0% of its gain and the heads 28.4%. The 9,216 most-changed MLP neurons carry 32.9%; random sets of 9,216 carry 24.4% to 29.7%. **Established** for this pair. On the earlier studies' measure the same neurons do not stand out |

## Not yet shown

- **That the skill result is general.** The [fourth study](gpt2-imdb-skill-swap.md) is one
  pair of models, one fine-tune and one skill. MediPhi is no more accurate than its base on
  the questions used, so the first study measures behaviour, not ability.
- **That the first study's pattern is general.** It holds on its pair and
  [did not repeat on a second pair](gpt2-imdb-head-swap.md). Why the two differ is open.
- **Why two measures point to different parts.** In the fourth study the embedding with the
  output head brings 57.2% of the way to the fine-tune's own continuations and 9.8% of its
  gain on real text.
- **A model rebuilt from sorted parts.** Save and reload is checked; rebuilding is not.

<!-- GENERATED from studies/_pages/index.md by scripts/build_site_figures.py. Edit that file. -->
