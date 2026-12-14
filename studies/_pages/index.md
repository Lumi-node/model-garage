<!-- fixed numbers:
256; 36 = sizes of the head sets, set before each run
-->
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
| [Where a fine-tune's change sits](phi35-mediphi-head-swap.md) | Phi-3.5-mini-instruct, MediPhi | {{ d.s1.n_edits }} | The 256 most-changed heads close {{ d.s1.top256 }} of the gap to the fine-tune; random sets of 256 close {{ d.s1.rand256_min }} to {{ d.s1.rand256_max }}. **Established** for this pair |
| [A result the controls took away](gemma-270m-layer9-swaps.md) | gemma-3-270m, gemma-3-270m-it | {{ d.s2.n_parts }} swaps, {{ d.s2.sham_range }} shams each | {{ d.s2.n_look_significant | Word }} swaps look significant against the baseline. {{ d.s2.n_stand_out_text }} from its controls on both question sets |
| [The same test on a second pair](gpt2-imdb-head-swap.md) | GPT-2, gpt2-imdb | {{ d.s3.n_swaps }} swaps on each of two measures | **The first study's result did not repeat.** The 36 most-changed heads close {{ d.s3.top36 }} of the gap; random sets of 36 close {{ d.s3.rand36_min }} to {{ d.s3.rand36_max }}, and {{ d.s3.rand36_as_far }} of {{ d.s3.rand36_n }} reach as far |

## Not yet shown

- **That a part carries a skill.** MediPhi is no more accurate than its base on the questions
  used, so the first study measures behaviour, not ability. gpt2-imdb is better than its base
  at film reviews, and the third study reports which parts carry that, without sham
  controls: a description, not a tested claim.
- **That the first study's pattern is general.** It holds on its pair and
  [did not repeat on a second pair](gpt2-imdb-head-swap.md). Why the two differ is open.
- **A model rebuilt from sorted parts.** Save and reload is checked; rebuilding is not.
