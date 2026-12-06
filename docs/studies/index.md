# Studies

Each study is a set of weight edits run through the [surgery harness](../guides/surgery.md)
on public models and public benchmarks. The figures and numbers on these pages are generated
from the result data in the repository's `studies/` folder.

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
| [Where a fine-tune's change sits](phi35-mediphi-head-swap.md) | Phi-3.5-mini-instruct, MediPhi | 84 | The 256 most-changed heads close 41.6% of the gap to the fine-tune; random sets of 256 close 14.4% to 31.8%. **Established** |
| [A result the controls took away](gemma-270m-layer9-swaps.md) | gemma-3-270m, gemma-3-270m-it | 5 swaps, 24 to 40 shams each | Three swaps look significant against the baseline. None stands out from its controls on both question sets |

## Not yet shown

- **That a part carries a skill.** MediPhi is no more accurate than its base on the questions
  used, so the first study measures behaviour, not ability. This needs a fine-tune that is
  measurably better than its base at something.
- **That the pattern holds on a second pair of models.** One pair so far.
- **A model rebuilt from sorted parts.** Save and reload is checked; rebuilding is not.
