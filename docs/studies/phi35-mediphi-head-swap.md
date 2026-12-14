# Where a fine-tune's change sits

**Phi-3.5-mini-instruct and its fine-tune MediPhi. 84 edits, 750 questions, three sources.**

When a fine-tune's attention heads are copied into its base model, how much of the fine-tune
comes with them? Is it carried by particular heads, or spread over all of them?

The two models have the same layout: 32 layers of 32 heads, each head with its own keys and
values. All 1,024 heads differ between them, by 0.8% to 3.3% of their weights. Nothing is
trained.

## The measure

The base model gives MediPhi's own answers a mean log-probability of −0.215 per token.
MediPhi gives them −0.172. An edit's **share** is how much of that gap of 0.043 it closes:
the untouched base is 0%, and the base with every weight swapped is 100%.

This is a measure of behaviour, not of skill. See [what this does not show](#what-this-does-not-show).

## Heads are not interchangeable

--8<-- "overrides/partials/figures/fig_head_sets.html"

| Heads copied from MediPhi | Share of the gap | Random sets of the same size |
|---|---|---|
| 128 most changed | 20.8% | 2.8% to 18.9% (8 sets) |
| **256 most changed** | **41.6%** (95% CI 38.2% to 45.3%) | 14.4% to 31.8% (20 sets) |
| 512 most changed | 54.8% | 35.6% to 54.8% (8 sets) |
| 256 least changed | 2.2% | the same 20 sets |

- **The 256 most-changed heads** close more of the gap than every one of the 20 random sets
  and every one of 4 random changes of the same size, in each of the three question sources
  (p = 0.04 each, the smallest that 24 controls allow). This is the result marked established.
- **The 256 least-changed heads** close less than every random set.
- At 128 heads the most-changed set also beats all 8 random sets in every source, but 8
  controls cannot give p below 0.11. At 512 heads one random set matches it.
- The ranking comes from the weights alone. No head was chosen by looking at a score.

## Where in the model

--8<-- "overrides/partials/figures/fig_layers.html"

Layers 0, 1 and 6 to 20 carry it: the interval of each is above zero. Layers
2 to 5 and 21 to 31 are each within 2 points of zero, with an interval that
includes it. Only layer 12 stands out from the other 31 layers when the three
sources are pooled
(p = 0.03); by source that is p = 0.06, 0.84 and 0.03, so it does not hold in all three.

## Heads and MLP blocks overlap

| Parts copied from MediPhi | Share of the gap | 95% CI |
|---|---|---|
| Every weight | 100% | by construction |
| All 32 layers | 98.3% | 96.7% to 99.9% |
| All 1,024 heads | 71.2% | 66.5% to 75.7% |
| All 32 MLP blocks | 67.9% | 63.5% to 72.8% |
| Embedding, output head, final norm | 3.1% | 0.6% to 5.5% |

Heads alone and MLP blocks alone each get about 70% of the way. Together with the ends they
sum to 142% of a gap that all layers close to 98.3%: the two halves of the fine-tune push the
model's answers the same way. Three random changes of the same size to all heads moved the
score by −0.003 each, against +0.031 for the swap, so it is the content of the change that
matters and not its size.

## What this does not show

- **That any head carries a skill.** Asked for the answer letter on the same 750 questions,
  the base scores 54.8% and MediPhi 54.9% (29 questions gained, 28 lost). MediPhi is not more
  accurate than its base here, so there is no skill for a swap to carry.
- **That the pattern is general.** This is one pair of models and one kind of prompt. The
  same test on a second pair, GPT-2 and gpt2-imdb, [did not show it](gpt2-imdb-head-swap.md):
  there the most-changed quarter of the heads does no more than a random quarter.

## Checks

Every one of the 84 edits is valid: the identity edit is exact, the edited weights equal
MediPhi's, the edited modules ran during scoring, no other weight changed, and the model was
restored after each edit. Swapping every weight reproduces MediPhi's own scores with a
difference of 0. One edited model was saved and reloaded with identical weights.

## Questions

250 each from seven medical subjects of MMLU (test split), MedQA-USMLE (test) and MedMCQA
(validation). The plan, the list of edits and the prompt format were fixed before the run.

## Earlier work

Grafting part of a fine-tune's weights onto its base is not new. Panigrahi et al.,
[*Task-Specific Skill Localization in Fine-tuned Language Models*](https://arxiv.org/abs/2302.06600) (ICML 2023), found that
grafting a very small set of fine-tuned parameters onto the pre-trained model recovers most
of the fine-tuned performance. Nief et al., [*Dynamic Weight Grafting*](https://arxiv.org/abs/2506.20746) (2025), graft weight
subsets to find where fine-tuned knowledge sits. This study works at the level of whole
attention heads and compares every result with sham edits.

## Data

`studies/phi35-mediphi-head-swap/data/analysis.json` in the repository.

<!-- GENERATED from studies/_pages/phi35-mediphi-head-swap.md by scripts/build_site_figures.py. Edit that file. -->
