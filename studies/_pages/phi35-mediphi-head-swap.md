<!-- fixed numbers:
128; 256; 512 = sizes of the head sets, set before the run
95% = the level of every interval
0%; 100% = the two ends of the share scale, by definition
250 = questions taken from each source, set before the run
2023; 2025 = years of the papers cited
-->
# Where a fine-tune's change sits

**Phi-3.5-mini-instruct and its fine-tune MediPhi. {{ d.s1.n_edits }} edits, {{ d.s1.n_items }} questions, three sources.**

When a fine-tune's attention heads are copied into its base model, how much of the fine-tune
comes with them? Is it carried by particular heads, or spread over all of them?

The two models have the same layout: {{ d.s1.n_layers }} layers of {{ d.s1.heads_per_layer }} heads, each head with its own keys and
values. All {{ d.s1.n_heads }} heads differ between them, by {{ d.s1.head_change_min }} to {{ d.s1.head_change_max }} of their weights. Nothing is
trained.

## The measure

The base model gives MediPhi's own answers a mean log-probability of {{ d.s1.base_mean }} per token.
MediPhi gives them {{ d.s1.donor_mean }}. An edit's **share** is how much of that gap of {{ d.s1.gap }} it closes:
the untouched base is 0%, and the base with every weight swapped is 100%.

This is a measure of behaviour, not of skill. See [what this does not show](#what-this-does-not-show).

## Heads are not interchangeable

--8<-- "overrides/partials/figures/fig_head_sets.html"

| Heads copied from MediPhi | Share of the gap | Random sets of the same size |
|---|---|---|
| 128 most changed | {{ d.s1.k128.top }} | {{ d.s1.k128.rand_min }} to {{ d.s1.k128.rand_max }} ({{ d.s1.k128.rand_n }} sets) |
| **256 most changed** | **{{ d.s1.top256 }}** (95% CI {{ d.s1.top256_lo }} to {{ d.s1.top256_hi }}) | {{ d.s1.rand256_min }} to {{ d.s1.rand256_max }} ({{ d.s1.rand256_n }} sets) |
| 512 most changed | {{ d.s1.k512.top }} | {{ d.s1.k512.rand_min }} to {{ d.s1.k512.rand_max }} ({{ d.s1.k512.rand_n }} sets) |
| 256 least changed | {{ d.s1.bottom256 }} | the same {{ d.s1.rand256_n }} sets |

- **The 256 most-changed heads** close more of the gap than every one of the {{ d.s1.rand256_n }} random sets
  and every one of {{ d.s1.noise256_n }} random changes of the same size, in each of the three question sources
  (p = {{ d.s1.top256_p }} each, the smallest that {{ d.s1.controls256_n }} controls allow). This is the result marked established.
- **The 256 least-changed heads** close less than every random set.
- At 128 heads the most-changed set also beats all {{ d.s1.k128.rand_n }} random sets in every source, but {{ d.s1.k128.rand_n }}
  controls cannot give p below {{ d.s1.k128.p }}. At 512 heads one random set matches it.
- The ranking comes from the weights alone. No head was chosen by looking at a score.

## Where in the model

--8<-- "overrides/partials/figures/fig_layers.html"

Layers {{ d.s1.layers_carry }} carry it: the interval of each is above zero. Layers
{{ d.s1.layers_flat }} are each within {{ d.s1.flat_points }} points of zero, with an interval that
includes it. Only layer {{ d.s1.standout_layer }} stands out from the other {{ d.s1.other_layers }} layers when the three
sources are pooled
(p = {{ d.s1.standout_p }}); by source that is p = {{ d.s1.standout_p_sources }}, so it does not hold in all three.

## Heads and MLP blocks overlap

| Parts copied from MediPhi | Share of the gap | 95% CI |
|---|---|---|
| Every weight | 100% | by construction |
| All {{ d.s1.n_layers }} layers | {{ d.s1.layers_all }} | {{ d.s1.ci.layers_all.lo }} to {{ d.s1.ci.layers_all.hi }} |
| All {{ d.s1.n_heads }} heads | {{ d.s1.attn_all }} | {{ d.s1.ci.attn_all.lo }} to {{ d.s1.ci.attn_all.hi }} |
| All {{ d.s1.n_layers }} MLP blocks | {{ d.s1.mlp_all }} | {{ d.s1.ci.mlp_all.lo }} to {{ d.s1.ci.mlp_all.hi }} |
| Embedding, output head, final norm | {{ d.s1.ends }} | {{ d.s1.ci.ends.lo }} to {{ d.s1.ci.ends.hi }} |

Heads alone and MLP blocks alone each get about {{ d.s1.about_heads_mlp }} of the way. Together with the ends they
sum to {{ d.s1.sum_parts }} of a gap that all layers close to {{ d.s1.layers_all }}: the two halves of the fine-tune push the
model's answers the same way. {{ d.s1.noise_attn_n | Word }} random changes of the same size to all heads moved the
score by {{ d.s1.noise_attn_effect }} each, against {{ d.s1.attn_all_effect }} for the swap, so it is the content of the change that
matters and not its size.

## What this does not show

- **That any head carries a skill.** Asked for the answer letter on the same {{ d.s1.n_items }} questions,
  the base scores {{ d.s1.acc_base }} and MediPhi {{ d.s1.acc_donor }} ({{ d.s1.mcq_gained }} questions gained, {{ d.s1.mcq_lost }} lost). MediPhi is not more
  accurate than its base here, so there is no skill for a swap to carry.
- **That the pattern is general.** This is one pair of models and one kind of prompt. The
  same test on a second pair, GPT-2 and gpt2-imdb, [did not show it](gpt2-imdb-head-swap.md):
  there the most-changed quarter of the heads does no more than a random quarter.

## Checks

Every one of the {{ d.s1.n_edits }} edits is valid: the identity edit is exact, the edited weights equal
MediPhi's, the edited modules ran during scoring, no other weight changed, and the model was
restored after each edit. Swapping every weight reproduces MediPhi's own scores with a
difference of {{ d.s1.full_swap_diff }}. One edited model was saved and reloaded with identical weights.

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
