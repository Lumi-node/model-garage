<!-- fixed numbers:
24; 16; 40 = the prompt, the real text scored and the shortest review kept, in tokens, set before the run
2002 = the Usenet reviews were posted before that year
0%; 100% = the two ends of the share scale, by definition
95% = the level of every interval
2; 3 = the numbers of the rules
-->
# Which parts carry a skill

**GPT-2 and its fine-tune gpt2-imdb. {{ d.s4.n_swaps }} swaps on each of two measures, {{ d.s4.n_items }} review
openings, five sources.**

The earlier studies measured how far a swap moves a base model towards its fine-tune's own
answers. That is behaviour, not ability. This study uses a pair where the fine-tune is
measurably better at something: gpt2-imdb predicts the text of film reviews better than
GPT-2 does, including reviews it did not train on. It asks which parts carry that gain,
with sham controls and with the rules for "it holds" written down before the run.

**Of the {{ d.s4.n_tests | word }} tests, {{ d.s4.n_hold | word }} hold.**

--8<-- "overrides/partials/figures/fig_skill_neurons.html"

- **The MLP blocks carry {{ d.s4.mlp_all }} of the gain and the heads {{ d.s4.attn_all }}.** Each is beyond all {{ d.s4.kind_shams }}
  random changes of the same size, in every source.
- **The quarter of the MLP neurons the fine-tune changed most carries {{ d.s4.top }} of the gain.**
  {{ d.s4.rand_n }} random quarters carry {{ d.s4.rand_min }} to {{ d.s4.rand_max }}. None reaches it in any source. The margin is
  small.
- **The embedding with the output head and final norm does not pass:** {{ d.s4.ends }}.
- **On the measure of the earlier studies the most-changed neurons do not stand out:**
  {{ d.s4.beh_top }} against {{ d.s4.beh_rand_min }} to {{ d.s4.beh_rand_max }}.

## The skill

An item is the opening of a review: 24 tokens. The score is the mean log-probability a
model gives to the review's real next 16 tokens, in nats per token. Higher is better. The
difference is the fine-tune's score minus the base's.

--8<-- "overrides/partials/tables/skill_sources.md"

The three sources in bold are film reviews the fine-tune did not train on: critics'
sentences from Rotten Tomatoes, reviews posted to a Usenet newsgroup before 2002, and
Amazon customer reviews that mention a film. The fine-tune is better in all three. IMDB is
what it trained on. Yelp reviews are about businesses, and there the fine-tune is worse.

A swap's **share** is its effect divided by the effect of swapping every weight, on the
same items: the untouched base is 0% and the fine-tune is 100%.

## The rules, fixed before the run

A source counts if it is one of the three and the fine-tune is measurably better in it: a
95% interval above zero and p ≤ {{ d.s4.threshold }}. All three count.

1. **A kind of part carries skill.** The run is valid, and in every source the effect is
   positive with its 95% interval above zero and beyond all {{ d.s4.kind_shams }} of its shams: random changes
   of the same size to the same weights. Three tests: the MLP blocks, the heads, and the
   embedding with the output head and final norm.
2. **The most-changed neurons carry more of the skill than random neurons.** The run is
   valid, and in every source the swap of the {{ d.s4.k }} most-changed neurons is positive and
   beyond all {{ d.s4.rule2_shams }} of its shams: {{ d.s4.rand_n }} random sets of {{ d.s4.k }} neurons and {{ d.s4.noise_n }} random changes of the
   same size.
3. **The same on the earlier studies' measure.** The swap has the same sign in all five
   sources and is beyond all {{ d.s4.rule2_shams }} shams in each.

"Beyond its shams" means no sham moved the score by as much, in either direction. With {{ d.s4.kind_shams }}
shams the smallest possible p is {{ d.s4.kind_min_p }}, and with {{ d.s4.rule2_shams }} it is {{ d.s4.rule2_min_p }}.

## Each kind of part

--8<-- "overrides/partials/tables/skill_kinds.md"

--8<-- "overrides/partials/tables/skill_kinds_test.md"

Effects are in nats per token, in the order Rotten Tomatoes, Usenet, Amazon.

- **The MLP blocks and the heads pass.** A random change of the same size moves the score
  by less than {{ d.s4.kind_sham_bound }}. The swaps move it by {{ d.s4.kind_effect_min }} to {{ d.s4.kind_effect_max }}.
- **The ends do not.** Their swap has an interval above zero in {{ d.s4.ends_above_zero_n | word }} source of {{ d.s4.n_sources | word }}. A
  random change of the same size to the output head and final norm costs {{ d.s4.ends_sham_cost_min }} to {{ d.s4.ends_sham_cost_max }} nats
  per token, far more than the swap moves the score, so the swap is not beyond its shams.
- The three kinds are three tests, with no correction. Each p is the smallest its {{ d.s4.kind_shams }} shams
  allow.

## The neurons the fine-tune changed most

A neuron is its input weights, its input bias and its output weights. GPT-2 has {{ d.s4.n_neurons }} of
them. They are ranked by how much the fine-tune changed their weights, from the weights
alone. No set is chosen by looking at scores.

--8<-- "overrides/partials/tables/skill_neuron_sets.md"

- **The most-changed quarter carries more than any random quarter**, in each of the three
  sources. So does the most-changed eighth.
- **It is not which layers they sit in.** Random sets with the same number of neurons in
  each layer carry {{ d.s4.matched_min }} to {{ d.s4.matched_max }}, and none reaches the most-changed set in any source.
- **The least-changed quarter carries less than every random quarter.**
- At half the neurons the most-changed set is inside the range of the random sets.
- **The gain is spread widely.** Even the least-changed quarter carries {{ d.s4.bottom }}. Shares do
  not add up: all the neurons together carry {{ d.s4.nall }}, and a random quarter carries more than
  a quarter of that.

One MLP block at a time, the share of the gain is {{ d.s4.layer_min }} to {{ d.s4.layer_max }}.

--8<-- "overrides/partials/figures/fig_skill_layers.html"

## The same neurons on the earlier measure

The earlier studies scored a swap by the log-probability of the fine-tune's own
continuations. On that measure the result is different.

--8<-- "overrides/partials/tables/skill_neuron_sets_behaviour.md"

{{ d.s4.beh_as_far | Word }} of the {{ d.s4.rand_n }} random quarters reach as far as the most-changed quarter, and {{ d.s4.beh_matched_as_far | word }} of the
{{ d.s4.matched_n }} sets matched by layer. Rule 3 does not hold. In the
[second-pair study](gpt2-imdb-head-swap.md) the most-changed heads did not stand out on
this measure either.

## The two measures disagree about where the fine-tune sits

--8<-- "overrides/partials/figures/fig_skill_kinds.html"

Copied alone, the embedding with the output head and final norm brings {{ d.s4.beh_ends }} of the way to
the fine-tune's own continuations and {{ d.s4.ends }} of its gain on real text. The heads bring {{ d.s4.beh_attn_all }}
of the first and {{ d.s4.attn_all }} of the second. A measure built from a fine-tune's own output and a
measure of how well it predicts real text point to different parts. Why is open.

## The controls

--8<-- "overrides/partials/tables/skill_controls.md"

Shares of the full swap's effect in each control source. On IMDB, which the fine-tune
trained on, the picture is that of the three unseen sources. On Yelp the full swap is a
loss, so a share there is a share of the loss: the ends alone cost more than the whole
fine-tune does, and the most-changed neurons carry almost none of it.

## What this does not show

- **That the skill sits only in these parts.** A random quarter of the neurons carries a
  quarter of the gain too. The most-changed quarter carries {{ d.s4.margin_points | word }} points more than the
  best random quarter.
- **That it holds for other models or skills.** This is one pair, one fine-tune of one
  epoch, and one skill.
- **Three independent tests of rule 2.** The three sources score the same {{ d.s4.rand_n }} random sets.
  They are three measurements of items, not three draws of sets.
- **Why the measures disagree.**

## Checks

All {{ d.s4.n_results }} results are valid: the identity edit over the whole model is exact, the edited
weights equal gpt2-imdb's, the edited modules ran during scoring, no other weight changed,
and the model was restored after each edit. Swapping every weight reproduces gpt2-imdb's own
scores with a difference of {{ d.s4.full_swap_diff }} on both measures. The model with the {{ d.s4.k }} most-changed
neurons swapped was saved and reloaded with identical weights.

After the run, the opening of every item was searched for in all {{ d.s4.imdb_searched }} reviews of the
IMDB dataset. None of the {{ d.s4.unseen_searched }} openings from the three unseen sources is there. All {{ d.s4.imdb_found }}
from IMDB are, which shows the search works.

## Items

{{ d.s4.per_skill }} review openings each from Rotten Tomatoes, the Usenet reviews and Amazon, and {{ d.s4.per_control }} each
from IMDB and Yelp, at pinned dataset revisions, taken in a seeded random order with no
look at any model. A review is kept if it has at least 40 tokens: the first 24 are the
prompt. No item of the second-pair study is reused. The fine-tune's continuation was empty
for {{ d.s4.n_empty }} of the {{ d.s4.n_items }} openings, which leaves {{ d.s4.n_items_behaviour }} on the second measure.

## Run it

The scripts are in the repository, in `studies/gpt2-imdb-skill-swap/`: one builds the
items, one runs the swaps, one applies the rules and writes the numbers. The run reported
here took about {{ d.s4.hours | word }} hours on a desktop CPU, {{ d.s4.threads | word }} threads for each measure.

## Data

`studies/gpt2-imdb-skill-swap/data/analysis.json` in the repository.
