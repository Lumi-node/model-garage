# Which parts carry a skill

**GPT-2 and its fine-tune gpt2-imdb. 118 swaps on each of two measures, 1,600 review
openings, five sources.**

The earlier studies measured how far a swap moves a base model towards its fine-tune's own
answers. That is behaviour, not ability. This study uses a pair where the fine-tune is
measurably better at something: gpt2-imdb predicts the text of film reviews better than
GPT-2 does, including reviews it did not train on. It asks which parts carry that gain,
with sham controls and with the rules for "it holds" written down before the run.

**Of the five tests, three hold.**

--8<-- "overrides/partials/figures/fig_skill_neurons.html"

- **The MLP blocks carry 65.0% of the gain and the heads 28.4%.** Each is beyond all 24
  random changes of the same size, in every source.
- **The quarter of the MLP neurons the fine-tune changed most carries 32.9% of the gain.**
  24 random quarters carry 24.4% to 29.7%. None reaches it in any source. The margin is
  small.
- **The embedding with the output head and final norm does not pass:** 9.8%.
- **On the measure of the earlier studies the most-changed neurons do not stand out:**
  25.5% against 14.3% to 28.7%.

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
95% interval above zero and p ≤ 0.05. All three count.

1. **A kind of part carries skill.** The run is valid, and in every source the effect is
   positive with its 95% interval above zero and beyond all 24 of its shams: random changes
   of the same size to the same weights. Three tests: the MLP blocks, the heads, and the
   embedding with the output head and final norm.
2. **The most-changed neurons carry more of the skill than random neurons.** The run is
   valid, and in every source the swap of the 9,216 most-changed neurons is positive and
   beyond all 28 of its shams: 24 random sets of 9,216 neurons and 4 random changes of the
   same size.
3. **The same on the earlier studies' measure.** The swap has the same sign in all five
   sources and is beyond all 28 shams in each.

"Beyond its shams" means no sham moved the score by as much, in either direction. With 24
shams the smallest possible p is 0.04, and with 28 it is 0.034.

## Each kind of part

--8<-- "overrides/partials/tables/skill_kinds.md"

--8<-- "overrides/partials/tables/skill_kinds_test.md"

Effects are in nats per token, in the order Rotten Tomatoes, Usenet, Amazon.

- **The MLP blocks and the heads pass.** A random change of the same size moves the score
  by less than 0.01. The swaps move it by 0.04 to 0.15.
- **The ends do not.** Their swap has an interval above zero in one source of three. A
  random change of the same size to the output head and final norm costs 0.67 to 1.08 nats
  per token, far more than the swap moves the score, so the swap is not beyond its shams.
- The three kinds are three tests, with no correction. Each p is the smallest its 24 shams
  allow.

## The neurons the fine-tune changed most

A neuron is its input weights, its input bias and its output weights. GPT-2 has 36,864 of
them. They are ranked by how much the fine-tune changed their weights, from the weights
alone. No set is chosen by looking at scores.

--8<-- "overrides/partials/tables/skill_neuron_sets.md"

- **The most-changed quarter carries more than any random quarter**, in each of the three
  sources. So does the most-changed eighth.
- **It is not which layers they sit in.** Random sets with the same number of neurons in
  each layer carry 25.3% to 30.7%, and none reaches the most-changed set in any source.
- **The least-changed quarter carries less than every random quarter.**
- At half the neurons the most-changed set is inside the range of the random sets.
- **The gain is spread widely.** Even the least-changed quarter carries 23.5%. Shares do
  not add up: all the neurons together carry 65.1%, and a random quarter carries more than
  a quarter of that.

One MLP block at a time, the share of the gain is 5.3% to 13.1%.

--8<-- "overrides/partials/figures/fig_skill_layers.html"

## The same neurons on the earlier measure

The earlier studies scored a swap by the log-probability of the fine-tune's own
continuations. On that measure the result is different.

--8<-- "overrides/partials/tables/skill_neuron_sets_behaviour.md"

Four of the 24 random quarters reach as far as the most-changed quarter, and eight of the
24 sets matched by layer. Rule 3 does not hold. In the
[second-pair study](gpt2-imdb-head-swap.md) the most-changed heads did not stand out on
this measure either.

## The two measures disagree about where the fine-tune sits

--8<-- "overrides/partials/figures/fig_skill_kinds.html"

Copied alone, the embedding with the output head and final norm brings 57.2% of the way to
the fine-tune's own continuations and 9.8% of its gain on real text. The heads bring 4.8%
of the first and 28.4% of the second. A measure built from a fine-tune's own output and a
measure of how well it predicts real text point to different parts. Why is open.

## The controls

--8<-- "overrides/partials/tables/skill_controls.md"

Shares of the full swap's effect in each control source. On IMDB, which the fine-tune
trained on, the picture is that of the three unseen sources. On Yelp the full swap is a
loss, so a share there is a share of the loss: the ends alone cost more than the whole
fine-tune does, and the most-changed neurons carry almost none of it.

## What this does not show

- **That the skill sits only in these parts.** A random quarter of the neurons carries a
  quarter of the gain too. The most-changed quarter carries three points more than the
  best random quarter.
- **That it holds for other models or skills.** This is one pair, one fine-tune of one
  epoch, and one skill.
- **Three independent tests of rule 2.** The three sources score the same 24 random sets.
  They are three measurements of items, not three draws of sets.
- **Why the measures disagree.**

## Checks

All 238 results are valid: the identity edit over the whole model is exact, the edited
weights equal gpt2-imdb's, the edited modules ran during scoring, no other weight changed,
and the model was restored after each edit. Swapping every weight reproduces gpt2-imdb's own
scores with a difference of 0 on both measures. The model with the 9,216 most-changed
neurons swapped was saved and reloaded with identical weights.

After the run, the opening of every item was searched for in all 100,000 reviews of the
IMDB dataset. None of the 1,200 openings from the three unseen sources is there. All 200
from IMDB are, which shows the search works.

## Items

400 review openings each from Rotten Tomatoes, the Usenet reviews and Amazon, and 200 each
from IMDB and Yelp, at pinned dataset revisions, taken in a seeded random order with no
look at any model. A review is kept if it has at least 40 tokens: the first 24 are the
prompt. No item of the second-pair study is reused. The fine-tune's continuation was empty
for 6 of the 1,600 openings, which leaves 1,594 on the second measure.

## Run it

The scripts are in the repository, in `studies/gpt2-imdb-skill-swap/`: one builds the
items, one runs the swaps, one applies the rules and writes the numbers. The run reported
here took about two hours on a desktop CPU, ten threads for each measure.

## Data

`studies/gpt2-imdb-skill-swap/data/analysis.json` in the repository.

<!-- GENERATED from studies/_pages/gpt2-imdb-skill-swap.md by scripts/build_site_figures.py. Edit that file. -->
