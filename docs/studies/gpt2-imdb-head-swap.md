# The same test on a second pair

**GPT-2 and its fine-tune gpt2-imdb. 81 swaps on each of two measures, 750 review openings,
three sources.**

The [first study](phi35-mediphi-head-swap.md) found that the quarter of the heads a
fine-tune changed most carries more of the fine-tune than a random quarter does. That was one
pair of models. This study runs the same test on a second pair, with the rule for "it holds"
written down before the run.

**It did not hold.**

--8<-- "overrides/partials/figures/fig_two_pairs.html"

--8<-- "overrides/partials/tables/two_pairs.md"

## The rule, fixed before the run

The first study's rule, unchanged, applied to the 36 heads gpt2-imdb changed most:

1. the run is valid;
2. the effect has the same sign in all three sources of items;
3. in every source the swap is beyond all 24 of its shams (20 random sets of 36 heads and 4
   random changes of the same size). With 24 shams the smallest possible p is 0.04.

The run is valid and the sign agrees. The third condition fails in every source:
p = 0.28, 0.36 and 0.20.

## The measure

The base model gives gpt2-imdb's own continuations of a review opening a mean
log-probability of −1.773 per token. gpt2-imdb gives them −1.491. An edit's **share** is how
much of that gap of 0.282 it closes: the untouched base is 0%, and the base with every weight
swapped is 100%. It is the measure of the first study.

## The most-changed heads are not special here

--8<-- "overrides/partials/tables/gpt2_head_sets.md"

- **The 36 most-changed heads** close 5.5% of the gap. Five of the 20 random sets of 36 heads
  close at least as much.
- The same at half the size and at twice the size: 10 of 20 random sets reach as far as
  the 18 most-changed heads, and 6 of 20 as far as the 72 most-changed.
- Four random changes of the same size at the same 36 heads moved the score by −1.4% to
  +1.4% of the gap. So copying these heads does more than disturbing them does. It does no
  more than copying other heads does.

--8<-- "overrides/partials/figures/fig_heads_grid.html"

## The heads carry little of this fine-tune

--8<-- "overrides/partials/figures/fig_part_shares.html"

--8<-- "overrides/partials/tables/gpt2_parts.md"

All 144 heads together close 7.6% of the gap. In the first pair all the heads closed 71.2%.
Here the change sits in the MLP blocks and in the ends of the model: the embedding, which
in GPT-2 is also the output head, and the final norm. With so little carried by the heads
at all, there is little for particular heads to carry.

--8<-- "overrides/partials/figures/fig_layers_gpt2.html"

## Where the fine-tune is better, and where it is worse

The second measure is the log-probability of each review's real next 16 tokens. It asks
what the first pair could not: is the fine-tune better at something, and which parts carry
that? The numbers are changes in nats per token; positive is better.

--8<-- "overrides/partials/tables/gpt2_text.md"

- **The fine-tune is better at film reviews**, including the Rotten Tomatoes reviews it did
  not train on, **and worse at Yelp reviews**, which are not about films.
- **The MLP blocks carry most of the gain** on film reviews.
- **The ends carry the loss.** The embedding and final norm, copied alone, cost more on
  Yelp than the whole fine-tune does; the rest of the fine-tune wins part of that back.
- The 36 most-changed heads do not stand out on this measure either (p = 0.60 against the
  same 24 shams).

The first three points have a baseline and three sources but no sham control. They describe
this fine-tune; they are not tested claims about parts.

## What this does not show

- **Why the two pairs differ.** They differ in size, in architecture, in how the fine-tune
  was made, in the kind of prompt and in the size of the gap. Nothing here separates those.
- **That the first result is wrong.** It holds on its pair, in each of three sources of
  questions. What it is not, on this evidence, is a general property of fine-tunes.

## Checks

All 162 results are valid: the identity edit over the whole model is exact, the edited
weights equal gpt2-imdb's, the edited modules ran during scoring, no other weight changed,
and the model was restored after each edit. Swapping every weight reproduces gpt2-imdb's own
scores with a difference of 0 on both measures. The model with the 36 most-changed heads
swapped was saved and reloaded with identical weights.

## Items

250 review openings each from IMDB (test split), Rotten Tomatoes (train) and Yelp (test), at
pinned dataset revisions, taken in a seeded random order with no look at any model. A review
is kept if it has at least 40 tokens: the first 24 are the prompt. gpt2-imdb was trained on
the IMDB reviews, so that source is one it has seen. Its continuation was empty for 2 of
the 750 openings, which leaves 748 on the first measure.

## Run it

The scripts are in the repository, in `studies/gpt2-imdb-head-swap/`: one builds the
items, one runs the swaps, one writes the numbers. The run reported here took 6 minutes on
one GPU.

## Data

`studies/gpt2-imdb-head-swap/data/analysis.json` in the repository.

<!-- GENERATED from studies/_pages/gpt2-imdb-head-swap.md by scripts/build_site_figures.py. Edit that file. -->
