# Which parts carry a skill

The scripts and the result data behind
[this study page](https://lumi-node.github.io/model-garage/studies/gpt2-imdb-skill-swap/).

**Donor** [`lvwerra/gpt2-imdb`](https://huggingface.co/lvwerra/gpt2-imdb): GPT-2 after one
epoch of language modelling on IMDB film reviews. **Target** `gpt2`, its base. 12 layers,
each with 12 heads and an MLP block of 3,072 neurons. Nothing is trained, and everything it
needs is public.

The skill is predicting the text of film reviews the fine-tune did not train on. The
[second-pair study](../gpt2-imdb-head-swap/) saw that the fine-tune was better at this and
that its MLP blocks seemed to carry the gain, without sham controls. This study tests it
with controls, on new items from three sources.

| File | What it is |
|---|---|
| `prep_items.py` | Builds the 1,600 items from five public datasets, at pinned revisions |
| `exp_k01_skill_swap.py` | Runs the 118 swaps on each of two measures through the surgery harness |
| `analyze.py` | Reads the result files, applies the rules below and writes `analysis.json` |
| `data/analysis.json` | The output of `analyze.py` for the run reported on the site |
| `check_unseen.py` | Searches the IMDB dataset for the opening of every item: the test that the three skill sources are text the fine-tune did not train on. Added after the run |
| `data/check_unseen.json` | Its output for the items of the run reported on the site |

## Run it

```bash
pip install model-garage==0.2.1 datasets
python prep_items.py                              # data/review_items.json
python exp_k01_skill_swap.py --trial --max-items 12
python exp_k01_skill_swap.py --measure text       # 118 swaps and 76 noise shams
python exp_k01_skill_swap.py --measure behaviour  # 118 swaps and 4 noise shams
python analyze.py --out data/analysis.json
python check_unseen.py                            # data/check_unseen.json
```

Float32 on a CPU. The script reads back both models' weights identifiers before anything
else and stops if they are not the pinned ones. Every finished swap is written to
`results/` at once, so an interrupted run continues where it stopped.

The run reported on the site took about two hours on a desktop CPU, ten threads for each
measure, the two measures side by side. That machine could not install anything that night,
so it ran on the torch 2.9.1 and transformers 5.5.0 it already had; the versions are in
`data/analysis.json`.

`prep_items.py` should report the item hash in `data/analysis.json` (`items.sha256`). The
item file holds token ids and row numbers, and is not in the repository: the reviews belong
to their datasets.

## The plan, fixed before the run

**Items.** 1,600 review openings from five public sources, taken in a seeded random order
with no look at any model. A review is kept if it has at least 40 GPT-2 tokens. Its first
24 tokens are the prompt and its next 16 are its real continuation. No item of the
second-pair study is reused: that study's selection is rebuilt, checked against its
published hash and left out.

| Source | Items | Dataset and split | Role |
|---|---|---|---|
| `rotten_tomatoes` | 400 | `cornell-movie-review-data/rotten_tomatoes`, train | **Skill.** Critics' sentences from rottentomatoes.com. Not in the fine-tune's training data |
| `usenet` | 400 | `eraser-benchmark/movie_rationales`, train | **Skill.** Whole reviews posted to `rec.arts.movies.reviews` before 2002. Not in its training data |
| `amazon_film` | 400 | `fancyzhx/amazon_polarity`, test | **Skill.** Amazon customer reviews whose title or text has the word movie or film. Not all are reviews of a film |
| `imdb` | 200 | `stanfordnlp/imdb`, test | Control: the fine-tune trained on these |
| `yelp` | 200 | `Yelp/yelp_review_full`, test | Control: reviews of businesses, where the fine-tune was worse |

**Two measures.**

| Measure | An item's score | Role |
|---|---|---|
| `text` | Mean log-probability the edited model gives to the review's real next 16 tokens | Primary: the skill |
| `behaviour` | Mean log-probability the edited model gives to the fine-tune's own greedy continuation of the prompt (24 tokens, recorded once) | Secondary: the measure of the two head-swap studies |

An arm's share is its effect divided by the full swap's effect on the same items.

**Arms.** A neuron is the part the harness defines: its input weights, its input bias and
its output weights. GPT-2 has 12 × 3,072 = 36,864 of them. Neurons are ranked by relative
weight change between the two models, from the weights alone. No arm is chosen by looking
at scores.

| Arm | Parts copied from the fine-tune | Shams |
|---|---|---|
| `full` | Every weight | none: positive control, must reproduce the fine-tune's own scores |
| `mlp_all` | All 12 MLP blocks | 24 noise (`text`) |
| `attn_all` | All 144 heads | 24 noise (`text`) |
| `ends` | Embedding, output head (the same table in GPT-2) and final norm | 24 noise (`text`) |
| `layers_all`, `nall` | All 12 layers; all 36,864 neurons (the MLP blocks without their output biases) | none |
| `mlp_L0` … `mlp_L11` | One MLP block | the other 11 blocks |
| `nrand_k{K}_{j}` | Random sets of K neurons, K = 4,608, 9,216, 18,432 (12.5%, 25%, 50%), 24 draws each | none: they are the reference |
| `ntop_k{K}` | The K neurons the fine-tune changed most | the 24 random sets of the same size; 4 noise for 9,216 |
| `nbottom_k9216` | The 9,216 neurons it changed least | the 24 random sets of 9,216 |
| `nmatch_k9216_{j}` | 24 random sets with as many neurons in each layer as `ntop_k9216` | none: a second reference for `ntop_k9216` |

A noise sham changes the same weights by the same amount in a random direction.

**The rules.** A source is a *rule source* if it is one of the three skill sources and rule
0 holds in it. At least two rule sources are needed, or no claim about skill is made.
"Beyond its shams" is the harness's comparison: no sham moved the score by as much, in
either direction.

- **Rule 0, the skill exists.** In the source, the full swap's effect on `text` has a 95%
  interval above zero and a paired permutation p of 0.05 or less.
- **Rule 1, a kind of part carries skill** (`mlp_all`, `attn_all`, `ends`, each on its
  own). The run is valid. In every rule source the effect on `text` is positive with its
  95% interval above zero, and beyond all 24 of its noise shams (p ≤ 0.05; the smallest
  possible is 0.04).
- **Rule 2, the most-changed neurons carry more of the skill than random neurons**
  (`ntop_k9216` on `text`). The run is valid. In every rule source the effect is positive
  and beyond all 28 of its shams: the 24 random sets of 9,216 neurons and 4 noise shams
  (p ≤ 0.05; the smallest possible is 0.034).
- **Rule 3, secondary: the head-swap studies' rule on their measure** (`ntop_k9216` on
  `behaviour`). The run is valid, the effect has the same sign in all five sources, and in
  every source it is beyond all 28 shams.

Anything less is reported as not shown, with the numbers. The three kinds of rule 1 are
three tests and no correction is applied; each is reported with its own numbers.

**Reported, not tested.** The share each arm reaches, by source. The layer profile (with 11
other layers as shams the smallest possible p is 0.083, so no layer can stand out). The
other two sizes and the least-changed set. `ntop_k9216` against the 24 layer-matched sets:
whether a result of rule 2 or 3 survives matching by layer. The two control sources.
Shares of different arms need not add up.

**What a pass would mean.** Copying that part moves the base's score on unseen film reviews
towards the fine-tune's, by more than a same-size random change (rule 1) or by more than
the same number of random neurons (rule 2), in every source where the fine-tune is better.
It would not mean the skill sits only there.

**Before the plan was fixed.** A trial for the plumbing ran on 60 of the items (the first
12 of each source) with 12 of the arms and 5 noise shams. On those 60 items `ntop_k9216`
reached 37%, against 26% and 30% for two random sets and 32% and 34% for two matched sets.
The arms, sizes, sources and rules were chosen before the trial and were not changed after
it.

**A fault the trial found.** In GPT-2 the output head is the input embedding, so `ends`
names one table twice. In version 0.2.1 a noise sham built from it drew noise twice for
that table, the second draw overwrote the first, and the harness marked the run invalid.
The noise shams of `ends` are therefore built from the output head and final norm alone:
the same weights and the same size of change.

## What came out

All 238 results are valid. The fine-tune is better in all three skill sources, so all
three are rule sources.

| Rule | Verdict |
|---|---|
| 1, MLP blocks | **Holds** |
| 1, heads | **Holds** |
| 1, embedding with output head and final norm | Does not hold |
| 2, most-changed neurons on real text | **Holds**, by a small margin |
| 3, most-changed neurons on the fine-tune's own continuations | Does not hold |

The study page has the numbers. Two changes after the plan, neither to a rule: the analysis
asked for a positive effect in rule 3 where the rule asks for one sign, and was corrected
before any result existed; and a search of the IMDB dataset for every item's opening was
added after the run (none of the 1,200 openings of the skill sources is there).

## Licences

GPT-2 is MIT-licensed. The model card of `lvwerra/gpt2-imdb` states no licence, so nothing
derived from its weights is distributed here: the scripts download it from the Hub and the
data file holds scores only.
