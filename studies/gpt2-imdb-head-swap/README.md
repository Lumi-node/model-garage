# The same test on a second pair

The scripts and the result data behind
[this study page](https://lumi-node.github.io/model-garage/studies/gpt2-imdb-head-swap/).

**Donor** [`lvwerra/gpt2-imdb`](https://huggingface.co/lvwerra/gpt2-imdb): GPT-2 after one
epoch of language modelling on film reviews. **Target** `gpt2`, its base. 12 layers of 12
heads. Nothing is trained, and everything it needs is public.

| File | What it is |
|---|---|
| `prep_items.py` | Builds the 750 items from three public datasets, at pinned revisions |
| `exp_g01_head_swap.py` | Runs the 81 swaps on each of two measures through the surgery harness |
| `analyze.py` | Reads the result files and writes `analysis.json` |
| `data/analysis.json` | The output of `analyze.py` for the run reported on the site |

## Run it

```bash
pip install model-garage==0.2.0 datasets
python prep_items.py                        # data/review_items.json
python exp_g01_head_swap.py --trial         # 9 swaps on each measure, to test the run
python exp_g01_head_swap.py                 # 81 swaps on each measure
python analyze.py --out data/analysis.json
```

The run reported on the site took 6 minutes on one GPU (`--device cuda`, float32). The CPU
is the default and is slower: the trial took 7 minutes on six threads of one desktop CPU,
and the whole run 47 minutes on eight threads of another. Every finished swap is written to
`results/` at once, so an interrupted run continues where it stopped.

The whole run has been repeated this way from a clean clone, with the package from PyPI, on
a CPU. The items came out with the published hash and all 162 results were valid. Set
against `data/analysis.json`, every count, p-value and verdict was the same, and every
other number agreed to within 0.00003. This repeats the calculation, not the experiment:
the models and the items are the same ones. Version 0.2.1 of the package gave the same
numbers as 0.2.0.

`prep_items.py` should report the item hash in `data/analysis.json` (`items.sha256`). The
item file holds token ids and row numbers, and is not in the repository: the reviews belong
to their datasets.

## The plan, fixed before the run

**Items.** 750 review openings, 250 from each of three datasets, taken in a seeded random
order with no look at any model. A review is kept if it has at least 40 GPT-2 tokens. Its
first 24 tokens are the prompt and its next 16 are its real continuation.

| Source | Dataset and split | Relation to the fine-tune |
|---|---|---|
| `imdb` | `stanfordnlp/imdb`, test | **Seen.** The model card says it was trained on the 50,000-review IMDB set, which is this dataset's train and test splits together |
| `rotten_tomatoes` | `cornell-movie-review-data/rotten_tomatoes`, train | Film reviews it did not train on |
| `yelp` | `Yelp/yelp_review_full`, test | Reviews of businesses, not films |

**Two measures.**

| Measure | An item's score | Role |
|---|---|---|
| `behaviour` | Mean log-probability the edited model gives to the fine-tune's own greedy continuation of the prompt (24 tokens, recorded once) | Primary: the measure of the first study |
| `text` | Mean log-probability the edited model gives to the review's real next 16 tokens | Secondary: is the fine-tune better at reviews, and which parts carry that? |

**Arms.** The first study's arms at the same fractions of the heads (12.5%, 25%, 50%).

| Arm | Parts copied from the fine-tune | Shams |
|---|---|---|
| `full` | Every weight | none: positive control, must reproduce the fine-tune's own scores |
| `layers_all`, `ends` | All 12 layers; embedding, output head and final norm | none |
| `attn_all` | All 144 heads | 3 noise |
| `mlp_all` | All 12 MLP blocks | none |
| `attn_L0` … `attn_L11` | The 12 heads of one layer | the other 11 layers |
| `rand_k18_*`, `rand_k36_*`, `rand_k72_*` | Random sets of 18, 36, 72 heads, 20 draws each | none: they are the reference |
| `top_k18`, `top_k36`, `top_k72` | The heads the fine-tune changed most, by relative weight change | the 20 random sets of the same size; 4 noise for 36 |
| `bottom_k36` | The 36 heads it changed least | the 20 random sets of 36 |

The head ranking comes from the weights alone. No arm is chosen by looking at scores.

**What counts as the result holding.** The first study's rule, unchanged, applied to
`top_k36` on `behaviour`: the run is valid, the effect has the same sign in all three
sources, and in every source the swap is beyond all of its 24 shams (p ≤ 0.05; with 24 shams
the smallest possible p is 0.04). Anything less is reported as not repeated, with the
numbers.

- A single layer cannot stand out here: with 11 other layers as shams the smallest p is
  0.083.
- GPT-2's output head is its input embedding, so `ends` swaps them together. Its table of
  position embeddings is in no arm but `full`.

## What came out

The rule failed: the result of the first study did not repeat in this pair. The study page
has the numbers. One difference from the plan: the run used a GPU for speed.

## Licences

GPT-2 is MIT-licensed. The model card of `lvwerra/gpt2-imdb` states no licence, so nothing
derived from its weights is distributed here: the scripts download it from the Hub and the
data file holds scores only.
