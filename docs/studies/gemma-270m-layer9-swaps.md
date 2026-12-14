# A result the controls took away

**gemma-3-270m and its instruction-tuned version. Five swaps at layer 9, 1,140 questions, two sources.**

Five parts of gemma-3-270m-it were copied into gemma-3-270m at one layer: an attention head,
the attention layer, the MLP block, the whole layer, and the output head. Each swap was scored
on 570 ARC-Easy questions and 570 HellaSwag questions, and compared with 24 to 40 sham edits.

## One swap, two answers

--8<-- "overrides/partials/figures/fig_sham_cloud.html"

Copying the MLP block lowers the ARC-Easy score by 0.052 (95% CI 0.032 to 0.072). Against the
untouched model that is p = 0.0001.

The same kind of edit made at 17 other layers, and 8 random changes of the same size at
layer 9, move the score by −0.131 to +0.057. Against those 25 controls the swap has p = 0.38.
A comparison with the baseline alone would have reported a finding here.

## All five swaps

| Part swapped | ARC-Easy effect | p against baseline | p against shams | HellaSwag effect | p against shams |
|---|---|---|---|---|---|
| Attention layer | +0.013 | 0.050 | 0.50 | 0.000 | 0.92 |
| MLP block | −0.052 | 0.0001 | 0.38 | −0.007 | 0.58 |
| Whole layer | −0.032 | 0.008 | 0.69 | −0.004 | 0.77 |
| One attention head | −0.004 | 0.27 | 0.52 | +0.001 | 0.48 |
| Output head | −0.406 | 0.0001 | 0.049 | −0.104 | 0.073 |

Three of the five look significant against the baseline. None stands out from its controls on
both question sets, so none is marked established.

## The output head, and why the number of shams matters

With 8 random changes as controls, the output-head swap was worse than all 8 on both question
sets. With 40 it is at the edge of their range on ARC-Easy (p = 0.049) and inside it on
HellaSwag (p = 0.073). Eight controls cannot give a p-value below 0.11; a result that depends
on a small number of controls is not yet a result.

## Limits

One layer, one pair of models. In this model four query heads share one key/value head, so a
single head owns only its query rows and output columns; the result file records that.

## Data

`studies/gemma-270m-layer9-swaps/data/summary.json` in the repository.

<!-- GENERATED from studies/_pages/gemma-270m-layer9-swaps.md by scripts/build_site_figures.py. Edit that file. -->
