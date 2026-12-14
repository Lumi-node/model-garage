<!-- fixed numbers:
95% = the level of every interval
8 = the controls of the earlier output-head run, which is not in the data file
0.11 = 1/9, the smallest p that 8 controls allow
-->
# A result the controls took away

**gemma-3-270m and its instruction-tuned version. {{ d.s2.n_parts | Word }} swaps at layer {{ d.s2.layer }}, {{ d.s2.n_items_total }} questions, two sources.**

{{ d.s2.n_parts | Word }} parts of gemma-3-270m-it were copied into gemma-3-270m at one layer: an attention head,
the attention layer, the MLP block, the whole layer, and the output head. Each swap was scored
on {{ d.s2.n_items }} ARC-Easy questions and {{ d.s2.n_hellaswag }} HellaSwag questions, and compared with {{ d.s2.sham_range }} sham edits.

## One swap, two answers

--8<-- "overrides/partials/figures/fig_sham_cloud.html"

Copying the MLP block lowers the ARC-Easy score by {{ d.s2.mlp_drop }} (95% CI {{ d.s2.mlp_drop_lo }} to {{ d.s2.mlp_drop_hi }}). Against the
untouched model that is p = {{ d.s2.mlp_p_base }}.

The same kind of edit made at {{ d.s2.mlp_n_location }} other layers, and {{ d.s2.mlp_n_noise }} random changes of the same size at
layer {{ d.s2.layer }}, move the score by {{ d.s2.sham_min }} to {{ d.s2.sham_max }}. Against those {{ d.s2.mlp_n_shams }} controls the swap has p = {{ d.s2.mlp_p_shams }}.
A comparison with the baseline alone would have reported a finding here.

## All {{ d.s2.n_parts | word }} swaps

| Part swapped | ARC-Easy effect | p against baseline | p against shams | HellaSwag effect | p against shams |
|---|---|---|---|---|---|
| Attention layer | {{ d.s2.rows.attention_layer.arc_easy.effect }} | {{ d.s2.rows.attention_layer.arc_easy.p_base }} | {{ d.s2.rows.attention_layer.arc_easy.p_shams }} | {{ d.s2.rows.attention_layer.hellaswag.effect }} | {{ d.s2.rows.attention_layer.hellaswag.p_shams }} |
| MLP block | {{ d.s2.rows.mlp_block.arc_easy.effect }} | {{ d.s2.rows.mlp_block.arc_easy.p_base }} | {{ d.s2.rows.mlp_block.arc_easy.p_shams }} | {{ d.s2.rows.mlp_block.hellaswag.effect }} | {{ d.s2.rows.mlp_block.hellaswag.p_shams }} |
| Whole layer | {{ d.s2.rows.layer.arc_easy.effect }} | {{ d.s2.rows.layer.arc_easy.p_base }} | {{ d.s2.rows.layer.arc_easy.p_shams }} | {{ d.s2.rows.layer.hellaswag.effect }} | {{ d.s2.rows.layer.hellaswag.p_shams }} |
| One attention head | {{ d.s2.rows.attention_head.arc_easy.effect }} | {{ d.s2.rows.attention_head.arc_easy.p_base }} | {{ d.s2.rows.attention_head.arc_easy.p_shams }} | {{ d.s2.rows.attention_head.hellaswag.effect }} | {{ d.s2.rows.attention_head.hellaswag.p_shams }} |
| Output head | {{ d.s2.rows.output_head.arc_easy.effect }} | {{ d.s2.rows.output_head.arc_easy.p_base }} | {{ d.s2.rows.output_head.arc_easy.p_shams }} | {{ d.s2.rows.output_head.hellaswag.effect }} | {{ d.s2.rows.output_head.hellaswag.p_shams }} |

{{ d.s2.n_look_significant | Word }} of the {{ d.s2.n_parts | word }} look significant against the baseline. {{ d.s2.n_stand_out_text }} from its controls on
both question sets, so none is marked established.

## The output head, and why the number of shams matters

With 8 random changes as controls, the output-head swap was worse than all 8 on both question
sets. With {{ d.s2.rows.output_head.n_shams }} it is at the edge of their range on ARC-Easy (p = {{ d.s2.rows.output_head.arc_easy.p_shams }}) and inside it on
HellaSwag (p = {{ d.s2.rows.output_head.hellaswag.p_shams }}). Eight controls cannot give a p-value below 0.11; a result that depends
on a small number of controls is not yet a result.

## Limits

One layer, one pair of models. In this model four query heads share one key/value head, so a
single head owns only its query rows and output columns; the result file records that.

## Data

`studies/gemma-270m-layer9-swaps/data/summary.json` in the repository.
