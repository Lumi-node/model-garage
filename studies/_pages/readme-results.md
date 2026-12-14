<!-- fixed numbers:
256; 36 = sizes of the head sets, set before each run
-->
{{ d.n_studies | Word }} studies on public models and public data. The full write-ups, with every number
and the data behind each figure, are on the [studies pages](https://lumi-node.github.io/model-garage/studies/).

### Where a fine-tune's change sits

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/head-sets-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/head-sets-light.svg" alt="Share of the gap to the fine-tune closed by sets of 256 heads: most-changed {{ d.s1.top256 }}, {{ d.s1.rand256_n | word }} random sets {{ d.s1.rand256_min }} to {{ d.s1.rand256_max }}, least-changed {{ d.s1.bottom256 }}" width="720">
  </picture>
</p>

Copying parts of MediPhi into its base, Phi-3.5-mini, shows how much of the fine-tune comes
with each part ({{ d.s1.n_edits }} edits, {{ d.s1.n_items }} medical questions from three sources).

- **The 256 heads the fine-tune changed most close {{ d.s1.top256 }} of the gap** to the fine-tune's own
  answers. {{ d.s1.rand256_n | Word }} random sets of 256 heads close {{ d.s1.rand256_min }} to {{ d.s1.rand256_max }}, and the 256 least-changed
  heads close {{ d.s1.bottom256 }}. This holds in each of the three question sources (p = {{ d.s1.top256_p }} each).
- All {{ d.s1.n_heads }} heads close {{ d.s1.attn_all }} and all {{ d.s1.n_layers }} MLP blocks close {{ d.s1.mlp_all }}: the two overlap.
- **Not shown:** that any head carries a skill. MediPhi is no more accurate than its base on
  these questions ({{ d.s1.acc_donor }} against {{ d.s1.acc_base }}), so the measure is behaviour, not ability.

### A result the controls took away

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/sham-cloud-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/sham-cloud-light.svg" alt="The effect of one MLP swap, {{ d.s2.mlp_effect | spoken }}, sits inside the range of {{ d.s2.mlp_n_shams }} sham edits, {{ d.s2.sham_min | spoken }} to {{ d.s2.sham_max | spoken }}" width="720">
  </picture>
</p>

Copying the layer-{{ d.s2.layer }} MLP block of gemma-3-270m-it into gemma-3-270m changes the ARC-Easy score
by {{ d.s2.mlp_effect }}. Against the untouched model that is p = {{ d.s2.mlp_p_base }}. Against {{ d.s2.mlp_n_shams }} sham edits it is
p = {{ d.s2.mlp_p_shams }}: a random edit of the same size does as much. Of {{ d.s2.n_parts | word }} parts swapped at that layer,
{{ d.s2.n_look_significant | word }} look significant against the baseline alone, and none stands out from its controls on
both question sets.

### The same test on a second pair

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/two-pairs-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/two-pairs-light.svg" alt="In Phi-3.5-mini the 256 most-changed heads close {{ d.s1.top256 }} of the gap, beyond all {{ d.s1.rand256_n | word }} random sets at {{ d.s1.rand256_min }} to {{ d.s1.rand256_max }}. In GPT-2 the 36 most-changed heads close {{ d.s3.top36 }}, inside the {{ d.s3.rand36_n | word }} random sets at {{ d.s3.rand36_min | spoken }} to {{ d.s3.rand36_max }}" width="720">
  </picture>
</p>

The first study's test, run on GPT-2 and its fine-tune gpt2-imdb ({{ d.s3.n_swaps }} swaps on each of two
measures, {{ d.s3.n_items }} review openings from three sources). The rule for "it holds" was written down
before the run.

- **It did not hold.** The 36 heads the fine-tune changed most close {{ d.s3.top36 }} of the gap. {{ d.s3.rand36_n | Word }}
  random sets of 36 heads close {{ d.s3.rand36_min }} to {{ d.s3.rand36_max }}, and {{ d.s3.rand36_as_far | word }} of them reach as far
  (p = {{ d.s3.top36_p_sources_and }} in the three sources).
- In this pair the heads carry little of the fine-tune at all: all {{ d.s3.n_heads }} close {{ d.s3.attn_all }}, the MLP
  blocks {{ d.s3.mlp_all }}, and the embedding with the final norm {{ d.s3.ends }}.
- **Not shown:** why the two pairs differ. The first result holds on its pair; on this
  evidence it is not a general property of fine-tunes.
- The scripts are in [`studies/gpt2-imdb-head-swap/`](https://github.com/Lumi-node/model-garage/tree/main/studies/gpt2-imdb-head-swap), so the
  study can be run again.

### Which parts carry a skill

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/skill-neurons-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/model-garage/main/docs/assets/figures/skill-neurons-light.svg" alt="Scored on real review text, the {{ d.s4.k }} most-changed neurons carry {{ d.s4.top }} of the fine-tune's gain, beyond all {{ d.s4.rand_n }} random sets at {{ d.s4.rand_min }} to {{ d.s4.rand_max }}. Scored on the fine-tune's own continuations they carry {{ d.s4.beh_top }}, inside the {{ d.s4.rand_n }} random sets at {{ d.s4.beh_rand_min }} to {{ d.s4.beh_rand_max }}" width="720">
  </picture>
</p>

gpt2-imdb predicts the text of film reviews better than GPT-2 does, including reviews it did
not train on. Copying its parts into GPT-2 shows which parts carry that gain ({{ d.s4.n_swaps }} swaps on
each of two measures, {{ d.s4.n_items }} review openings, three sources of unseen film reviews and two
controls). The rules for "it holds" were written down before the run.

- **The MLP blocks carry {{ d.s4.mlp_all }} of the gain and the heads {{ d.s4.attn_all }}.** Each is beyond all {{ d.s4.kind_shams }}
  random changes of the same size, in every source (p = {{ d.s4.kind_p }}).
- **The quarter of the MLP neurons the fine-tune changed most carries {{ d.s4.top }}.** {{ d.s4.rand_n }} random
  quarters carry {{ d.s4.rand_min }} to {{ d.s4.rand_max }}, and none reaches it in any source (p = {{ d.s4.top_p }}). The margin
  is small.
- The embedding with the output head and final norm does not pass its rule ({{ d.s4.ends }}).
- **Not shown:** that the skill sits only in these parts, or that this holds beyond one pair
  and one skill. Scored on the fine-tune's own continuations, the measure of the earlier
  studies, the same neurons do not stand out ({{ d.s4.beh_top }} against {{ d.s4.beh_rand_min }} to {{ d.s4.beh_rand_max }}).
- The scripts are in [`studies/gpt2-imdb-skill-swap/`](https://github.com/Lumi-node/model-garage/tree/main/studies/gpt2-imdb-skill-swap), so the
  study can be run again.
