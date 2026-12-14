# Blades: Compositional Capability Enhancement

This draft paper asked whether a hidden state taken from one model can be injected into another model to add a capability. It has not been peer-reviewed, and its results are not established.

## What the draft claimed

The draft proposed a "blade": a hidden-state modification extracted from a specialist model and injected into a generalist model at a chosen layer. From the January 2026 experiments it reported:

- a gain of +14.2% on a medical reasoning task;
- a "layer N-4 rule" for the best injection layer;
- that learned gating beats direct injection (+8.9%);
- that vision to text transfer is incompatible, and that dimension mismatch loses information;
- that blades from one domain add up and blades from different domains interfere;
- that router bias gives selective expert activation in a mixture-of-experts model.

## What stands

Nothing about transfer. No blade effect has been measured with a baseline, a sham control and more than one seed.

The tools used for the experiments, `extract`, `inject`, `snapshot` and `core.hooks`, work as code. That says nothing about whether the transfers help.

## Why it does not stand

- **No blade was trained.** Every connector, gate and projection in the experiments was a randomly initialised module. The results describe random connectors, so they say nothing about trained ones. That applies to the negative results too, such as "vision to text is incompatible".
- **The +14.2% did not hold on replication.** In the first run the baseline scored 31 of 56 and the injected model 39 of 56. In a second run the baseline scored 36 of 56 and the injected model 38 of 56. The untouched baseline moved by 5 hits between runs, more than the effect in the second run. The second run's gain is 2 hits of 56, which is +3.6%.
- **Small, single, sampled runs.** Each condition ran once with sampled decoding. The test sets were small (about 8 questions) and scored by keyword match.
- **No sham control.** Nothing showed that the injected content, rather than any perturbation at that layer, caused a change.
- **The layer rule rests on one run.** The reported peak at layer 28 was 14 of 20 against 12 of 20 at layers 20, 24 and 26, with no baseline arm. In a separate run with a baseline, both layer 24 and layer 28 scored below baseline.
- **The "same architecture" premise was wrong.** The two models share a hidden size but differ in vocabulary size and head count.
- **The +8.9% for gating, the same-domain synergy numbers and the router-bias selectivity figure** come from the same kind of small single runs. The router-bias figure is a ratio of raw counts (15 to 9) after a bias was added by hand.

Source for these points: the lab's internal December 2026 review of the experiments (sections 3 and 4 and its appendix). That review is not part of this repository.

The January working hypotheses are kept in [`research/BLADE_PRINCIPLES.md`](https://github.com/Lumi-node/model-garage/blob/main/research/BLADE_PRINCIPLES.md) as a record, not as guidance.

## Status of the files

The paper PDF is kept as a record. It has not been revised, and where it disagrees with this page, this page is right.

[Blades: Compositional Capability Enhancement Through Hidden State Injection (PDF)](https://github.com/Lumi-node/model-garage/raw/main/research/papers/blades/Blades_Compositional_Capability_Enhancement_Young2026.pdf)

For injection code that is tested, see [Injection](../guides/injection.md).

## Model Garage modules used

- `extract`: component extraction from source models
- `inject`: hidden state injection into target models
- `snapshot`: capturing hidden states
- `core.hooks`: forward pass interception
