# Sparse Pathways: Domain-Aware Neuron Routing

This draft paper looked at which feed-forward neurons activate for which domain, and proposed skipping neurons to save compute. It has not been peer-reviewed. Its efficiency result is withdrawn.

## What the draft claimed

- About 50% of late-layer neurons show domain specialization.
- A correlation of r = 0.999 between model scale and degree of specialization.
- That skipping domain-negative neurons would cut compute by 2-4x, skipping 50-75% of feed-forward work while maintaining accuracy.
- That negative selection (removing neurons that hurt a domain) beats positive selection.
- A report of "70% sparsity with 0% quality loss".

## What stands

Only the activation statistics, as descriptions. They record which neurons were active for which prompts. They come from 5 to 8 prompts per domain, so they are small samples. The scale correlation and the "50% in late layers" figure have not been re-measured, and they are not evidence about speed or quality.

## Why it does not stand

- **The sparsity mask was never applied to the model.** The v1 benchmark passed `sparsity` as a parameter and never changed the model. Every sparsity level ran the same dense model. This is why its tables show identical accuracy at 0%, 30%, 50% and 70% sparsity (0.565 on TriviaQA at every level).
- So "70% sparsity, 0% loss", "maintained accuracy", "skip 50-75%" and "2-4x compute reduction" are not supported by any measurement.
- The claim that negative selection beats positive selection has no supporting measurement on this page's sources.
- Later work on this question consists of pilots only. No mask has been applied, verified by reading it back from the model, and re-scored.

Source: the lab's internal December 2026 review (section 3) and the paper's own correction note. Neither is part of this repository.

## Status of the files

The paper PDF is kept as a record. It has not been revised, and where it disagrees with this page, this page is right.

[Sparse Pathways: Domain-Aware Neuron Routing for Efficient Inference (PDF)](https://github.com/Lumi-node/model-garage/raw/main/research/papers/sparse-pathways/Sparse_Pathways_Domain_Aware_Neuron_Routing_Young2026.pdf)

## Model Garage modules used

- `analyze`: per-neuron activation measurement across domains
- `snapshot`: hidden state capture at feed-forward granularity
- `core.hooks`: neuron-level interception during forward passes
