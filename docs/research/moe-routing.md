# Learned Routers Don't Learn: MoE Miscalibration

This draft paper measured whether a mixture-of-experts router sends tokens to the experts that do best. It has not been peer-reviewed. It covers one model, Phi-mini-MoE, and its one stable finding is a near-zero correlation.

## What the draft claimed

- A near-zero Spearman correlation between routing probability and expert quality.
- That a large share of expert, layer and domain combinations show specialization.
- A named best expert for each domain.
- That one expert (E2) takes more routing than the others in every domain.
- That current routers are suboptimal and that quality-aware routing could give large gains.

## What stands

On Phi-mini-MoE, routing probability and expert quality are not correlated in a useful way. This appeared in two runs. In the rerun the 95% interval spans zero in all four domains. It is a statement about one model. Other mixture-of-experts models have not been tested.

## Which number comes from which run

| | First run (10 items per domain) | Rerun (50 items per domain) |
|---|---|---|
| Spearman rho, routing probability against expert quality | -0.017 | 0.069 |
| Combinations significant after BH FDR correction (alpha 0.05) | 207 of 896 | 482 of 896 |

The PDF in this repository reports the first run (rho = -0.017, 207 of 896). The rerun used five times as many items per domain and added a random-routing baseline. The paper was not updated to it. The repository's research README quotes the rerun's numbers (0.069 and 482 of 896).

No data file for the n=50 numbers is in this repository. They come from the lab's internal records.

## Why most of it does not stand

- **One model.** Nothing here says whether other routers behave this way.
- **The named best experts did not reproduce.** The rerun names different best experts for math and science, and those winners are not significant after correction. Do not cite any specific expert.
- **The significant count moved** from 207 to 482 of 896 between runs, so it depends strongly on the number of items.
- **Reading "miscalibrated" as "badly designed" is untested.** A near-zero correlation in isolation does not show that routing quality could be improved. No experiment here tests a replacement router on downstream quality.
- **Neither run can be repeated today.** The model's forward pass is broken under the lab's current software environment, and no pinned environment has been set up for it.

## Status of the files

The paper PDF is kept as a record. It has not been revised, and where it disagrees with this page, this page is right.

[Learned Routers Don't Learn: Expert Miscalibration in MoE Models (PDF)](https://github.com/Lumi-node/model-garage/raw/main/research/papers/moe-miscalibration/Learned_Routers_Dont_Learn_MoE_Miscalibration_Young2026.pdf)

## Model Garage modules used

- `analyze`: activation analysis and expert performance measurement
- `core.hooks`: layer-level interception for expert isolation
- `registry`: model decomposition and expert enumeration
