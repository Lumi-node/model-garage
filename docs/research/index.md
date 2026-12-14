# Research

Model Garage grew out of three exploratory research lines. The write-ups below are drafts. **None has been peer-reviewed**, and the December 2026 review of the underlying experiments found that most of the reported results are not established. Each page says what the draft claimed, what stands and why the rest does not.

## Papers

<div class="grid cards" markdown>

-   **Blades: Compositional Capability Enhancement Through Hidden State Injection**

    ---

    Hidden state injection between specialized models. Not established: the January 2026 experiments used randomly initialised connectors, single sampled runs and no sham control, and the +14.2% gain did not hold on replication.

    *Modules used:* `extract`, `inject`, `snapshot`, `core.hooks`

    [:octicons-arrow-right-24: Full summary](blades.md) | [:material-file-pdf-box: PDF](https://github.com/Lumi-node/model-garage/raw/main/research/papers/blades/Blades_Compositional_Capability_Enhancement_Young2026.pdf)

-   **Learned Routers Don't Learn: Expert Miscalibration in MoE Models**

    ---

    Routing probability and expert quality are nearly uncorrelated on one model (Phi-mini-MoE). The PDF reports rho = -0.017 and 207 of 896 combinations significant (10 items per domain). A rerun with 50 items per domain gave rho = 0.069 and 482 of 896, and the paper was not updated. The per-domain best experts did not reproduce.

    *Modules used:* `analyze`, `core.hooks`, `registry`

    [:octicons-arrow-right-24: Full summary](moe-routing.md) | [:material-file-pdf-box: PDF](https://github.com/Lumi-node/model-garage/raw/main/research/papers/moe-miscalibration/Learned_Routers_Dont_Learn_MoE_Miscalibration_Young2026.pdf)

-   **Sparse Pathways: Domain-Aware Neuron Routing for Efficient Inference**

    ---

    Descriptive statistics on domain-specific FFN neuron activation. The efficiency result is withdrawn: the benchmark's sparsity mask was never applied to the model, so no sparsity, quality or speed result stands.

    *Modules used:* `analyze`, `snapshot`, `core.hooks`

    [:octicons-arrow-right-24: Full summary](sparse-pathways.md) | [:material-file-pdf-box: PDF](https://github.com/Lumi-node/model-garage/raw/main/research/papers/sparse-pathways/Sparse_Pathways_Domain_Aware_Neuron_Routing_Young2026.pdf)

</div>

## Citation

If you use these findings or Model Garage in your research:

```bibtex
@software{model_garage,
  title = {Model Garage: Component-Level Neural Network Surgery},
  author = {Model Garage Contributors},
  year = {2026},
  url = {https://github.com/Lumi-node/model-garage},
  license = {Apache-2.0}
}
```

## Files from this work

Kept in the repository as a record. None has been evaluated.

- **[Extracted component](https://github.com/Lumi-node/model-garage/tree/main/research/extracted-components)**: the attention module of GPT-2 layer 6, as weights
- **[Sparse autoencoder weights](https://github.com/Lumi-node/model-garage/tree/main/research/pretrained-blades)**: five autoencoders on GPT-2 hidden states
- **[Blade principles](blades.md)**: the January 2026 working hypotheses, withdrawn as findings
