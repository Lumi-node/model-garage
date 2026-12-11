# Research Papers

Three draft papers from the exploratory work behind Model Garage. **None has been peer-reviewed or submitted.** The compiled PDFs and their figures are kept here as a record. The PDFs themselves have not been revised: where a PDF and the notes below disagree, the notes are right. A December 2026 review of the underlying experiments found that most of the reported results are not yet established; the notes under each paper say what stands.

## Papers

### Blades: Compositional Capability Enhancement Through Hidden State Injection

**[PDF](blades/Blades_Compositional_Capability_Enhancement_Young2026.pdf)**

Hidden state injection between specialized models. **Status: not established.** The experiments used randomly initialised connectors, single sampled runs and small keyword-scored test sets, with no sham control. The reported +14.2% did not hold on replication, and the layer rule rests on one run.

*Model Garage modules used: `extract`, `inject`, `snapshot`, `core.hooks`*

---

### Learned Routers Don't Learn: Expert Miscalibration in MoE Models

**[PDF](moe-miscalibration/Learned_Routers_Dont_Learn_MoE_Miscalibration_Young2026.pdf)**

Per-layer expert isolation reveals that learned MoE routers show **Spearman rho = 0.069** between routing probability and expert quality. **482/896** expert-layer-domain combinations show statistically significant specialization (BH FDR, alpha=0.05), yet routing probability does not track it. v4.0 experiment with 5x more data, per-layer confidence intervals, and random baselines. **Status:** one model, two runs; the near-zero correlation appears in both, the per-domain best expert does not reproduce, and the draft PDF still reports the smaller first run.

*Model Garage modules used: `analyze`, `core.hooks`, `registry`*

---

### Sparse Pathways: Domain-Aware Neuron Routing for Efficient Inference

**[PDF](sparse-pathways/Sparse_Pathways_Domain_Aware_Neuron_Routing_Young2026.pdf)**

Descriptive statistics on domain-specific FFN neuron activation. **Status: the efficiency result is withdrawn.** The benchmark's sparsity mask was never applied to the model, so the reported quality retention and the 2-4x estimate are not supported.

*Model Garage modules used: `analyze`, `snapshot`, `core.hooks`*

---

## Citation

If you use these findings or Model Garage in your research, please cite:

```bibtex
@software{model_garage,
  title = {Model Garage: Component-Level Neural Network Surgery},
  author = {Model Garage Contributors},
  year = {2026},
  url = {https://github.com/Lumi-node/model-garage},
  license = {Apache-2.0}
}
```
