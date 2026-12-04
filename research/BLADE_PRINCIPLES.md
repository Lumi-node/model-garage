# Blade Principles (hypotheses, not yet established)

> **Status, December 2026: preliminary and not peer-reviewed**
> These results come from exploratory experiments run in January 2026. A later internal review found that the injection connectors and gates were randomly initialised rather than trained, each condition was run once with sampled decoding, the test sets were small (about 8 questions, scored by keyword match), and there was no sham control. The headline gain did not hold on replication. The numbers and "rules" on this page have not been reproduced. Read them as a record of what was tried, not as findings. Controlled re-runs are planned.

The seven statements below are the January 2026 working hypotheses.

## The 7 Rules of Capability Transfer

### 1. N-4 Layer Rule
Optimal injection point is at layer N-4 (87.5% depth).
- Layer 4 (early): 0% success rate
- Layer N-4 (late): 70% success rate (peak)
- Layer N+ (too late): Degraded performance

### 2. Same-Dimension Requirement
Source and target models must share the same hidden dimension for direct transfer.
Dimension mismatch causes information loss (e.g., 3072→640 = -8.2% accuracy).

### 3. Capability Gap Principle
Blade benefit is proportional to the capability gap between source and target:
`improvement ∝ (source_capability - target_capability)`

Injecting into a model that's already stronger causes degradation (-6.2%).

### 4. Gated > Identity
Learned gating mechanisms outperform direct injection by +8.9%.
Always use gated injection for production transfers.

### 5. Same-Domain Synergy
Multiple blades from the same domain synergize (+27.8%).
Cross-domain blades interfere (-27.8%).

### 6. MoE Router Control
Router bias (strength 5-10) enables domain-selective expert activation.
Achieves 1.67x selectivity improvement for targeted expert routing.

### 7. FFN Projection Works
High-dimensional FFN outputs (14336d) can be projected to lower dimensions (960d)
using magnitude-based truncation while maintaining functionality.

## Best Results

| Source | Target | Capability | Result | Method |
|--------|--------|------------|--------|--------|
| Phi-4-reasoning | MediPhi | Reasoning→Medical | **+14.2%** | Gated @ L28 |
| Layer sweep | MediPhi | Various | **70% @ L28** | N-4 rule |
| rho-math-7b | Phi-mini-MoE | Router control | **1.67x selectivity** | Directional bias |
