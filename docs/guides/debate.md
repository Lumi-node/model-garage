# Self-Debate

An experimental hook: the hidden state at one layer is split into two perturbed copies, which
are merged again. It is here to experiment with and has no measured benefit. It is tested on
GPT-2 and DistilGPT-2.

## Basic Usage

```python
import torch
from model_garage.core.loader import quick_load
from model_garage.inject.debate import SelfDebate

model, tokenizer, _ = quick_load("gpt2")
input_ids = tokenizer("Artificial intelligence will", return_tensors="pt").input_ids

debate = SelfDebate(
    model,
    layer_idx=6,
    divergence_method="dropout",
    divergence_strength=0.15
)

with debate:
    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=30,
            do_sample=True,
            temperature=0.8
        )
    info = debate.get_debate_info()

print(tokenizer.decode(output[0], skip_special_tokens=True))
```

## How It Works

```mermaid
graph LR
    A[Hidden State] --> B[Perspective A]
    A --> C[Perspective B]
    B --> D[Divergence]
    C --> E[Divergence]
    D --> F[Reconciliation]
    E --> F
    F --> G[Merged output]
```

1. **Split** — The hidden state at the injection layer is duplicated
2. **Diverge** — Each copy is perturbed differently (dropout, noise, scaling)
3. **Process** — Both perspectives pass through the rest of the layer
4. **Reconcile** — The two outputs are merged by a gate, an average or fixed weights

## Divergence Methods

| Method | Description | Best For |
|--------|-------------|----------|
| `dropout` | Random dropout with different masks | General exploration |
| `noise` | Gaussian noise injection | Robustness testing |
| `scaling` | Different scale factors per perspective | Amplitude analysis |

## Reconciliation Methods

| Method | Description |
|--------|-------------|
| `gated` | A sigmoid gate computed from both copies mixes them element by element. Its weights start at random values and the package does not train them |
| `average` | The mean of the perspectives |
| `weighted` | A fixed weighted combination |

No method has a measured advantage. The earlier comparison between them used untrained gates
and single sampled runs.

## Inspecting Debate Results

```python
info = debate.get_debate_info()
for round_info in info:
    print(f"Cosine similarity: {round_info['cosine_similarity']:.4f}")
```

The cosine similarity between the two copies says how far apart the perturbation pushed
them: 1.0 means they are identical.

## Configuration

```python
debate = SelfDebate(
    model,
    layer_idx=6,                    # Which layer to split at
    divergence_method="dropout",     # How to create diversity
    divergence_strength=0.15,        # How much divergence
    reconciliation_method="gated",   # How to merge perspectives
)
```

!!! tip "Layer Selection"
    Which layer works best is an open question. The earlier "N-4 rule" from the
    [Blades research](../research/blades.md) rests on a single run and is not established.
    Try several layers and compare against a baseline.

## Next Steps

- Read the [Blades research page](../research/blades.md) for the injection experiments and their current status
- [Analyze](analysis.md) how debate affects hidden state statistics
- [Extract](extraction.md) the debate layer for use in other models
