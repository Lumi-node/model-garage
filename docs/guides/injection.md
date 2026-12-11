# Layer Injection

Insert processing between two layers at run time, without changing the weights. Injections
are context managers and are removed when the block exits. These tools are tested on GPT-2
and DistilGPT-2.

## Scaling Injection

Multiply activations by a constant factor:

```python
import torch
from model_garage.core.loader import quick_load
from model_garage.inject.layer import LayerInjector

model, tokenizer, info = quick_load("gpt2")
input_ids = tokenizer("The meaning of life is", return_tensors="pt").input_ids

# Scale activations at layer 6 by 90%
with LayerInjector(model) as injector:
    injector.inject_scaling("transformer.h.6", scale=0.9)
    with torch.no_grad():
        output = model.generate(input_ids, max_new_tokens=20)
print(tokenizer.decode(output[0]))
```

!!! tip "Auto-Cleanup"
    When the `with` block exits, all injections are removed and the model is restored to its original state.

## Custom Module Injection

Inject an arbitrary `nn.Module` between layers:

```python
import torch.nn as nn

class ActivationNoise(nn.Module):
    def __init__(self, std=0.01):
        super().__init__()
        self.std = std

    def forward(self, x):
        if self.training:
            return x + torch.randn_like(x) * self.std
        return x

with LayerInjector(model) as injector:
    injector.inject_custom_layer("transformer.h.6", ActivationNoise(std=0.02))
    output = model(input_ids)
```

## Self-debate

`SelfDebate` splits the hidden state at one layer into several perturbed copies and merges
them again. The [self-debate guide](debate.md) describes it.

```python
from model_garage.inject.debate import SelfDebate

with SelfDebate(model, layer_idx=6, reconciliation_method="gated"):
    output = model.generate(input_ids, max_new_tokens=50)
```

!!! warning "No measured benefit"
    The January 2026 experiments on hidden-state injection used untrained connectors, single
    sampled runs and no sham control, and their gains did not hold on replication. The
    [research page](../research/blades.md) has the record. Compare any injection against a
    baseline and against a random change of the same size.

## Multiple Injections

Stack multiple injections in a single context:

```python
with LayerInjector(model) as injector:
    injector.inject_scaling("transformer.h.4", scale=1.1)
    injector.inject_scaling("transformer.h.8", scale=0.85)
    injector.inject_custom_layer("transformer.h.6", ActivationNoise(std=0.02))
    output = model(input_ids)
```

## Next Steps

- [Analyze](analysis.md) what an injection does to the activations
- [Self-debate](debate.md): several perturbed copies of one hidden state
- [Surgery harness](surgery.md): edit the weights instead, with controls
