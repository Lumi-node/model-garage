# Activation Analysis

Capture the hidden state at any layer and read its statistics. These tools are tested on
GPT-2 and DistilGPT-2.

## Hook-Based Capture

The low-level API uses hooks to intercept the forward pass:

```python
import torch
from model_garage.core.hooks import HookManager
from model_garage.core.loader import quick_load
from model_garage.core.tensor import TensorUtils

model, tokenizer, info = quick_load("gpt2")
input_ids = tokenizer("The meaning of life is", return_tensors="pt").input_ids
input_ids = input_ids.to(next(model.parameters()).device)

with HookManager(model) as hooks:
    hooks.register_capture_hook("transformer.h.6", hook_name="layer_6")
    with torch.no_grad():
        model(input_ids)

    data = hooks.get_captured("layer_6")
    stats = TensorUtils.stats(data["output"])
    print(f"Mean: {stats['mean']:.4f}")
    print(f"Std:  {stats['std']:.4f}")
    print(f"Sparsity: {stats['sparsity']:.2%}")
```

## Snapshot Capture

The high-level API captures multiple layers at once with computed statistics:

```python
from model_garage.snapshot.capture import SnapshotCapture

capture = SnapshotCapture(model)
snapshots = capture.run(
    input_ids,
    layers=["transformer.h.0", "transformer.h.6", "transformer.h.11"]
)

for name, snap in snapshots.items():
    print(f"{name}:")
    print(f"  Mean activation: {snap.mean_activation:.4f}")
    print(f"  Sparsity: {snap.sparsity:.2%}")
```

## Tensor Utilities

`TensorUtils` provides common analysis operations:

```python
from model_garage.core.tensor import TensorUtils

hidden_a = snapshots["transformer.h.6"].hidden_states
hidden_b = snapshots["transformer.h.11"].hidden_states

# Statistics of one tensor: shape, dtype, device, mean, std, min, max, sparsity
stats = TensorUtils.stats(hidden_a)

# Cosine similarity and distance between two hidden states
similarity = TensorUtils.cosine_similarity(hidden_a, hidden_b)
distance = TensorUtils.l2_distance(hidden_a, hidden_b)
```

## Layer-by-Layer Analysis

Capture every layer:

```python
all_layers = [f"transformer.h.{i}" for i in range(model.config.n_layer)]

capture = SnapshotCapture(model)
snapshots = capture.run(input_ids, layers=all_layers)

for name, snap in snapshots.items():
    layer_num = int(name.split(".")[-1])
    print(f"  Layer {layer_num:2d}: mean {snap.mean_activation:+.4f}, std {snap.std_activation:.4f}")
```

## CLI

```bash
# Mean, standard deviation and sparsity of every layer's output for a prompt
garage analyze gpt2 --prompt "The meaning of life is"
```

## Next Steps

- [Extract](extraction.md) a component from a layer
- [Inject](injection.md) a change and capture what it does
- [Surgery harness](surgery.md): edit the weights and measure the result with controls
