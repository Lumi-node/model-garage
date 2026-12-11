# Comparing Models

Register models and compare their parts by type and size. The comparison is of shapes only:
it says which parts could hold each other's weights, not what a swap would do. To swap a
part and measure the result, use the [surgery harness](surgery.md).

## Register Models

```python
from model_garage.core.loader import ModelLoader
from model_garage.registry.models import ModelRegistry

loader = ModelLoader()
registry = ModelRegistry()

# Register two models
model_a, _, _ = loader.load("gpt2")
spec_a = registry.register("gpt2", model_a)

model_b, _, _ = loader.load("distilgpt2")
spec_b = registry.register("distilgpt2", model_b)

print(f"gpt2: {spec_a.hidden_dim}d, {spec_a.num_layers}L, {len(spec_a.parts)} parts")
print(f"distilgpt2: {spec_b.hidden_dim}d, {spec_b.num_layers}L, {len(spec_b.parts)} parts")
```

## Compare Architectures

```python
comparison = registry.compare("gpt2", "distilgpt2")

print(f"Hidden dims: {comparison['hidden_dims']}")
print(f"Layers: {comparison['num_layers']}")
print(f"Compatible parts: {comparison['compatible_parts']}")
```

`compatible_parts` groups what the two models share:

```python
for kind, parts in comparison["compatible_parts"].items():
    print(f"  {kind}: {parts}")
```

!!! warning "Same shape is not the same thing as interchangeable"
    Parts of two models with the same hidden size have matching shapes. Whether one works in
    the other's place is a question for an experiment with controls.

## ModelSpec Inspection

Explore what's inside a registered model:

```python
spec = registry.get_spec("gpt2")

for name, part in spec.parts.items():
    print(f"{name}: {part.part_type.value}")
    print(f"  dims: [{part.input_dim} -> {part.output_dim}]")
    print(f"  layer: {part.layer_idx}")
```

## CLI

```bash
garage compare gpt2 distilgpt2
```

## Next Steps

- [Extract](extraction.md) a component as a module
- [Surgery harness](surgery.md): swap a part between two models of one shape and measure it
