# Component Extraction

Pull a component out of a model as an `nn.Module` with its parameters, to run, inspect or save
it on its own. These tools are tested on GPT-2 and DistilGPT-2. To move weights between two
models and measure the result, use the [surgery harness](surgery.md).

## Basic Extraction

```python
from model_garage.extract.pytorch import PyTorchExtractor

extractor = PyTorchExtractor("gpt2")
extractor.load_model()

# See what's available
print(f"Architecture: {extractor.arch_type}")
print(f"Layers: {extractor.get_num_layers()}")
print(f"Hidden size: {extractor.get_hidden_size()}")
```

## Extract Specific Components

### Attention

```python
import torch

attn = extractor.extract_component("self_attention", layer_idx=6)
print(f"Parameters: {sum(p.numel() for p in attn.parameters()):,}")

# It is a real module: run it on a hidden state of the model's width
device = next(attn.parameters()).device
hidden_states = torch.randn(1, 16, extractor.get_hidden_size(), device=device)
output = attn.module(hidden_states)
```

### Feed-Forward Networks

```python
ffn = extractor.extract_component("feed_forward", layer_idx=6)
```

### Embeddings

```python
embed = extractor.extract_component("embeddings")
```

## Testing Extracted Components

Check that an extracted component runs and gives an output of the right shape:

```python
from model_garage.extract.pytorch import ComponentTester

tester = ComponentTester()
result = tester.test_attention(attn)
print(f"Test: {'PASS' if result['success'] else 'FAIL'}")
print(f"Output shape: {result['output_shape']}")
```

## List Available Components

```python
components = extractor.list_available_components()
for name, spec in components.items():
    print(f"  {name}: {spec.component_type} at {spec.module_path}")
```

## Architecture Patterns

Model Garage uses architecture patterns to navigate different model families. Each pattern maps component names to module paths:

```python
# Example: GPT-2 pattern
{
    'layers_path': 'transformer.h',
    'attention': 'attn',
    'ffn': 'mlp',
    'input_norm': 'ln_1',
    'post_attn_norm': 'ln_2',
    'embed': 'transformer.wte',
    'lm_head': 'lm_head',
}
```

## CLI

```bash
# Extract attention from layer 6
garage extract gpt2 --layer 6 --component self_attention

# Extract all components from a layer
garage extract gpt2 --layer 6

# List every component
garage extract gpt2 --all
```

## Saving & Loading Components

Save the weights of an extracted component and load them again:

```python
torch.save(attn.module.state_dict(), "gpt2_attn_L6.pt")

# Load later
state = torch.load("gpt2_attn_L6.pt")
attn.module.load_state_dict(state)
```

On the command line, `garage extract gpt2 --layer 6 --component self_attention --output out/`
writes the same file.

## Next Steps

- [Inject](injection.md) a change between two layers at run time
- [Analyze](analysis.md) activations layer by layer
- [Compare](composition.md) the parts of two models
