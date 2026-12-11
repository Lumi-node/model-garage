# Sparse autoencoder weights for GPT-2

> **Status, December 2026: not evaluated.**
> These five files come from the exploratory work of early 2026. How they were trained was
> not recorded in enough detail to reproduce, and no reconstruction error, sparsity or
> feature study has been published for them. They are kept as a record of that work. Nothing
> in the surgery harness or the studies uses them.

Each file is a PyTorch state dict for one sparse autoencoder on the 768-wide hidden state of
GPT-2 at one layer: an encoder of 3072 × 768 and a decoder of 768 × 3072, each with a bias.

| File | GPT-2 layer | Size |
|------|-------------|------|
| `sae_layer_0.pt` | 0 | 19 MB |
| `sae_layer_3.pt` | 3 | 19 MB |
| `sae_layer_6.pt` | 6 | 19 MB |
| `sae_layer_9.pt` | 9 | 19 MB |
| `sae_layer_11.pt` | 11 | 19 MB |

## Loading

```python
import torch

state = torch.load("research/pretrained-blades/sae_layer_6.pt", map_location="cpu")
print({name: tuple(t.shape) for name, t in state.items()})
# {'encoder.weight': (3072, 768), 'encoder.bias': (3072,),
#  'decoder.weight': (768, 3072), 'decoder.bias': (768,)}
```

For work on sparse autoencoders, use a maintained library with evaluated dictionaries.
