# Core Concepts

Model Garage treats neural networks as machines with accessible, modifiable parts. This page explains the key abstractions.

## The Garage Metaphor

Every tool in Model Garage maps to a mechanic's toolkit:

| Garage Tool | Mechanic's Equivalent | What It Does |
|---|---|---|
| **Core** (loader, hooks, tensor) | Central air compressor | Powers everything else |
| **Extractors** | Wrenches & socket sets | Pull components out of models |
| **Injectors** | Pneumatic tools | Install new parts mid-layer |
| **Analyzers** | Diagnostic scanner (OBD-II) | Read what each component is doing |
| **Composers** | Engine build bench | Assemble hybrids from extracted parts |
| **Registry** | Parts catalog | Track what you have and where it came from |
| **Snapshots** | High-speed camera | Capture hidden states in motion |

## Architecture

```mermaid
graph TD
    A[ModelLoader] --> B[Model + Tokenizer]
    B --> C[ModelRegistry]
    C --> D[ModelSpec]
    D --> E[Extract]
    D --> F[Inject]
    D --> G[Analyze]
    D --> H[Compose]
    E --> I[nn.Module Components]
    F --> J[Modified Forward Pass]
    G --> K[Activation Stats]
    H --> L[Hybrid Model]
```

## Key Objects

### ModelLoader

Loads any HuggingFace model by name or path. Returns the model, tokenizer, and metadata.

```python
loader = ModelLoader()
model, tokenizer, info = loader.load("gpt2")
```

### ModelSpec

A decomposition of a model into named parts with metadata: dimensions, layer indices, component types. Created by `ModelRegistry.register()`.

### PartSpec

Describes a single extractable component: its type (attention, FFN, embedding, norm), dimensions, and module path within the model.

### PyTorchExtractor

The extraction engine. Given a model identifier, it loads the model and uses architecture patterns to locate and extract individual components as standalone `nn.Module` objects.

### LayerInjector

A context manager that temporarily modifies a model's forward pass. Supports:

- **Scaling** — multiply activations by a constant
- **Custom layers** — insert an arbitrary `nn.Module` between layers
- **Blades** — inject pre-trained hidden state modifications

### HookManager

Low-level hook registration for capturing intermediate activations during forward passes. Used internally by analyzers and snapshot capture.

### SnapshotCapture

High-level API for capturing hidden states at specified layers. Returns statistics like mean activation, sparsity, and entropy.

## Component Types

Model Garage recognizes these component types in transformer architectures:

| Type | Description | Example Module Path |
|------|-------------|-------------------|
| `self_attention` | Multi-head attention mechanism | `transformer.h.6.attn` |
| `ffn` | Feed-forward network (MLP) | `transformer.h.6.mlp` |
| `embedding` | Token + position embeddings | `transformer.wte` |
| `layer_norm` | Normalization layers | `transformer.h.6.ln_1` |
| `lm_head` | Output projection to vocabulary | `lm_head` |

## Supported Model Families

Each model family has a `ModelDecomposer` that maps its architecture. The test suite exercises GPT-2 and DistilGPT-2; the other families have mappings that have not been tested end to end. The [surgery harness](../guides/surgery.md) has its own, stricter check: it has passed its self-check on seven models with three weight layouts, listed on the [home page](../index.md). To add a family, see [contributing](../contributing.md).
