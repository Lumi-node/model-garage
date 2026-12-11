# Samples

Example data showing what Model Garage produces.

## Directory Structure

```
samples/
├── decomposed/              # Model decomposition specs (metadata, no weights)
│   ├── gpt2_spec.json       # GPT-2: 12 layers, 768d, 64 parts
│   ├── phi35_mini_spec.json  # Phi-3.5-mini: 32 layers, 3072d, 163 parts
│   ├── phi4_reasoning_spec.json  # Phi-4-reasoning: 32 layers, 3072d
│   └── esm2_spec.json       # ESM2 protein model: 12 layers, 480d
│
├── blades/                  # Capability blade examples
│   ├── README.md            # How to create and inject blades
│   └── example_blade_spec.json  # Blade metadata format
│
└── manifests/               # Expert router manifests
    ├── medgemma-4b.json     # Medical expert manifest
    ├── lighton-ocr.json     # OCR expert manifest
    └── phi4.json            # General reasoning manifest
```

## Decomposition Specs

Each spec.json lists the parts of one model with their types, sizes and module paths. They are
metadata only, with no weights. To list the parts of a model yourself:

```python
from model_garage.core.loader import ModelLoader
from model_garage.registry.models import ModelRegistry

model, _, _ = ModelLoader().load("gpt2")
spec = ModelRegistry().register("gpt2", model)
print(len(spec.parts), "parts")
```

## Blades

See [blades/README.md](blades/README.md). The blade experiments are preliminary and their results did not hold up; that page says what stands.

## Expert Router Manifests

Three JSON files that describe a model's capabilities for a router. The router is not part of
this repository, so these are examples of the format only.
