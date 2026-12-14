# Contributing to Model Garage

The two most useful contributions are **a study on a new pair of models** and **a new weight
layout for the surgery harness**.

## Set up

```bash
git clone https://github.com/Lumi-node/model-garage
cd model-garage
pip install -e ".[dev]"
pytest
```

The surgery tests build tiny random models and download nothing. The tests of the
inspection tools download GPT-2 once.

## Before a pull request

```bash
ruff check src/
ruff format src/ --check
pytest
```

If you changed the documentation or a study's data:

```bash
pip install -e ".[docs]" matplotlib
python scripts/build_site_figures.py --check   # figures and numbers match the study data
mkdocs build --strict
python scripts/check_docs_examples.py          # every example in the README, docs and notebook runs
```

The last one downloads three small models and takes a few minutes on a CPU. A workflow runs
it on every change to the docs, the examples or the package.

`examples/quick_start.ipynb` is `examples/06_head_swap.py` in steps, and a test fails when
the two differ. It is committed with its outputs: after changing it, run it from top to
bottom and save it.

## A study on a new pair of models

A study is an edit run through the harness on public models and public items, with its
result files.

1. Run the self-check on both models: `python -m model_garage.surgery.selfcheck <model>`.
2. Run the edit with `Experiment.run`, with location shams and noise shams, on items from at
   least two independent sources.
3. Put the result data in `studies/<name>/data/` and the write-up, as a template, in
   `studies/_pages/<name>.md`.
4. Write down what will count as the result holding before the run, and report the outcome
   either way. `studies/gpt2-imdb-head-swap/` is a complete example, with its scripts.

Every figure and number on the study pages is generated from the files in `studies/` by
`scripts/build_site_figures.py`. A study page is a template in `studies/_pages/`: write a
number as a placeholder such as `{{ d.s1.top256 }}` and add its value to the script. The
script stops on a numeral typed into a template, unless the template's first comment
declares it as a fixed fact with a reason. `docs/studies/*.md` and the README's results
section are its output: do not edit them by hand.

Words matter here. A result is called **established** only with a baseline, a sham control, a
read-back that the edit was applied, and a second independent measurement. A result that
falls short is reported with the evidence it has, and a result the controls took away is
worth publishing as that.

## A new weight layout for the harness

The harness finds the weights each part owns in three layouts: `gpt2`, `llama` and `phi3`.
A model that stores its attention or MLP weights differently needs a new one.

- `src/model_garage/surgery/layout.py`: `detect_layout` recognises the model and records its
  layers, heads and module names.
- `src/model_garage/surgery/parts.py`: the slices of each tensor that a head, a key/value
  group and a neuron own.
- `tests/unit/_tiny.py`: a tiny random model of the new kind, so the unit tests cover it.
- The self-check must pass on a real model of that layout. Add the model to
  `studies/selfcheck/data/models.json` with its result.

## A new model family for the inspection tools

The older tools (`garage open`, `PyTorchExtractor`, `ModelRegistry`) use a `ModelDecomposer`
for each model family. They are tested on GPT-2 and DistilGPT-2 only, so a decomposer for
another family should come with a test that loads a small model of that family.

### 1. Create a decomposer

In `src/model_garage/registry/models.py`, add a new decomposer class:

```python
class MyModelDecomposer(ModelDecomposer):
    """Decomposer for MyModel family."""

    def detect(self, model: nn.Module, model_id: str) -> bool:
        return "mymodel" in model_id.lower()

    def decompose(self, model: nn.Module, model_id: str) -> ModelSpec:
        config = model.config
        spec = ModelSpec(
            model_id=model_id,
            family=ModelFamily.MYMODEL,  # Add to enum first
            hidden_dim=config.hidden_size,
            num_layers=config.num_hidden_layers,
            num_heads=config.num_attention_heads,
            vocab_size=config.vocab_size,
            max_seq_len=config.max_position_embeddings,
        )
        # Add parts (embedding, attention, ffn, norms, output head)
        # See existing decomposers for patterns
        return spec

    def get_module(self, model: nn.Module, part: PartSpec) -> nn.Module:
        # Navigate to module by dot-separated path
        module = model
        for attr in part.module_path.split("."):
            module = module[int(attr)] if attr.isdigit() else getattr(module, attr)
        return module
```

### 2. Add architecture pattern to PyTorchExtractor

In `src/model_garage/extract/pytorch.py`, add an entry to `ARCH_PATTERNS`:

```python
'mymodel': {
    'layers_path': 'model.layers',
    'attention': 'self_attn',
    'ffn': 'mlp',
    'input_norm': 'input_layernorm',
    'post_attn_norm': 'post_attention_layernorm',
    'embed': 'model.embed_tokens',
    'lm_head': 'lm_head',
},
```

### 3. Register the decomposer

Add your decomposer to `ModelRegistry.__init__()`:

```python
self.decomposers = [
    ...,
    MyModelDecomposer(),
]
```

### 4. Test it

```bash
python -c "
from model_garage.extract.pytorch import PyTorchExtractor
e = PyTorchExtractor('my-org/my-model')
e.load_model()
print(e.summary())
print(len(e.list_available_components()), 'components')
"
```

## Pull requests

- One change per pull request.
- A change to the harness comes with a test. A change to what a part owns comes with a
  self-check result.
- No result in the README or on the site without its data in `studies/`.
