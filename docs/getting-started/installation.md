# Installation

## From PyPI

```bash
pip install model-garage
```

This installs the surgery harness, the inspection tools and the `garage` command line,
with PyTorch and Transformers.

## From source

```bash
git clone https://github.com/Lumi-node/model-garage
cd model-garage
pip install -e ".[dev]"
pytest
```

The `dev` extra adds pytest, ruff and mypy. The tests download GPT-2 once (about 550 MB) and
run on a CPU.

## Requirements

- **Python** 3.10 or later
- **PyTorch** 2.0 or later
- **Transformers** 4.30 or later

A GPU is optional. GPT-2 and the 270M Gemma models run on a CPU. For models of a few
billion parameters a CUDA GPU is recommended.

The inspection tools place a model across devices when the optional `accelerate` package is
installed (`pip install accelerate`). Without it they load the model on one device.

## Check the installation

```bash
garage --version
python -m model_garage.surgery.selfcheck gpt2
```

The second command downloads GPT-2 and should end with `selfcheck: PASS`.

## Next

- [Quick start](quick-start.md): a head swap with its controls, in a few minutes.
- [How it works](concepts.md): the method in six pictures.
