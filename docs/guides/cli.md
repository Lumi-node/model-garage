# Command line

The `garage` command inspects a model from the terminal. It is installed with the package
and is tested on GPT-2 and DistilGPT-2.

```bash
pip install model-garage
garage --help
```

To edit weights, use the [surgery harness](surgery.md) from Python. To check that the
harness slices a model correctly:

```bash
python -m model_garage.surgery.selfcheck gpt2
```

## `garage open`

Load a model and print its architecture card.

```bash
garage open gpt2
```

```text
                   gpt2
┌────────────────────┬───────────────────┐
│  Architecture      │  GPT2LMHeadModel  │
│  Hidden Size       │  768              │
│  Num Layers        │  12               │
│  Num Heads         │  12               │
│  Vocab Size        │  50,257           │
│  Max Position      │  1,024            │
│  Device            │  cpu              │
│  Dtype             │  torch.float32    │
│  Total Params      │  124,439,808      │
│  Trainable Params  │  124,439,808      │
└────────────────────┴───────────────────┘
```

| Flag | Description |
|------|-------------|
| `--device`, `-d` | `auto` (default), `cuda` or `cpu` |

## `garage extract`

List a model's components, or extract one.

```bash
garage extract gpt2 --all
garage extract gpt2 --layer 6
garage extract gpt2 --layer 6 --component self_attention --output out/
```

```text
4 components from layer 6
  self_attention: 2,362,368 params
  feed_forward: 4,722,432 params
  input_norm: 1,536 params
  post_attn_norm: 1,536 params
```

| Flag | Description |
|------|-------------|
| `--all` | List every component |
| `--layer`, `-l` | Layer index |
| `--component`, `-c` | `self_attention`, `feed_forward`, `input_norm` or `post_attn_norm` |
| `--output`, `-o` | Directory to save the extracted weights in |

## `garage analyze`

Run one prompt and print the mean, standard deviation and sparsity of every layer's output.

```bash
garage analyze gpt2 --prompt "The meaning of life is"
```

```text
          Activation Analysis
┏━━━━━━━┳━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━┓
┃ Layer ┃   Mean ┃     Std ┃ Sparsity ┃
┡━━━━━━━╇━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━┩
│ 0     │ 0.0422 │  2.7771 │    0.00% │
│ 1     │ 0.1891 │ 10.4171 │    0.00% │
│ 2     │ 0.8068 │ 41.4141 │    0.00% │
│ ...   │        │         │          │
│ 11    │ 0.0514 │ 15.6607 │    0.00% │
└───────┴────────┴─────────┴──────────┘
```

| Flag | Description |
|------|-------------|
| `--prompt`, `-p` | The input text |

## `garage compare`

Compare the shapes of two models.

```bash
garage compare gpt2 distilgpt2
```

```text
      Architecture Comparison
┏━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━┓
┃ Property    ┃  gpt2 ┃ distilgpt2 ┃
┡━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━┩
│ Families    │  gpt2 │       gpt2 │
│ Hidden Dims │   768 │        768 │
│ Num Layers  │    12 │          6 │
│ Num Heads   │    12 │         12 │
│ Vocab Sizes │ 50257 │      50257 │
└─────────────┴───────┴────────────┘

Same hidden size: parts of the two models have matching shapes.
```

The comparison is of shapes only. What a swap between two models does is a question for the
[surgery harness](surgery.md).
