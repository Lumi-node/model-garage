# Studies

The result data behind the [studies pages](https://lumi-node.github.io/model-garage/studies/)
and the landing page.

| Folder | What it holds |
|---|---|
| `phi35-mediphi-head-swap/data/analysis.json` | Shares, intervals and p-values for 77 swaps of MediPhi's parts into Phi-3.5-mini-instruct |
| `gemma-270m-layer9-swaps/data/summary.json` | Five swaps at layer 9 of gemma-3-270m, with the effect of every sham edit |
| `selfcheck/data/models.json` | Self-check results for the seven models listed on the site |

Every figure and number on the site is generated from these files:

```bash
python scripts/build_site_figures.py           # rewrite the figures and numbers
python scripts/build_site_figures.py --check   # exit 1 if the site is out of date
```

The docs workflow runs the check, so the site cannot be deployed with a number that the data
does not support.

These files are aggregates. The experiment scripts and the full per-item result files are not
in this repository yet.
