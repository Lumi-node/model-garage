# Studies

The result data behind the [studies pages](https://lumi-node.github.io/model-garage/studies/)
and the landing page.

| Folder | What it holds |
|---|---|
| `phi35-mediphi-head-swap/data/analysis.json` | Shares, intervals and p-values for 77 swaps of MediPhi's parts into Phi-3.5-mini-instruct, and the effects of its 7 noise edits |
| `gemma-270m-layer9-swaps/data/summary.json` | Five swaps at layer 9 of gemma-3-270m, with the effect of every sham edit |
| `gpt2-imdb-head-swap/` | The first study's test on GPT-2 and gpt2-imdb: the scripts that build the items, run the 81 swaps and write `data/analysis.json`, with that file |
| `selfcheck/data/models.json` | Self-check results for the seven models listed on the site |

The figures, the generated tables and the landing page's numbers are built from these files:

```bash
python scripts/build_site_figures.py           # rewrite the figures and numbers
python scripts/build_site_figures.py --check   # exit 1 if they are out of date
```

The docs workflow runs the check, so none of those can be deployed out of date. The numbers
in the running text of the study pages are written by hand from the same files, and the
workflow does not check them.

These files are aggregates. `gpt2-imdb-head-swap/` also holds its scripts, so that study can
be run again from this repository. The scripts of the two earlier studies and the full
per-item result files are not in this repository yet.
