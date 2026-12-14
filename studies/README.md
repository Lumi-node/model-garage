# Studies

The result data behind the [studies pages](https://lumi-node.github.io/model-garage/studies/)
and the landing page.

| Folder | What it holds |
|---|---|
| `phi35-mediphi-head-swap/data/analysis.json` | Shares, intervals and p-values for 77 swaps of MediPhi's parts into Phi-3.5-mini-instruct, and the effects of its 7 noise edits |
| `gemma-270m-layer9-swaps/data/summary.json` | Five swaps at layer 9 of gemma-3-270m, with the effect of every sham edit |
| `gpt2-imdb-head-swap/` | The first study's test on GPT-2 and gpt2-imdb: the scripts that build the items, run the 81 swaps and write `data/analysis.json`, with that file |
| `gpt2-imdb-skill-swap/` | Which parts carry gpt2-imdb's gain on film reviews it did not train on: the scripts that build the items, run the 118 swaps, apply the rules and search IMDB for the items, with their outputs `data/analysis.json` and `data/check_unseen.json` |
| `selfcheck/data/models.json` | Self-check results for the seven models listed on the site |
| `_pages/` | The study pages and the README's results section, as templates in which every number is a placeholder |

The figures, the tables, the study pages, the README's results section and the landing
page's numbers are built from these files:

```bash
python scripts/build_site_figures.py           # rewrite them
python scripts/build_site_figures.py --check   # exit 1 if any of them is out of date
```

A number in a study page is a placeholder in its template, such as `{{ d.s1.top256 }}`, and
the script fills it from the data. A numeral typed into a template stops the script, unless
the template's first comment declares it as a fixed fact (the size of a head set, the level
of an interval) and gives the reason. Statements made in words, such as "every edit is
valid", are tested by the script against the data before it writes a page. CI and the docs
workflow run the check, so a study page cannot be merged or deployed with a numeral that is
neither computed from these files nor declared.

The check does not cover a count written as a word ("three sources"), the landing page's
own text, the rest of the README, or the guide and research pages.

These files are aggregates. `gpt2-imdb-head-swap/` and `gpt2-imdb-skill-swap/` also hold
their scripts, so those studies can be run again from this repository. The scripts of the
two earlier studies and the full per-item result files are not in this repository yet.
