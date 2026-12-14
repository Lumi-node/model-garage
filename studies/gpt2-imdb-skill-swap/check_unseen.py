#!/usr/bin/env python3
"""
Check the claim that the three skill sources hold text the fine-tune did not train on.

Added after the run (2026-12-14); it changes no result. For every item, the opening used
(its 24 prompt tokens and 16 real tokens, decoded) is searched for in all 100,000 reviews
of the IMDB dataset (train, test and unsupervised), after both are reduced to lower-case
letters and digits. The items of the `imdb` source come from that dataset, so all of them
must be found: that is the test that the search works.

    python check_unseen.py        # writes data/check_unseen.json
"""

from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAG = re.compile(r"<br\s*/?>", re.IGNORECASE)
KEEP = re.compile(r"[^a-z0-9]+")


def squash(text: str) -> str:
    return KEEP.sub("", TAG.sub(" ", text).lower())


def main() -> None:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    items = json.loads((HERE / "data" / "review_items.json").read_text())
    imdb = next(s for s in items["sources"] if s["name"] == "imdb")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    sizes, parts = {}, []
    for split in ("train", "test", "unsupervised"):
        rows = load_dataset(imdb["dataset"], split=split, revision=imdb["revision"])
        sizes[split] = len(rows)
        parts.extend(squash(t) for t in rows["text"])
    corpus = "\n".join(parts)

    found: dict[str, list[str]] = {s["name"]: [] for s in items["sources"]}
    count = {s["name"]: 0 for s in items["sources"]}
    shortest = None
    for item in items["items"]:
        opening = squash(tokenizer.decode(item["prompt_ids"] + item["real_ids"]))
        shortest = len(opening) if shortest is None else min(shortest, len(opening))
        count[item["source"]] += 1
        if opening in corpus:
            found[item["source"]].append(item["id"])
    out = {
        "what": "openings (40 tokens) of the items found verbatim in the IMDB dataset, after "
        "reducing both to lower-case letters and digits",
        "imdb_reviews_searched": sizes,
        "shortest_opening_in_characters": shortest,
        "by_source": {
            name: {"items": count[name], "found_in_imdb": len(ids), "ids_found": ids}
            for name, ids in found.items()
        },
        "search_works": len(found["imdb"]) == count["imdb"],
    }
    (HERE / "data" / "check_unseen.json").write_text(json.dumps(out, indent=2) + "\n")
    for name, row in out["by_source"].items():
        print(f"{name:16s} {row['found_in_imdb']:4d} of {row['items']} found in IMDB")
    print(f"search works (every imdb item found): {out['search_works']}; reviews {sizes}")


if __name__ == "__main__":
    main()
