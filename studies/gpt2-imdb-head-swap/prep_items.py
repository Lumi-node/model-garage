#!/usr/bin/env python3
"""
Build the items for exp_g01: 250 review openings from each of three public datasets.

No model is consulted. A review is cleaned, tokenised with the GPT-2 tokenizer and kept if it
has at least 40 tokens; its first 24 tokens are the prompt and its next 16 are its real
continuation. Reviews are taken in a seeded random order until 250 are kept.

The output holds token ids and row numbers, not text, with the dataset revisions and a hash.

    python prep_items.py [--out data/review_items.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20261211
PER_SOURCE = 250
PROMPT_TOKENS = 24
REAL_TOKENS = 16
MIN_TOKENS = PROMPT_TOKENS + REAL_TOKENS

# name, dataset, split, text column, revision (pinned, so a rebuild gives the same items),
# how the fine-tune relates to it
SOURCES = [
    (
        "imdb",
        "stanfordnlp/imdb",
        "test",
        "text",
        "e6281661ce1c48d982bc483cf8a173c1bbeb5d31",
        "seen: part of the fine-tune's training data",
    ),
    (
        "rotten_tomatoes",
        "cornell-movie-review-data/rotten_tomatoes",
        "train",
        "text",
        "aa13bc287fa6fcab6daf52f0dfb9994269ffea28",
        "film reviews the fine-tune did not train on",
    ),
    (
        "yelp",
        "Yelp/yelp_review_full",
        "test",
        "text",
        "c1f9ee939b7d05667af864ee1cb066393154bf85",
        "reviews of businesses, not films",
    ),
]


def clean(text: str) -> str:
    text = text.replace("<br />", " ").replace("<br/>", " ")
    text = text.replace("\\n", " ").replace('\\"', '"').replace("\n", " ")
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=HERE / "data" / "review_items.json")
    parser.add_argument("--tokenizer", default="gpt2")
    args = parser.parse_args()

    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    api = HfApi()
    items, sources = [], []
    for name, dataset, split, column, pinned, relation in SOURCES:
        revision = pinned or api.dataset_info(dataset).sha
        rows = load_dataset(dataset, split=split, revision=revision)
        order = list(range(len(rows)))
        random.Random(f"{SEED}:{name}").shuffle(order)
        kept = looked = 0
        for row in order:
            looked += 1
            ids = tokenizer(clean(rows[row][column]), add_special_tokens=False)["input_ids"]
            if len(ids) < MIN_TOKENS:
                continue
            items.append(
                {
                    "id": f"{name}:{row}",
                    "source": name,
                    "row": row,
                    "prompt_ids": ids[:PROMPT_TOKENS],
                    "real_ids": ids[PROMPT_TOKENS:MIN_TOKENS],
                }
            )
            kept += 1
            if kept == PER_SOURCE:
                break
        if kept < PER_SOURCE:
            raise SystemExit(f"{name}: only {kept} reviews of {MIN_TOKENS}+ tokens")
        sources.append(
            {
                "name": name,
                "dataset": dataset,
                "split": split,
                "revision": revision,
                "rows_in_split": len(rows),
                "rows_looked_at": looked,
                "kept": kept,
                "relation_to_fine_tune": relation,
            }
        )
        print(
            f"{name}: kept {kept} of the first {looked} rows looked at ({len(rows)} in the split)"
        )

    digest = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    doc = {
        "what": "review openings for exp_g01: token ids of a 24-token prompt and of the review's "
        "real next 16 tokens",
        "tokenizer": args.tokenizer,
        "seed": SEED,
        "prompt_tokens": PROMPT_TOKENS,
        "real_tokens": REAL_TOKENS,
        "min_tokens": MIN_TOKENS,
        "sources": sources,
        "n_items": len(items),
        "sha256": digest,
        "items": items,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc) + "\n")
    print(f"{len(items)} items, sha256 {digest[:16]}, written to {args.out}")
    for s in sources:
        print(f'    ("{s["name"]}", revision "{s["revision"]}")')


if __name__ == "__main__":
    main()
