#!/usr/bin/env python3
"""
Build the items for exp_k01: review openings from five public sources.

No model is consulted. A review is cleaned, tokenised with the GPT-2 tokenizer and kept if it
has at least 40 tokens; its first 24 tokens are the prompt and its next 16 are its real
continuation. Reviews are taken in a seeded random order until a source has its number.

Three sources are film reviews the fine-tune (lvwerra/gpt2-imdb) did not train on. Two are
controls: IMDB test, which it did train on, and Yelp, which is not about films.

No item of exp_g01 (the study in ../gpt2-imdb-head-swap) is reused. Its selection is rebuilt
here with its own seed and procedure, checked against its published hash, and left out.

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
SEED = 20261213
PROMPT_TOKENS = 24
REAL_TOKENS = 16
MIN_TOKENS = PROMPT_TOKENS + REAL_TOKENS

# exp_g01's selection, rebuilt so that none of its items is used again.
G01_SEED = 20261211
G01_PER_SOURCE = 250
G01_SHA256 = "dd3e4b717fee5e1ae85071e58dba2c34248b0329552be130ce0f833599dab3e4"

FILM_WORD = re.compile(r"\b(movie|movies|film|films)\b", re.IGNORECASE)

# name, how many, role, relation to the fine-tune, how to load it (dataset, revision, and
# either a split or one parquet file), text column, whether exp_g01 drew from the same split
SOURCES = [
    {
        "name": "rotten_tomatoes",
        "n": 400,
        "role": "skill",
        "relation": "film reviews the fine-tune did not train on: critics' sentences from "
        "rottentomatoes.com (Pang and Lee 2005)",
        "dataset": "cornell-movie-review-data/rotten_tomatoes",
        "revision": "aa13bc287fa6fcab6daf52f0dfb9994269ffea28",
        "split": "train",
        "column": "text",
        "in_g01": True,
    },
    {
        "name": "usenet",
        "n": 400,
        "role": "skill",
        "relation": "film reviews the fine-tune did not train on: whole reviews posted to the "
        "newsgroup rec.arts.movies.reviews before 2002 (Pang and Lee 2004)",
        "dataset": "eraser-benchmark/movie_rationales",
        # The Hub's own parquet copy of the dataset (its main branch is a loading script).
        "revision": "4e15e778be028f62541601224ab65a2fe062b0af",
        "file": "default/train/0000.parquet",
        "split": "train",
        "column": "review",
        "in_g01": False,
    },
    {
        "name": "amazon_film",
        "n": 400,
        "role": "skill",
        "relation": "customer reviews from amazon.com whose title or text has the word movie "
        "or film: not all are reviews of a film",
        "dataset": "fancyzhx/amazon_polarity",
        "revision": "9d9c45c18f8c3cf1b23a3c27917b60cbf28f3289",
        "file": "amazon_polarity/test-00000-of-00001.parquet",
        "split": "test",
        "column": "content",
        "keep_if": "film_word",
        "in_g01": False,
    },
    {
        "name": "imdb",
        "n": 200,
        "role": "control",
        "relation": "seen: part of the fine-tune's training data",
        "dataset": "stanfordnlp/imdb",
        "revision": "e6281661ce1c48d982bc483cf8a173c1bbeb5d31",
        "split": "test",
        "column": "text",
        "in_g01": True,
    },
    {
        "name": "yelp",
        "n": 200,
        "role": "control",
        "relation": "reviews of businesses, not films",
        "dataset": "Yelp/yelp_review_full",
        "revision": "c1f9ee939b7d05667af864ee1cb066393154bf85",
        "split": "test",
        "column": "text",
        "in_g01": True,
    },
]
G01_ORDER = ("imdb", "rotten_tomatoes", "yelp")


def clean(text: str) -> str:
    text = text.replace("<br />", " ").replace("<br/>", " ")
    text = text.replace("\\n", " ").replace('\\"', '"').replace("\n", " ")
    return re.sub(r"\s+", " ", text).strip()


def load_rows(source: dict):
    from datasets import load_dataset

    if "file" in source:
        url = f"hf://datasets/{source['dataset']}@{source['revision']}/{source['file']}"
        return load_dataset("parquet", data_files={"rows": url}, split="rows")
    return load_dataset(source["dataset"], split=source["split"], revision=source["revision"])


def g01_selection(tokenizer, tables: dict) -> tuple[dict[str, set[int]], str]:
    """The rows exp_g01 kept, by source, and the hash of its items (must be the published one)."""
    items, used = [], {}
    for name in G01_ORDER:
        rows, column = tables[name]
        order = list(range(len(rows)))
        random.Random(f"{G01_SEED}:{name}").shuffle(order)
        used[name] = set()
        for row in order:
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
            used[name].add(row)
            if len(used[name]) == G01_PER_SOURCE:
                break
    return used, hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=HERE / "data" / "review_items.json")
    parser.add_argument("--tokenizer", default="gpt2")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    tables = {s["name"]: (load_rows(s), s["column"]) for s in SOURCES}
    used_before, g01_hash = g01_selection(tokenizer, tables)
    if g01_hash != G01_SHA256:
        raise SystemExit(f"exp_g01's items were not rebuilt exactly: {g01_hash}")
    print(f"exp_g01's {sum(len(v) for v in used_before.values())} items rebuilt (hash matches)")

    items, sources = [], []
    for source in SOURCES:
        name, (rows, column) = source["name"], tables[source["name"]]
        skip = used_before.get(name, set())
        order = list(range(len(rows)))
        random.Random(f"{SEED}:{name}").shuffle(order)
        kept = looked = left_out = unfiltered = 0
        for row in order:
            if row in skip:
                left_out += 1
                continue
            record = rows[row]
            looked += 1
            if source.get("keep_if") == "film_word" and not FILM_WORD.search(
                f"{record.get('title', '')} {record[column]}"
            ):
                unfiltered += 1
                continue
            ids = tokenizer(clean(record[column]), add_special_tokens=False)["input_ids"]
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
            if kept == source["n"]:
                break
        if kept < source["n"]:
            raise SystemExit(f"{name}: only {kept} reviews of {MIN_TOKENS}+ tokens")
        sources.append(
            {
                "name": name,
                "role": source["role"],
                "dataset": source["dataset"],
                "split": source["split"],
                "file": source.get("file"),
                "revision": source["revision"],
                "rows_in_split": len(rows),
                "rows_looked_at": looked,
                "rows_without_a_film_word": unfiltered if source.get("keep_if") else None,
                "rows_left_out_as_used_by_exp_g01": left_out,
                "kept": kept,
                "relation_to_fine_tune": source["relation"],
            }
        )
        print(
            f"{name}: kept {kept} of {looked} rows looked at ({len(rows)} in the split, "
            f"{left_out} left out as used before)"
        )

    assert len({i["id"] for i in items}) == len(items)
    assert not any(i["row"] in used_before.get(i["source"], ()) for i in items)
    digest = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    doc = {
        "what": "review openings for exp_k01: token ids of a 24-token prompt and of the review's "
        "real next 16 tokens",
        "tokenizer": args.tokenizer,
        "seed": SEED,
        "prompt_tokens": PROMPT_TOKENS,
        "real_tokens": REAL_TOKENS,
        "min_tokens": MIN_TOKENS,
        "film_word_pattern": FILM_WORD.pattern,
        "no_item_shared_with_exp_g01": True,
        "exp_g01_items_sha256": g01_hash,
        "sources": sources,
        "n_items": len(items),
        "sha256": digest,
        "items": items,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc) + "\n")
    print(f"{len(items)} items, sha256 {digest[:16]}, written to {args.out}")


if __name__ == "__main__":
    main()
