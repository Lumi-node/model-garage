#!/usr/bin/env python3
"""A head swap with its controls: copy one attention head of a fine-tune into its base.

The two models are small and public: GPT-2, and GPT-2 fine-tuned on film reviews.
Nothing is trained. It runs on a CPU in a few minutes.
"""

from transformers import AutoModelForCausalLM, AutoTokenizer

from model_garage.surgery import (
    ChoiceTask,
    Experiment,
    PartRef,
    SwapEdit,
    location_shams,
    noise_shams,
)

BASE = "gpt2"
FINE_TUNE = "lvwerra/gpt2-imdb"  # GPT-2 fine-tuned on film reviews

target = AutoModelForCausalLM.from_pretrained(BASE).eval()
donor = AutoModelForCausalLM.from_pretrained(FINE_TUNE).eval()
tokenizer = AutoTokenizer.from_pretrained(BASE)

# What to score: the model must prefer the right word after each prompt.
REVIEWS = [
    ("A dull, lifeless film with nothing to say.", "negative"),
    ("I laughed the whole way through and left smiling.", "positive"),
    ("The plot makes no sense and the acting is worse.", "negative"),
    ("A warm, funny story with a wonderful cast.", "positive"),
    ("Two hours of my life that I will never get back.", "negative"),
    ("Beautifully shot, and the ending moved me to tears.", "positive"),
    ("Clumsy, loud and boring from start to finish.", "negative"),
    ("One of the best films I have seen in years.", "positive"),
    ("The jokes fall flat and the pacing drags.", "negative"),
    ("Sharp writing and a brilliant lead performance.", "positive"),
    ("A tired sequel that nobody asked for.", "negative"),
    ("Charming, clever and full of heart.", "positive"),
]
CHOICES = [" positive", " negative"]  # each choice starts with its space
items = [
    (f"Review: {text}\nSentiment:", CHOICES, CHOICES.index(" " + label)) for text, label in REVIEWS
]
task = ChoiceTask(tokenizer, items, metric="margin")

# The edit: head 5 of layer 3, copied from the fine-tune into the base.
heads = [PartRef.head(layer=3, head=5)]
swap = SwapEdit(donor, heads, donor_name=FINE_TUNE)

# The controls: the same swap at other heads, and random changes of the same size.
shams = location_shams(donor, target, heads, n=8, seed=0)
shams += noise_shams(target, swap, n=4, seed=0)

result = Experiment(
    target,
    task,
    name="head-swap-L3H5",
    part="attention_head",
    operation="swap",
    source=FINE_TUNE,
    target=BASE,
).run(swap, shams=shams, folds=3, recompile=True)

print(result.summary())
result.save("results/head_swap_L3H5.json")
