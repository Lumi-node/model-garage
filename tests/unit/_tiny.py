"""Tiny random models and a toy tokenizer for the surgery tests. Nothing is downloaded."""

import warnings

import torch

VOCAB = 101
KINDS = ("gpt2", "llama", "llama-gqa", "phi3", "gemma3")


def tiny(kind: str, seed: int = 0, *, dtype=torch.float64, hidden: int = 32):
    """A 3-layer random model of the given architecture, in eval mode."""
    from transformers import (
        Gemma3ForCausalLM,
        Gemma3TextConfig,
        GPT2Config,
        GPT2LMHeadModel,
        LlamaConfig,
        LlamaForCausalLM,
        Phi3Config,
        Phi3ForCausalLM,
    )

    torch.manual_seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "gpt2":
            model = GPT2LMHeadModel(
                GPT2Config(n_layer=3, n_head=4, n_embd=hidden, vocab_size=VOCAB, n_positions=64)
            )
        elif kind in ("llama", "llama-gqa"):
            model = LlamaForCausalLM(
                LlamaConfig(
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    num_key_value_heads=4 if kind == "llama" else 2,
                    hidden_size=hidden,
                    intermediate_size=48,
                    vocab_size=VOCAB,
                )
            )
        elif kind == "phi3":
            model = Phi3ForCausalLM(
                Phi3Config(
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    hidden_size=hidden,
                    intermediate_size=48,
                    vocab_size=VOCAB,
                    pad_token_id=0,
                    bos_token_id=1,
                    eos_token_id=2,
                )
            )
        elif kind == "gemma3":
            model = Gemma3ForCausalLM(
                Gemma3TextConfig(
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    num_key_value_heads=1,
                    head_dim=16,
                    hidden_size=40,
                    intermediate_size=48,
                    vocab_size=VOCAB,
                    sliding_window=16,
                )
            )
        else:
            raise ValueError(kind)
    return model.to(dtype).eval()


class ToyTokenizer:
    """One token per character, with a start token when special tokens are asked for."""

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2

    def __call__(self, text: str, add_special_tokens: bool = True):
        ids = [3 + (ord(ch) % (VOCAB - 3)) for ch in text]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        return {"input_ids": ids}


def items(n: int = 12) -> list[tuple[str, str]]:
    """Prompt/target pairs of mixed lengths."""
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
    return [
        (f"{words[i % 8]} {words[(i * 3 + 1) % 8]} {i}", f" {words[(i * 5 + 2) % 8]}"[: 3 + i % 4])
        for i in range(n)
    ]


def states_equal(a, b) -> bool:
    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
    return pa.keys() == pb.keys() and all(torch.equal(pa[k], pb[k]) for k in pa)
