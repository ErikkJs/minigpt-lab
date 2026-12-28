"""Read byte-pair merge ranks from disk. The vocabulary contains no weights."""

import base64
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import tiktoken
from tiktoken_ext.openai_public import r50k_pat_str


@lru_cache(maxsize=2)
def tokenizer(vocab_size):
    # Keep a prefix of the merge list for a smaller output layer on a laptop.
    if not 257 <= vocab_size <= 50257:
        raise ValueError("Reserve 256 byte symbols and one stop token.")
    path = Path(__file__).with_name("gpt2.tiktoken")
    ranks = {}
    with path.open("rb") as f:
        for line in f:
            word, rank = line.split()
            if int(rank) < vocab_size - 1:
                ranks[base64.b64decode(word)] = int(rank)
    return tiktoken.Encoding(
        name=f"local-{vocab_size}",
        pat_str=r50k_pat_str,
        mergeable_ranks=ranks,
        special_tokens={"<|endoftext|>": vocab_size - 1},
        explicit_n_vocab=vocab_size,
    )


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    text = re.sub(r"[-‐‑–—/]", " ", text)
    return " ".join(text.strip(" \t\n.?!").split())


def prompt_ids(enc, question):
    return [enc.eot_token] + enc.encode_ordinary(f"Q: {normalize(question)}?\nA:")
