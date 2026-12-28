"""Greedy decoding from a single trained MiniGPT checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from model import Config, MiniGPT
from tokens import prompt_ids, tokenizer


def load(path, device="cpu"):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    with safe_open(path, framework="pt", device="cpu") as f:
        config = Config(**json.loads(f.metadata()["config"]))
        model = MiniGPT(config)
        names = f.keys()
        model.load_state_dict({k: f.get_tensor(k) for k in names})
    return model.to(device).eval()


@torch.inference_mode()
def generate_ids(model, question):
    """Yield one predicted token ID at a time until the stop token or context limit."""
    enc = tokenizer(model.config.vocab_size)
    tokens = prompt_ids(enc, question)
    if len(tokens) >= model.config.context:
        raise ValueError("The question leaves no room for an answer.")
    device = model.token.weight.device
    for _ in range(model.config.context - len(tokens) + 1):
        x = torch.tensor([tokens], device=device)
        next_id = int(model(x)[0, -1].argmax())
        if next_id == enc.eot_token:
            return
        yield next_id
        tokens.append(next_id)


def answer(model, question):
    enc = tokenizer(model.config.vocab_size)
    return enc.decode(list(generate_ids(model, question))).strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="+")
    parser.add_argument("--weights", type=Path, default=Path("runs/qa.safetensors"))
    args = parser.parse_args()
    model = load(args.weights, "cuda" if torch.cuda.is_available() else "cpu")
    print(answer(model, " ".join(args.question)))
