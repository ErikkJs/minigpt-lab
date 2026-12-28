"""Train a MiniGPT from random weights and save portable checkpoints."""

import argparse
import json
import math
import random
import re
import time
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from model import Config, MiniGPT
from tokens import normalize, prompt_ids, tokenizer
from votes import vote_examples

SMALL = Config(width=128, layers=3, heads=4, vocab_size=4097)
SEED = 538
IGNORE = -100


def new_model(config, device):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(SEED)
    return MiniGPT(config).to(device)


def read_notes(folder):
    text = (folder / "notes.md").read_text(encoding="utf-8-sig")
    text = re.sub(r"(?m)^#+ .*?$", "", text)
    return list(
        dict.fromkeys(
            " ".join(s.split()) for s in re.split(r"\n\s*\n", text) if s.strip()
        )
    )


def read_pairs(folder):
    rows = []
    seen = {}
    for line in (folder / "qa.jsonl").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        for field in ("question", "paraphrase"):
            q, a = item[field].strip(), item["answer"].strip()
            key = normalize(q)
            if not key or not a or key in seen:
                raise ValueError(f"Empty example or duplicate question: {q}")
            rows.append((q, a))
            seen[key] = a
    return rows


def note_rows(notes, enc, context):
    for text in notes:
        seq = [enc.eot_token] + enc.encode_ordinary(text) + [enc.eot_token]
        for i in range(0, len(seq) - 1, context):
            window = seq[i : i + context + 1]
            yield torch.tensor(window[:-1]), torch.tensor(window[1:])


def qa_row(question, answer, enc, context):
    prompt = prompt_ids(enc, question)
    target = enc.encode_ordinary(" " + answer) + [enc.eot_token]
    # At the last prompt position the next token is the first answer token.
    x = torch.tensor(prompt + target[:-1])
    y = torch.tensor([IGNORE] * (len(prompt) - 1) + target)
    if len(x) > context:
        raise ValueError(f"Shorten this example to fit the context: {question}")
    return x, y


def batches(rows, rng, budget):
    # Similar lengths share a batch so very little work goes to right padding.
    rows = sorted(rows, key=lambda row: len(row[0]) + rng.random() * 6, reverse=True)
    groups = []
    i = 0
    while i < len(rows):
        count = min(32, max(1, budget // (len(rows[i][0]) + 6)))
        xs, ys = zip(*rows[i : i + count], strict=True)
        groups.append(
            (
                pad_sequence(xs, batch_first=True),
                pad_sequence(ys, batch_first=True, padding_value=IGNORE),
            )
        )
        i += count
    rng.shuffle(groups)
    return groups


def fit(model, make_rows, epochs, lr, verbose=True):
    """Teacher forcing with warmup, cosine decay and masked cross entropy."""
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    amp = cuda and torch.cuda.is_bf16_supported()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05, fused=cuda
    )
    rng = random.Random(SEED)
    history = []
    start = time.monotonic()
    model.train()
    for epoch in range(epochs):
        groups = batches(make_rows(rng, epoch), rng, 2048 if cuda else 1024)
        if not groups:
            raise ValueError("No training examples.")
        loss_sum = torch.zeros((), device=device)
        count = 0
        for i, (x, y) in enumerate(groups, 1):
            progress = (epoch + i / len(groups)) / epochs
            scale = min(1, progress / 0.05) * (
                0.55 + 0.45 * math.cos(math.pi * progress)
            )
            optimizer.param_groups[0]["lr"] = lr * scale
            count += int((y != IGNORE).sum())
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
                loss = F.cross_entropy(
                    logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.detach() * (y != IGNORE).sum()
        mean = loss_sum.item() / count
        if not math.isfinite(mean):
            raise RuntimeError("Non-finite training loss.")
        history.append(mean)
        if verbose and (epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs):
            print(
                f"Epoch {epoch + 1:3}/{epochs}   training loss {mean:.4f}   {time.monotonic() - start:.1f}s",
                flush=True,
            )
    return history


def save(model, path, **metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().half().cpu() for k, v in model.state_dict().items()}
    metadata["config"] = json.dumps(asdict(model.config))
    tmp = path.with_suffix(".tmp")
    save_file(tensors, tmp, metadata={k: str(v) for k, v in metadata.items()})
    tmp.replace(path)


def pretrain(model, notes, epochs=40, verbose=True):
    enc = tokenizer(model.config.vocab_size)
    rows = list(note_rows(notes, enc, model.config.context))
    lr = 0.0006 if model.config.width >= 512 else 0.002
    return fit(model, lambda rng, epoch: rows, epochs, lr, verbose)


def vary(question, rng):
    """Vary the lead-in or omit filler words while keeping the technical terms."""
    original = normalize(question)
    topic = re.sub(
        r"^(?:what (?:is|are)|what's|explain|define|describe|tell me about) (?:an? |the )?",
        "",
        original,
    )
    if original != topic and rng.random() < 0.65:
        return (
            rng.choice(
                [
                    "",
                    "explain ",
                    "define ",
                    "tell me about ",
                    "how would you describe ",
                    "what is ",
                ]
            )
            + topic
        )
    fillers = {
        "a",
        "an",
        "the",
        "my",
        "your",
        "i",
        "we",
        "can",
        "would",
        "do",
        "does",
        "is",
        "are",
        "what",
        "how",
        "me",
        "it",
        "in",
        "of",
        "to",
        "when",
        "why",
        "which",
        "for",
        "about",
    }
    short = " ".join(
        w for w in original.split() if w not in fillers or rng.random() > 0.72
    )
    return rng.choice(["", "explain ", "in simple terms ", ""]) + (short or original)


def finetune(model, pairs, epochs=55, verbose=True):
    enc = tokenizer(model.config.vocab_size)
    context = model.config.context
    original = [qa_row(q, a, enc, context) for q, a in pairs]
    simulated = [qa_row(q, a, enc, context) for q, a in vote_examples()]

    def questions(rng, epoch):
        yield from rng.sample(simulated, 768 if model.config.width >= 512 else 160)
        for (q, a), row in zip(pairs, original, strict=True):
            if rng.random() < 0.52:
                alternative = vary(q, rng)
                if (
                    len(prompt_ids(enc, alternative))
                    + len(enc.encode_ordinary(" " + a))
                    <= context
                ):
                    row = qa_row(alternative, a, enc, context)
            yield row

    lr = 0.00034 if model.config.width >= 512 else 0.002
    return fit(model, questions, epochs, lr, verbose)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument(
        "--full",
        action="store_true",
        help="Five 512-wide blocks with eight heads and the full vocabulary.",
    )
    parser.add_argument("--notes-only", action="store_true")
    parser.add_argument(
        "--resume-notes",
        action="store_true",
        help="Reuse the notes checkpoint from the output folder.",
    )
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if args.resume_notes:
        from generate import load

        model = load(args.output / "notes.safetensors", device)
    else:
        model = new_model(Config() if args.full else SMALL, device)
    notes = read_notes(args.data)
    print(
        f"{sum(p.numel() for p in model.parameters()):,} parameters on {device}, {len(notes)} paragraphs"
    )
    if not args.resume_notes:
        history = pretrain(model, notes)
        save(
            model,
            args.output / "notes.safetensors",
            paragraphs=len(notes),
            loss=history[-1],
        )
    if not args.notes_only:
        torch.manual_seed(SEED)
        pairs = read_pairs(args.data)
        history = finetune(model, pairs)
        save(
            model,
            args.output / "qa.safetensors",
            paragraphs=len(notes),
            questions=len(pairs),
            loss=history[-1],
        )


if __name__ == "__main__":
    main()
