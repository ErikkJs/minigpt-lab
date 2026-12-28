"""Check exact generations on two disjoint sets of simulated votes."""

import argparse
from pathlib import Path

import torch

from generate import answer, load
from votes import FINAL_PAIR, HELD_OUT, vote_examples


def check_votes(model, pair=HELD_OUT, verbose=False):
    train = list(vote_examples())
    test = list(vote_examples(test=True, pair_to_check=pair))
    questions, answers = map(set, zip(*train, strict=True))
    assert len(test) == 30
    matches = 0
    for question, expected in test:
        assert question not in questions and expected not in answers
        result = answer(model, question)
        matches += int(result == expected)
        if verbose and result != expected:
            print(question, result, "Expected", expected)
    print(f"{matches}/{len(test)} exact answers on the {'/'.join(pair)} voting test.")
    return matches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("runs/qa.safetensors"))
    args = parser.parse_args()
    m = load(args.weights, "cuda" if torch.cuda.is_available() else "cpu")
    check_votes(m)
    check_votes(m, FINAL_PAIR, verbose=True)
    for q in (
        "What is a transformer?",
        "What is overfitting?",
        "Explain self-attention.",
        "What does a causal mask do?",
        "5-NN votes: A, B, B, A, B. Which class wins?",
    ):
        print(q, answer(m, q))
