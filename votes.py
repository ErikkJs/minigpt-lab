"""Simulated 5-nearest-neighbor questions with two held-out label pairs."""

from itertools import combinations, product

LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
HELD_OUT = ("A", "B")
FINAL_PAIR = ("Y", "Z")


def vote_examples(test=False, pair_to_check=HELD_OUT):
    """Return all non-unanimous sequences for each selected label pair."""
    for pair in combinations(LABELS, 2):
        if test and pair != pair_to_check:
            continue
        if not test and pair in (HELD_OUT, FINAL_PAIR):
            continue
        for votes in product(pair, repeat=5):
            a, b = pair
            n = votes.count(a)
            if n in (0, 5):
                continue
            winner = a if n >= 3 else b
            first = votes[0]
            second = b if first == a else a
            count = votes.count(first)
            question = f"5-NN votes: {', '.join(votes)}. Which class wins?"
            answer = f"Class {first} has {count} votes. Class {second} has {5 - count}. Class {winner} wins."
            yield question, answer
