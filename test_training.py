"""Run with python -m unittest. No trained weights are required."""

import unittest
from pathlib import Path

import torch

from model import Config, MiniGPT
from tokens import normalize, prompt_ids, tokenizer
from train import IGNORE, SMALL, qa_row, read_pairs
from votes import FINAL_PAIR, HELD_OUT, vote_examples


class TrainingTests(unittest.TestCase):
    def test_causal_attention(self):
        model = MiniGPT(
            Config(vocab_size=257, context=8, width=16, heads=2, layers=2)
        ).eval()
        inputs = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 7]])
        with torch.inference_mode():
            logits = model(inputs)
        torch.testing.assert_close(logits[0, :3], logits[1, :3])

    def test_answer_targets(self):
        for config in (SMALL, Config()):
            enc = tokenizer(config.vocab_size)
            for q, a in read_pairs(Path(__file__).parent / "data"):
                x, y = qa_row(q, a, enc, config.context)
                start = len(prompt_ids(enc, q)) - 1
                self.assertEqual(x.shape, y.shape)
                self.assertTrue((y[:start] == IGNORE).all())
                self.assertEqual(y[-1], enc.eot_token)
                self.assertEqual(enc.decode(y[start:-1].tolist()), " " + a)
                torch.testing.assert_close(x[start + 1 :], y[start:-1])

    def test_split_and_majorities(self):
        from collections import Counter

        train = list(vote_examples()) + read_pairs(Path(__file__).parent / "data")
        questions = {normalize(q) for q, _ in train}
        targets = {a for _, a in train}
        for pair in (HELD_OUT, FINAL_PAIR):
            test = list(vote_examples(True, pair))
            self.assertEqual(len(set(test)), 30)
            for q, a in test:
                self.assertNotIn(normalize(q), questions)
                self.assertNotIn(a, targets)
                labels = q.split(": ")[1].split(".")[0].split(", ")
                counts = Counter(labels)
                self.assertEqual(set(counts), set(pair))
                for label, n in counts.items():
                    self.assertIn(f"Class {label} has {n}", a)
                self.assertTrue(
                    a.endswith(f"Class {counts.most_common(1)[0][0]} wins.")
                )


if __name__ == "__main__":
    unittest.main()
