# MiniGPT

Train a small GPT from scratch in PyTorch to answer questions about your notes.

![MiniGPT explains k-nearest neighbors and changes its prediction when one vote changes](demo.gif)

The demo shows a 67.3M-parameter model trained on my notes from 73 lessons. Playback is slowed for readability. The [notebook](MiniGPT.ipynb) uses [40 sample notes](data/notes.md).

## Run locally

Use Python 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python train.py --cpu
python generate.py "What is a causal mask?"
python evaluate.py
```

Use `python train.py --full` for the 67.3M-parameter model. The CPU example trains a 1.65M-parameter version.

GPT-2 vocabulary from OpenAI Whisper · [MIT license](WHISPER-LICENSE.txt)
