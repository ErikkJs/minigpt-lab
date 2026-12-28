"""A decoder-only language model with fixed sinusoidal positions."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    vocab_size: int = 50_257
    context: int = 128
    width: int = 512
    heads: int = 8
    layers: int = 5
    dropout: float = 0.1

    def __post_init__(self):
        if min(self.vocab_size, self.context, self.width, self.heads, self.layers) < 1:
            raise ValueError("All model dimensions must be positive.")
        if self.width % self.heads:
            raise ValueError("The width must be divisible by the number of heads.")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be in [0, 1).")


def _positions(context: int, width: int) -> torch.Tensor:
    # Each pair of coordinates traces a sine and cosine at the same frequency.
    positions = torch.arange(context, dtype=torch.float32)[:, None]
    exponents = torch.arange(0, width, 2, dtype=torch.float32) / width
    angles = positions / (10_000**exponents)
    pairs = torch.stack((angles.sin(), angles.cos()), dim=-1)
    return pairs.flatten(1)[:, :width]


class _Block(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        width = config.width
        self.heads = config.heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        self.mlp_norm = nn.LayerNorm(width)
        self.expand = nn.Linear(width, 4 * width)
        self.reduce = nn.Linear(4 * width, width)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        qkv = self.qkv(self.attention_norm(x))
        # Attention expects one sequence per head, shaped [batch, heads, time, depth].
        qkv = qkv.view(batch, length, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            is_causal=True,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        merged = attended.transpose(1, 2).reshape(batch, length, width)
        x = x + self.dropout(self.project(merged))
        hidden = F.gelu(self.expand(self.mlp_norm(x)), approximate="tanh")
        return x + self.dropout(self.reduce(hidden))


class MiniGPT(nn.Module):
    """Predict next-token logits for each position in a batch of token IDs."""

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.token = nn.Embedding(config.vocab_size, config.width)
        self.register_buffer(
            "position", _positions(config.context, config.width), persistent=False
        )
        self.blocks = nn.Sequential(*(_Block(config) for _ in range(config.layers)))
        self.norm = nn.LayerNorm(config.width)
        self.output = nn.Linear(config.width, config.vocab_size)

        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)

        # Two residual contributions per block feed the same stream.
        residual_std = 0.02 / math.sqrt(2 * config.layers)
        for block in self.blocks:
            nn.init.normal_(block.project.weight, std=residual_std)
            nn.init.normal_(block.reduce.weight, std=residual_std)
        # Keep token vectors comparable in scale to the fixed position vectors.
        nn.init.normal_(self.token.weight, std=0.4)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("Expected token IDs shaped [batch, time].")
        length = input_ids.size(1)
        if not 1 <= length <= self.config.context:
            raise ValueError(
                f"Expected 1 to {self.config.context} tokens per sequence."
            )
        x = self.token(input_ids) + self.position[:length]
        return self.output(self.norm(self.blocks(x)))
