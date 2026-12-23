"""Problem 3. Reuse the completed baseline wherever the experiment is unchanged."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model import (CausalSelfAttention, MLP, causal_lm_loss, generate, get_batch,
                   select_next_token, train_step)
from model_refined_config import GPTConfig


def normalization(config):
    # Both norms use the same epsilon. RMSNorm has a scale and no bias.
    norm = nn.RMSNorm if config.changes.rms_norm else nn.LayerNorm
    return norm(config.n_embd, eps=1e-5)


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.n_embd
        # Match 2 * d * (4d) with 3 * d * hidden, rounded to a multiple of 8.
        hidden = 8 * (d // 3)
        self.gate_value = nn.Linear(d, 2 * hidden)
        self.c_proj = nn.Linear(hidden, d)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        gate, value = self.gate_value(x).chunk(2, dim=-1)
        return self.dropout(self.c_proj(F.silu(gate) * value))


class RotaryAttention(CausalSelfAttention):
    """Rotate adjacent query/key coordinates. Values keep their original basis."""
    def __init__(self, config):
        super().__init__(config)
        if self.head_dim % 2:
            raise ValueError("RoPE requires an even head dimension")
        exponents = torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim
        angles = torch.outer(torch.arange(config.block_size).float(), 10000.0 ** (-exponents))
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def rotate(self, x):
        length = x.size(-2)
        cos, sin = self.cos[:length], self.sin[:length]
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = (t.reshape(batch, length, self.n_head, self.head_dim).transpose(1, 2)
                   for t in self.c_attn(x).chunk(3, dim=-1))
        scores = self.rotate(q) @ self.rotate(k).transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)
        mask = self.causal_mask[:, :, :length, :length]
        weights = self.attn_dropout(scores.masked_fill(~mask, float("-inf")).softmax(dim=-1))
        out = (weights @ v).transpose(1, 2).reshape(batch, length, width)
        return self.resid_dropout(self.c_proj(out))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pre_norm = config.changes.pre_norm
        self.ln_1 = normalization(config)
        self.attn = RotaryAttention(config) if config.changes.rope else CausalSelfAttention(config)
        self.ln_2 = normalization(config)
        self.mlp = SwiGLU(config) if config.changes.swiglu else MLP(config)

    def forward(self, x):
        if self.pre_norm:
            # The residual path bypasses both normalization and the sublayer.
            x = x + self.attn(self.ln_1(x))
            return x + self.mlp(self.ln_2(x))
        x = self.ln_1(x + self.attn(x))
        return self.ln_2(x + self.mlp(x))


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = None if config.changes.rope else nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        # In a pre-norm stack the last residual sum still needs normalization.
        self.ln_f = normalization(config) if config.changes.pre_norm else nn.Identity()
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.wte.weight
        for name, parameter in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(parameter, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, idx):
        x = self.wte(idx)
        if self.wpe is not None:
            positions = torch.arange(idx.size(1), device=idx.device)
            x = x + self.wpe(positions)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def generate(self, idx, max_new_tokens, temperature=0.0, top_k=None, generator=None):
        return generate(self, idx, max_new_tokens, temperature, top_k, generator)
