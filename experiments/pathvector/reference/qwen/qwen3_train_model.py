"""Qwen3-8B architecture for fixed-shape FSDP training with random weights.

Dimensions and initialization are from the Qwen3-8B model configuration.
This workload uses PyTorch SDPA and runs without a model download.
"""

import torch
from torch import nn
from torch.nn import functional as F


QWEN3_8B = {
    'architecture': 'Qwen3-8B',
    'width': 4096,
    'heads': 32,
    'kv_heads': 8,
    'head_dim': 128,
    'layers': 36,
    'intermediate': 12288,
    'vocab': 151936,
    'rms_epsilon': 1e-6,
    'rope_theta': 1000000.0,
    'sequence': 1024,
}


def linear(in_features, out_features, device):
    layer = nn.Linear(in_features, out_features, bias=False, device='meta')
    layer.to_empty(device=device)
    nn.init.normal_(layer.weight, std=0.02)
    return layer


class RMSNorm(nn.Module):
    def __init__(self, width, epsilon, device):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, device=device))
        self.epsilon = epsilon

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.epsilon)).to(x.dtype) * self.weight


def rotary(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


class DecoderBlock(nn.Module):
    def __init__(self, config, device):
        super().__init__()
        width, head_dim = config['width'], config['head_dim']
        self.head_dim = head_dim
        self.groups = config['heads'] // config['kv_heads']
        q_size, kv_size = config['heads'] * head_dim, config['kv_heads'] * head_dim
        self.query = linear(width, q_size, device)
        self.key = linear(width, kv_size, device)
        self.value = linear(width, kv_size, device)
        self.project = linear(q_size, width, device)
        self.q_norm = RMSNorm(head_dim, config['rms_epsilon'], device)
        self.k_norm = RMSNorm(head_dim, config['rms_epsilon'], device)
        self.attention_norm = RMSNorm(width, config['rms_epsilon'], device)
        self.mlp_norm = RMSNorm(width, config['rms_epsilon'], device)
        intermediate = config['intermediate']
        self.gate = linear(width, intermediate, device)
        self.up = linear(width, intermediate, device)
        self.down = linear(intermediate, width, device)

    def forward(self, x, cos, sin):
        batch, sequence, _ = x.shape
        normalized = self.attention_norm(x)
        q = self.q_norm(self.query(normalized).unflatten(-1, (-1, self.head_dim))).transpose(1, 2)
        k = self.k_norm(self.key(normalized).unflatten(-1, (-1, self.head_dim))).transpose(1, 2)
        v = self.value(normalized).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
        q = rotary(q, cos, sin)
        k = rotary(k, cos, sin).repeat_interleave(self.groups, dim=1)
        v = v.repeat_interleave(self.groups, dim=1)
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.project(attention.transpose(1, 2).reshape(batch, sequence, -1))
        normalized = self.mlp_norm(x)
        gated = F.silu(self.gate(normalized)) * self.up(normalized)
        output = x + self.down(gated)
        return output


class Qwen3Decoder(nn.Module):
    def __init__(self, config, device, wrap_block):
        super().__init__()
        width, vocab = config['width'], config['vocab']
        self.embedding = nn.Embedding(vocab, width, device='meta').to_empty(device=device)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.norm = RMSNorm(width, config['rms_epsilon'], device)
        self.head = linear(width, vocab, device)
        self.parameter_count = sum(p.numel() for p in self.parameters())
        self.blocks = nn.ModuleList()
        for index in range(config['layers']):
            layer = DecoderBlock(config, device)
            layer.trace_index = index + 1
            self.parameter_count += sum(p.numel() for p in layer.parameters())
            self.blocks.append(wrap_block(layer))
        # Position frequencies are shared across the 36 decoder blocks.
        dims = torch.arange(0, config['head_dim'], 2, device=device, dtype=torch.float32)
        inverse = config['rope_theta'] ** (-dims / config['head_dim'])
        positions = torch.arange(config['sequence'], device=device, dtype=torch.float32)
        phase = torch.outer(positions, inverse).repeat(1, 2)
        self.register_buffer('cos', phase.cos(), persistent=False)
        self.register_buffer('sin', phase.sin(), persistent=False)

    def forward(self, tokens):
        x = self.embedding(tokens)
        sequence = tokens.size(1)
        cos, sin = self.cos[:sequence].to(x.dtype), self.sin[:sequence].to(x.dtype)
        for index, layer in enumerate(self.blocks, 1):
            x = layer(x, cos, sin)
        x = self.norm(x)
        logits = self.head(x)
        return logits
