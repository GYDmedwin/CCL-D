"""Tensor and pipeline partitions of the Qwen3 decoder used by the FSDP run."""

from functools import partial

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from qwen3_train_model import DecoderBlock, RMSNorm, linear
from tpdp_components import (
    ColumnParallelLinear,
    CopyToTensorGroup,
    ReduceFromTensorGroup,
    RowParallelLinear,
    shard,
)


def partition(world):
    """Keep each TP2 × PP2 replica on one node and distribute its DP peers."""
    if world % 4:
        raise ValueError("TP2 × PP2 requires groups of four ranks")
    replicas = [list(range(start, start + 4)) for start in range(0, world, 4)]
    tensor = [entry[i:i + 2] for entry in replicas for i in (0, 2)]
    pipeline = [entry[i::2] for entry in replicas for i in range(2)]
    data = [list(ranks) for ranks in zip(*replicas)]
    return tensor, pipeline, data


class LocalColumnLinear(ColumnParallelLinear):
    def forward(self, tensor):
        return F.linear(tensor, self.weight, self.bias)


class ParallelInputNorm(nn.Module):
    def __init__(self, norm, group):
        super().__init__()
        self.norm, self.group = norm, group

    def forward(self, tensor):
        return CopyToTensorGroup.apply(self.norm(tensor), self.group)


class TensorParallelBlock(DecoderBlock):
    def __init__(self, config, group):
        super().__init__(config, torch.device("cpu"))
        for name in ("query", "key", "value", "gate", "up"):
            setattr(self, name, LocalColumnLinear(getattr(self, name), group))
        for name in ("project", "down"):
            setattr(self, name, RowParallelLinear(getattr(self, name), group))
        for name in ("attention_norm", "mlp_norm"):
            setattr(self, name, ParallelInputNorm(getattr(self, name), group))

    def replicated_parameters(self):
        for norm in (self.attention_norm, self.mlp_norm, self.q_norm, self.k_norm):
            yield from norm.parameters()


class ParallelEmbedding(nn.Module):
    def __init__(self, vocab, width, group):
        super().__init__()
        start, end = shard(vocab, group)
        full = torch.empty(vocab, width)
        nn.init.normal_(full, std=0.02)
        self.weight = nn.Parameter(full[start:end].clone())
        self.start, self.group = start, group

    def forward(self, tokens):
        local = tokens - self.start
        outside = (local < 0) | (local >= self.weight.size(0))
        partial = F.embedding(local.masked_fill(outside, 0), self.weight)
        partial = partial.masked_fill(outside.unsqueeze(-1), 0)
        return ReduceFromTensorGroup.apply(partial, self.group)


def vocabulary_loss(logits, target, group):
    """Compute cross-entropy with two small reductions over the sharded logits."""
    scores = logits.float().flatten(0, 1)
    local_max = scores.detach().amax(dim=-1).contiguous()
    maxima = local_max.new_empty(group.size * local_max.numel())
    dist.all_gather_into_tensor(maxima, local_max, group=group.handle)
    centered = scores - maxima.view(group.size, -1).amax(dim=0).unsqueeze(-1)
    vocab_shard = scores.size(-1)
    local = target.flatten() - group.rank * vocab_shard
    outside = (local < 0) | (local >= vocab_shard)
    selected = centered.gather(1, local.masked_fill(outside, 0).unsqueeze(1)).squeeze(1)
    totals = torch.stack((centered.exp().sum(dim=1), selected.masked_fill(outside, 0)))
    exp_sum, label_score = ReduceFromTensorGroup.apply(totals, group).unbind()
    return (exp_sum.log() - label_score).mean()


class Qwen3PipelineStage(nn.Module):
    def __init__(self, config, stage, group, device):
        super().__init__()
        self.stage, self.group = stage, group
        width, vocab = config["width"], config["vocab"]
        if stage == 0:
            self.embedding = ParallelEmbedding(vocab, width, group).to(device)
        else:
            self.norm = RMSNorm(width, config["rms_epsilon"], device)
            self.head = ColumnParallelLinear(linear(width, vocab, "cpu"), group).to(device)
        self.blocks = nn.ModuleList(TensorParallelBlock(config, group).to(device)
                                    for _ in range(config["layers"] // 2))
        dim = config["head_dim"]
        inverse = config["rope_theta"] ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        positions = torch.arange(config["sequence"], dtype=torch.float32)
        phase = torch.outer(positions, inverse).repeat(1, 2)
        self.register_buffer("cos", phase.cos().to(device), persistent=False)
        self.register_buffer("sin", phase.sin().to(device), persistent=False)

    def forward(self, value):
        x = self.embedding(value).to(torch.bfloat16) if self.stage == 0 else value
        sequence = x.size(1)
        cos, sin = self.cos[:sequence].to(x.dtype), self.sin[:sequence].to(x.dtype)
        for block in self.blocks:
            x = block(x, cos, sin)
        return x if self.stage == 0 else self.head(self.norm(x))

    def loss(self, logits, target):
        return vocabulary_loss(logits, target, self.group)

    def unique_parameters(self):
        count = sum(p.numel() for p in self.parameters())
        if self.group.rank == 0:
            return count
        repeated = sum(p.numel() for block in self.blocks for p in block.replicated_parameters())
        if self.stage == 1:
            repeated += self.norm.weight.numel()
        return count - repeated

    def reduce_head_norm_gradients(self):
        # Each TP lane observes a separate subset of heads with shared Q/K norms.
        grads = [norm.weight.grad for block in self.blocks for norm in (block.q_norm, block.k_norm)]
        flattened = self.group.reduce(torch.cat([gradient.reshape(-1) for gradient in grads]))
        for gradient, summed in zip(grads, flattened.split([g.numel() for g in grads])):
            gradient.copy_(summed.view_as(gradient))


def pipeline_step(model, tokens, peer, pipeline, activation_shape, device, host_probe=None):
    """Run a two-stage 1F1B schedule, retaining at most two forward graphs."""
    process_group = pipeline.handle
    send, recv = dist.send, dist.recv
    if host_probe:
        send = partial(host_probe.call, 'pp_send', send)
        recv = partial(host_probe.call, 'pp_recv', recv)
    if model.stage == 0:
        saved = None
        for microbatch in tokens:
            with torch.autocast(device.type, dtype=torch.bfloat16):
                outgoing = model(microbatch[:, :-1])
            send(outgoing.detach().contiguous(), dst=peer, group=process_group)
            if saved is not None:
                gradient = torch.empty_like(saved)
                recv(gradient, src=peer, group=process_group)
                saved.backward(gradient)
            saved = outgoing
        gradient = torch.empty_like(saved)
        recv(gradient, src=peer, group=process_group)
        saved.backward(gradient)
        return None

    incoming = torch.empty(activation_shape, dtype=torch.bfloat16, device=device)
    recv(incoming, src=peer, group=process_group)
    total = None
    for index, microbatch in enumerate(tokens):
        incoming.requires_grad_()
        with torch.autocast(device.type, dtype=torch.bfloat16):
            loss = model.loss(model(incoming), microbatch[:, 1:]) / len(tokens)
        loss.backward()
        total = loss.detach() if total is None else total + loss.detach()
        gradient = incoming.grad.contiguous()
        if index + 1 < len(tokens):
            incoming = torch.empty(activation_shape, dtype=torch.bfloat16, device=device)
            recv(incoming, src=peer, group=process_group)
        send(gradient, dst=peer, group=process_group)
    return total
