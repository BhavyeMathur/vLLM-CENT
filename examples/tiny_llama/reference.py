"""Check the compiled model with ordinary PyTorch arithmetic.

This reference shares model weights, but calls no ALOI kernels and does not
read compiler IR. Separate attention and rotary calculations make it useful
for detecting errors in custom operations as well as in compiler lowering.
"""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from examples.llama_70b.model import LlamaDecoderLayer

from .model import TinyLlama

__all__ = ["reference_forward"]


def reference_forward(
    model: TinyLlama, token_ids: Tensor, positions: Tensor, *caches: Tensor
) -> tuple[Tensor, ...]:
    """Calculate logits and updated caches without calling the compiler.

    Args:
        model: Supplies weights and model dimensions, not its ``forward``.
        token_ids: Vocabulary IDs with shape ``(batch, 1)``.
        positions: Last occupied cache position for each new token.
        caches: Key then value cache for each layer, in layer order.

    Returns:
        Logits, followed by updated caches in the input order. Input caches
        are preserved so the compiled execution can use the same values.
    """
    hidden = F.embedding(token_ids, model.embed_tokens.weight)
    updated: list[Tensor] = []
    for index, layer in enumerate(model.layers):
        hidden, keys, values = _layer(
            layer, hidden, positions, caches[2 * index], caches[2 * index + 1]
        )
        updated.extend((keys, values))
    normalized = F.rms_norm(
        hidden,
        (model.config.hidden_size,),
        model.norm.weight,
        model.config.rms_norm_eps,
    )
    logits = F.linear(normalized, model.lm_head.weight)
    return (logits, *updated)


def _layer(
    layer: LlamaDecoderLayer,
    hidden: Tensor,
    positions: Tensor,
    keys: Tensor,
    values: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Evaluate one decoder layer with explicit PyTorch tensor operations.

    Args:
        layer: Source of this layer's projection and normalization weights.
        hidden: Incoming hidden states, in batch/token/hidden order.
        positions: Position at which to write each new key and value.
        keys: Existing key cache, in batch/context/head/element order.
        values: Existing value cache, in the same order as ``keys``.

    Returns:
        New hidden states and copies of both caches with new rows written.
    """
    config = layer.config
    batch, tokens, _ = hidden.shape
    normalized = F.rms_norm(
        hidden,
        (config.hidden_size,),
        layer.input_layernorm.weight,
        config.rms_norm_eps,
    )
    attention = layer.self_attn
    q = F.linear(normalized, attention.q_proj.weight).reshape(
        batch, tokens, config.num_attention_heads, config.head_dim
    )
    k = F.linear(normalized, attention.k_proj.weight).reshape(
        batch, tokens, config.num_key_value_heads, config.head_dim
    )
    v = F.linear(normalized, attention.v_proj.weight).reshape(k.shape)

    frequencies = config.rope_theta ** (
        -torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim
    )
    angles = positions[..., None].float() * frequencies
    angles = torch.cat((angles, angles), dim=-1).unsqueeze(2)
    q = q * angles.cos() + _rotate_half(q) * angles.sin()
    k = k * angles.cos() + _rotate_half(k) * angles.sin()

    keys, values = keys.clone(), values.clone()
    for request in range(batch):
        keys[request, positions[request]] = k[request]
        values[request, positions[request]] = v[request]
    # Each KV head serves a consecutive group of query heads. Move heads
    # ahead of tokens to express attention as two ordinary matrix products.
    repeats = config.num_attention_heads // config.num_key_value_heads
    expanded_keys = keys.repeat_interleave(repeats, dim=2).transpose(1, 2)
    expanded_values = values.repeat_interleave(repeats, dim=2).transpose(1, 2)
    scores = q.transpose(1, 2) @ expanded_keys.transpose(-1, -2)
    probabilities = torch.softmax(scores * config.head_dim**-0.5, dim=-1)
    context = (probabilities @ expanded_values).transpose(1, 2).reshape(hidden.shape)
    hidden = hidden + F.linear(context, attention.o_proj.weight)
    normalized = F.rms_norm(
        hidden,
        (config.hidden_size,),
        layer.post_attention_layernorm.weight,
        config.rms_norm_eps,
    )
    gate = F.silu(F.linear(normalized, layer.mlp.gate_proj.weight))
    up = F.linear(normalized, layer.mlp.up_proj.weight)
    return hidden + F.linear(gate * up, layer.mlp.down_proj.weight), keys, values


def _rotate_half(value: Tensor) -> Tensor:
    """Rotate pairs between the first and second halves of each head.

    Args:
        value: Head vectors whose last dimension has even length.

    Returns:
        ``(-second_half, first_half)`` along the last dimension.
    """
    first, second = value.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)
