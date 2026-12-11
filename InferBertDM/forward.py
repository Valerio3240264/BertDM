"""Numerical inference using the tensor names in a saved BertDM bundle."""

from .kernels.attention import group_attention
from .kernels.block_ops import gated_activation, residual_add
from .kernels.choices import choice_outputs, pool_choices
from .kernels.embedding import embedding
from .kernels.matmul import linear
from .kernels.rmsnorm import rmsnorm
from .kernels.rope import apply_rope


def _encoder_block(x, weights, prefix, config, batch, rope_table):
    norm = rmsnorm(x, weights[prefix + "attention_norm.weight"], config.norm_eps)
    qkv = linear(norm, weights[prefix + "qkv.weight"])
    del norm
    q, k, v = apply_rope(qkv, batch["position_ids"], rope_table, config.num_attention_heads)
    attended = group_attention(q, k, v, batch["choice_group_ids"])
    del qkv, q, k, v
    x = residual_add(x, linear(attended, weights[prefix + "wo.weight"]))
    del attended

    norm = rmsnorm(x, weights[prefix + "ffn_norm.weight"], config.norm_eps)
    projected = linear(norm, weights[prefix + "ffn.w12.weight"])
    del norm
    gate, value = projected.chunk(2, dim=-1)
    activated = gated_activation(gate, value)
    del projected, gate, value
    return residual_add(x, linear(activated, weights[prefix + "ffn.w3.weight"]),
                        batch["attention_mask"])


def forward_batch(weights, backbone, rope_table, batch, choice_offsets, temperature):
    """Run one padded batch on the engine's current CUDA device and stream."""
    x = embedding(batch["input_ids"], weights["backbone.encoder.weight"], batch["attention_mask"])
    for index in range(backbone.num_hidden_layers):
        x = _encoder_block(x, weights, f"backbone.transformer_encoder.{index}.",
                           backbone, batch, rope_table)
    x = rmsnorm(x, weights["backbone.layer_norm.weight"], backbone.norm_eps, batch["attention_mask"])
    pooled = pool_choices(x, batch["choice_content_mask"], choice_offsets)
    del x
    gate = linear(pooled, weights["head.gate.weight"], weights["head.gate.bias"])
    value = linear(pooled, weights["head.value.weight"], weights["head.value.bias"])
    scores = linear(gated_activation(gate, value), weights["head.out.weight"]).squeeze(-1)
    return choice_outputs(scores, batch["valid_choice_mask"], temperature)
