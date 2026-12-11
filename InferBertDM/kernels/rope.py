"""Adjacent-pair rotary embeddings for NeoBERT's per-head QKV projection."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _rope_table(out, HEAD_DIM: tl.constexpr, BLOCK: tl.constexpr):
  position = tl.program_id(0)
  pair = tl.arange(0, BLOCK)
  exponent = (2 * pair).to(tl.float32) / HEAD_DIM
  frequency = tl.div_rn(1.0, libdevice.pow(10000.0, exponent))
  angle = position.to(tl.float32) * frequency
  offset = position.to(tl.int64) * HEAD_DIM + 2 * pair
  tl.store(out + offset, libdevice.cos(angle), mask=pair < HEAD_DIM // 2)
  tl.store(out + offset + 1, libdevice.sin(angle), mask=pair < HEAD_DIM // 2)


def make_rope_table(max_length, head_dim, device):
  """Build the FP32 cosine and sine lookup table once when loading the engine."""
  if max_length < 1 or head_dim < 2 or head_dim % 2:
    raise ValueError(
        "RoPE needs a positive length and a positive even head dimension")
  table = torch.empty((max_length, head_dim // 2, 2),
                      dtype=torch.float32, device=device)
  with torch.cuda.device(table.device):
    _rope_table[(max_length,)](table, head_dim,
                               triton.next_power_of_2(head_dim // 2))
  return table


@triton.jit
def _rotate_pairs(source, dest, stride, pair, cosine, sine, active):
  real = tl.load(source + 2 * pair * stride,
                 mask=active, other=0).to(tl.float32)
  imag = tl.load(source + (2 * pair + 1) * stride,
                 mask=active, other=0).to(tl.float32)
  tl.store(dest + 2 * pair, real * cosine - imag * sine, mask=active)
  tl.store(dest + 2 * pair + 1, real * sine + imag * cosine, mask=active)


@triton.jit
def _apply_rope(qkv, positions, table, q, k, length, qkv_batch, qkv_token,
                qkv_head, qkv_col, pos_batch, pos_token, table_length, HEADS: tl.constexpr,
                HEAD_DIM: tl.constexpr, BLOCK: tl.constexpr):
  row = tl.program_id(0).to(tl.int64)
  head = tl.program_id(1)
  batch, token = row // length, row % length
  position = tl.load(positions + batch * pos_batch + token * pos_token)
  pair = tl.arange(0, BLOCK)
  active = pair < HEAD_DIM // 2
  valid_position = (position >= 0) & (position < table_length)
  tl.device_assert(valid_position, "Position ID outside RoPE table")
  frequencies = table + position * HEAD_DIM + 2 * pair
  cosine = tl.load(frequencies, mask=active & valid_position, other=0)
  sine = tl.load(frequencies + 1, mask=active & valid_position, other=0)
  source = qkv + batch * qkv_batch + token * qkv_token + head * qkv_head
  dest_offset = (row * HEADS + head) * HEAD_DIM
  _rotate_pairs(source, q + dest_offset, qkv_col, pair, cosine, sine, active)
  _rotate_pairs(source + HEAD_DIM * qkv_col, k + dest_offset,
                qkv_col, pair, cosine, sine, active)


def apply_rope(qkv, position_ids, table, num_heads):
  """Return contiguous rotated Q/K and a view of the original V, each [B,L,H,D]."""
  batch, length, width = qkv.shape
  if num_heads <= 0 or width % (3 * num_heads):
    raise ValueError("Projection width must contain a Q/K/V triple per head")
  head_dim = width // (3 * num_heads)
  if head_dim % 2 or table.shape[1:] != (head_dim // 2, 2) or not table.is_contiguous():
    raise ValueError(
        "RoPE table must contain contiguous cosine/sine pairs for each head")
  if position_ids.shape != (batch, length) or length > table.shape[0]:
    raise ValueError(
        "Position IDs must match the input length and fit the RoPE table")
  packed = qkv.view(batch, length, num_heads, 3 * head_dim)
  q = torch.empty((batch, length, num_heads, head_dim),
                  device=qkv.device, dtype=qkv.dtype)
  k = torch.empty_like(q)
  with torch.cuda.device(qkv.device):
    _apply_rope[(batch * length, num_heads)](
        packed, position_ids, table, q, k, length, *packed.stride(),
        *position_ids.stride(), table.shape[0], num_heads, head_dim,
        triton.next_power_of_2(head_dim // 2))
  return q, k, packed[..., 2 * head_dim:]
