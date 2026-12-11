"""Dense multi-head attention with BertDM's asymmetric choice mask."""

import torch
import triton
import triton.language as tl

from .matmul import _batched_matmul_into


@triton.jit
def _masked_softmax_kernel(scores, groups, length, heads, scale, BLOCK: tl.constexpr):
  row_id = tl.program_id(0).to(tl.int64)
  query = row_id % length
  batch = row_id // (heads * length)
  key = tl.arange(0, BLOCK)
  group_row = groups + batch * length
  query_group = tl.load(group_row + query)
  key_group = tl.load(group_row + key, mask=key < length, other=-1)

  # Shared queries read shared keys. A choice additionally reads its own group.
  # Padding gets a self-only row, with no edge from real queries to padding.
  same_choice = (query_group > 0) & (key_group == query_group)
  real_edge = (query_group >= 0) & ((key_group == 0) | same_choice)
  allowed = (key < length) & (real_edge | (
      (query_group == -1) & (key == query)))
  row_ptr = scores + row_id * length + key
  logits = tl.load(row_ptr, mask=key < length, other=0) * scale
  logits = tl.where(allowed, logits, -float("inf"))
  numerators = tl.exp(logits - tl.max(logits, axis=0))
  probabilities = numerators / tl.sum(numerators, axis=0)
  tl.store(row_ptr, probabilities, mask=key < length)


def group_attention(q, k, v, groups):
  """Return contiguous [B,L,H*D] from [B,L,H,D] tensors and [B,L] groups."""
  if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape or groups.shape != q.shape[:2]:
    raise ValueError(
        "Attention expects matching [B,L,H,D] tensors and [B,L] groups")
  if not q.is_cuda or any(t.device != q.device for t in (k, v, groups)):
    raise ValueError("All attention inputs must be on the same CUDA device")
  if (q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
          or k.dtype != q.dtype or v.dtype != q.dtype):
    raise ValueError("Q, K and V must share a supported floating dtype")
  if groups.dtype != torch.long or not groups.is_contiguous():
    raise ValueError("Token group IDs must be contiguous int64")
  batch, length, heads, dim = q.shape
  if min(batch, length, heads, dim) <= 0:
    raise ValueError("Attention dimensions must be positive")

  # Reuse the FP32 score matrix for probabilities. Permutations below are views,
  # including when V is a slice of the original per-head QKV projection.
  with torch.cuda.device(q.device):
    scores = torch.empty((batch, heads, length, length),
                         dtype=torch.float32, device=q.device)
    _batched_matmul_into(q.transpose(1, 2), k.permute(0, 2, 3, 1), scores)
    _masked_softmax_kernel[(batch * heads * length,)](
        scores, groups, length, heads, dim ** -0.5, BLOCK=triton.next_power_of_2(length),
    )
    output = q.new_empty((batch, length, heads, dim))
    _batched_matmul_into(scores, v.transpose(1, 2), output.transpose(1, 2))
  return output.view(batch, length, heads * dim)
