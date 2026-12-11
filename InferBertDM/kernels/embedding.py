"""Token embedding lookup with zeroed padding rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _embedding(ids, weight, mask, out, length, ids_batch, ids_token,
               mask_batch, mask_token, vocabulary, weight_row, weight_col,
               WIDTH: tl.constexpr, BLOCK: tl.constexpr):
  row = tl.program_id(0).to(tl.int64)
  batch, token = row // length, row % length
  active = tl.load(mask + batch * mask_batch + token * mask_token)
  index = tl.load(ids + batch * ids_batch + token * ids_token)
  valid = (index >= 0) & (index < vocabulary)
  tl.device_assert(~active | valid, "Token ID outside embedding vocabulary")
  cols = tl.arange(0, BLOCK)
  values = tl.load(weight + index * weight_row + cols * weight_col,
                   mask=active & valid & (cols < WIDTH), other=0)
  tl.store(out + row * WIDTH + cols, values, mask=cols < WIDTH)


def embedding(input_ids, weight, attention_mask):
  """Gather embedding rows for a tokenized [batch, length] input."""
  batch, length = input_ids.shape
  vocabulary, width = weight.shape
  if attention_mask.shape != input_ids.shape or attention_mask.dtype != torch.bool:
    raise ValueError("Embedding requires a boolean mask matching input_ids")
  out = torch.empty((batch, length, width),
                    device=weight.device, dtype=weight.dtype)
  with torch.cuda.device(weight.device):
    _embedding[(batch * length,)](
        input_ids, weight, attention_mask, out, length, *input_ids.stride(),
        *attention_mask.stride(), vocabulary, *weight.stride(), width,
        triton.next_power_of_2(width))
  return out
