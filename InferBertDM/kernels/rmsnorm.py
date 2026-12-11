"""Learned RMS normalization over the hidden dimension."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm(x, weight, mask, out, length, x_batch, x_token, x_col, weight_col,
             mask_batch, mask_token, eps, WIDTH: tl.constexpr,
             MASK_PADDING: tl.constexpr, BLOCK: tl.constexpr):
  row = tl.program_id(0).to(tl.int64)
  batch, token = row // length, row % length
  cols = tl.arange(0, BLOCK)
  values = tl.load(x + batch * x_batch + token * x_token + cols * x_col,
                   mask=cols < WIDTH, other=0).to(tl.float32)
  scale = tl.load(weight + cols * weight_col, mask=cols <
                  WIDTH, other=0).to(tl.float32)
  inv_rms = tl.rsqrt(tl.sum(values * values, axis=0) / WIDTH + eps)
  normalized = values * inv_rms * scale
  if MASK_PADDING:
    active = tl.load(mask + batch * mask_batch + token * mask_token)
    normalized = tl.where(active, normalized, 0.0)
  tl.store(out + row * WIDTH + cols, normalized, mask=cols < WIDTH)


def rmsnorm(x, weight, eps, attention_mask=None):
  """Normalize each [batch, length, width] row using an FP32 reduction."""
  batch, length, width = x.shape
  if weight.shape != (width,):
    raise ValueError("RMSNorm weight must match the hidden width")
  if attention_mask is not None and attention_mask.shape != (batch, length):
    raise ValueError(
        "RMSNorm mask must match the batch and sequence dimensions")
  out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
  mask_strides = attention_mask.stride() if attention_mask is not None else (0, 0)
  with torch.cuda.device(x.device):
    _rmsnorm[(batch * length,)](
        x, weight, attention_mask, out, length, *x.stride(), weight.stride(0),
        *mask_strides, eps, width, attention_mask is not None, triton.next_power_of_2(width))
  return out
