"""Elementwise encoder and scoring-head operations."""

import torch
import triton
import triton.language as tl


@triton.jit
def _block_op(left, right, mask, out, length, left_batch, left_token, left_col,
              right_batch, right_token, right_col, mask_batch, mask_token,
              WIDTH: tl.constexpr, GATED: tl.constexpr, MASK_PADDING: tl.constexpr,
              BLOCK: tl.constexpr):
  row = tl.program_id(0).to(tl.int64)
  batch, token = row // length, row % length
  cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
  lhs = tl.load(left + batch * left_batch + token * left_token + cols * left_col,
                mask=cols < WIDTH, other=0).to(tl.float32)
  rhs = tl.load(right + batch * right_batch + token * right_token + cols * right_col,
                mask=cols < WIDTH, other=0).to(tl.float32)
  if GATED:
    activated = (lhs * tl.sigmoid(lhs)).to(left.dtype.element_ty)
    result = activated.to(tl.float32) * rhs
  else:
    result = lhs + rhs
  if MASK_PADDING:
    active = tl.load(mask + batch * mask_batch + token * mask_token)
    result = tl.where(active, result, 0.0)
  tl.store(out + row * WIDTH + cols, result, mask=cols < WIDTH)


def _block_op_forward(left, right, gated, attention_mask):
  if left.ndim not in (2, 3) or left.shape != right.shape:
    raise ValueError("Block operations require two matching 2D or 3D tensors")
  if attention_mask is not None and attention_mask.shape != left.shape[:-1]:
    raise ValueError("Residual mask must match the input rows")
  out = torch.empty(left.shape, device=left.device, dtype=left.dtype)
  if left.ndim == 2:
    left, right = left.unsqueeze(0), right.unsqueeze(0)
    if attention_mask is not None:
      attention_mask = attention_mask.unsqueeze(0)
  batch, length, width = left.shape
  mask_strides = attention_mask.stride() if attention_mask is not None else (0, 0)
  block = min(256, triton.next_power_of_2(width))
  with torch.cuda.device(left.device):
    _block_op[(batch * length, triton.cdiv(width, block))](
        left, right, attention_mask, out, length, *left.stride(), *right.stride(),
        *mask_strides, width, gated, attention_mask is not None, block)
  return out


def gated_activation(gate, value):
  """Compute SiLU(gate) * value, including for views of a packed FFN projection."""
  return _block_op_forward(gate, value, True, None)


def residual_add(x, branch, attention_mask=None):
  """Add a residual branch and optionally zero the padding rows of the result."""
  return _block_op_forward(x, branch, False, attention_mask)
