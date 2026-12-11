"""Strided Triton matrix multiplication for projections and attention."""

import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(
    left, right, output, bias,
    rows, cols, inner, heads,
    left_batch_stride, left_head_stride, left_row_stride, left_inner_stride,
    right_batch_stride, right_head_stride, right_inner_stride, right_col_stride,
    out_batch_stride, out_head_stride, out_row_stride, out_col_stride,
    bias_stride, HAS_BIAS: tl.constexpr, TILE: tl.constexpr,
):
  tile_id = tl.program_id(0).to(tl.int64)
  col_tiles = tl.cdiv(cols, TILE)
  tiles_per_matrix = tl.cdiv(rows, TILE) * col_tiles
  matrix_id = tile_id // tiles_per_matrix
  batch_id = matrix_id // heads
  head_id = matrix_id % heads
  row = ((tile_id % tiles_per_matrix) // col_tiles) * TILE + tl.arange(0, TILE)
  col = (tile_id % col_tiles) * TILE + tl.arange(0, TILE)
  depth = tl.arange(0, TILE)

  left += batch_id * left_batch_stride + head_id * left_head_stride
  right += batch_id * right_batch_stride + head_id * right_head_stride
  output += batch_id * out_batch_stride + head_id * out_head_stride
  accumulator = tl.full((TILE, TILE), 0, tl.float32)
  for block in range(tl.cdiv(inner, TILE)):
    k = block * TILE + depth
    a = tl.load(left + row[:, None] * left_row_stride + k[None, :] * left_inner_stride,
                mask=(row[:, None] < rows) & (k[None, :] < inner), other=0)
    b = tl.load(right + k[:, None] * right_inner_stride + col[None, :] * right_col_stride,
                mask=(k[:, None] < inner) & (col[None, :] < cols), other=0)
    # Attention probabilities are FP32, even when V has reduced precision.
    accumulator = tl.dot(a, b.to(a.dtype), accumulator, input_precision="ieee")

  if HAS_BIAS:
    bias_value = tl.load(bias + col * bias_stride, mask=col < cols, other=0)
    accumulator += bias_value.to(tl.float32)[None, :]
  tl.store(output + row[:, None] * out_row_stride + col[None, :] * out_col_stride,
           accumulator, mask=(row[:, None] < rows) & (col[None, :] < cols))


def _batched_matmul_into(left, right, output, bias=None):
  """Multiply [B,H,M,K] by [B,H,K,N] into a caller-owned strided output.

  Singleton leading axes broadcast. All tensors are views on the active GPU.
  The left operand determines the product precision, with FP32 accumulation.
  """
  batch, heads, rows, cols = output.shape
  tile = 32
  grid = (batch * heads * triton.cdiv(rows, tile) * triton.cdiv(cols, tile),)
  _matmul_kernel[grid](
      left, right, output, bias, rows, cols, left.shape[-1], heads,
      left.stride(0) if left.shape[0] > 1 else 0,
      left.stride(1) if left.shape[1] > 1 else 0, left.stride(
          2), left.stride(3),
      right.stride(0) if right.shape[0] > 1 else 0,
      right.stride(1) if right.shape[1] > 1 else 0, right.stride(
          2), right.stride(3),
      *output.stride(), bias.stride(0) if bias is not None else 0,
      HAS_BIAS=bias is not None, TILE=tile,
  )


def linear(x, weight, bias=None):
  """Compute x @ weight.T + bias for [M,K] or [B,M,K] inputs."""
  if x.ndim not in (2, 3) or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
    raise ValueError("linear expects [M,K] or [B,M,K] input and [N,K] weights")
  if not x.is_cuda or weight.device != x.device or weight.dtype != x.dtype:
    raise ValueError("Input and weights must share a CUDA device and dtype")
  if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
    raise ValueError("Unsupported linear input dtype")
  if bias is not None and (bias.shape != (weight.shape[0],) or bias.device != x.device
                           or bias.dtype != x.dtype):
    raise ValueError("Bias must match output width, device and dtype")
  output = x.new_empty((*x.shape[:-1], weight.shape[0]))
  if output.numel():
    batched_x = x.unsqueeze(0) if x.ndim == 2 else x
    batched_output = output.unsqueeze(0) if output.ndim == 2 else output
    with torch.cuda.device(x.device):
      _batched_matmul_into(batched_x.unsqueeze(1), weight.T[None, None, :, :],
                           batched_output.unsqueeze(1), bias)
  return output
