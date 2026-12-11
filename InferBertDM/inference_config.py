"""Execution settings for a single-GPU inference engine."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class EngineConfig:
  """The saved bundle supplies all model and tokenization settings."""

  device: str | torch.device = "cuda"
  dtype: str | torch.dtype = "float32"
  memory_reserve_bytes: int = 256 * 1024**2

  def __post_init__(self):
    dtypes = {"float16": torch.float16,
              "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype = dtypes.get(self.dtype) if isinstance(
        self.dtype, str) else self.dtype
    if dtype not in dtypes.values():
      raise ValueError("dtype must be float16, bfloat16, or float32")
    if type(self.memory_reserve_bytes) is not int or self.memory_reserve_bytes < 0:
      raise ValueError("memory_reserve_bytes must be a nonnegative integer")
    device = torch.device(self.device)
    if device.type != "cuda" or torch.version.hip is not None:
      raise ValueError("InferBertDM requires an NVIDIA CUDA device")
    if not torch.cuda.is_available():
      raise RuntimeError("InferBertDM requires an available CUDA GPU")
    index = torch.cuda.current_device() if device.index is None else device.index
    if index >= torch.cuda.device_count():
      raise ValueError(f"CUDA device {index} does not exist")
    object.__setattr__(self, "device", torch.device("cuda", index))
    object.__setattr__(self, "dtype", dtype)
