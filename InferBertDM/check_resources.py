"""Estimate GPU capacity for the engine's dense, layer-at-a-time forward pass."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from bertdm._vendor.neobert import NeoBERTConfig
from bertdm.config import DecisionConfig
from bertdm.model import DecisionEncoder, DecisionModel

from .inference_config import EngineConfig


@dataclass(frozen=True)
class ModelResources:
  decision: DecisionConfig
  backbone: NeoBERTConfig
  ffn_width: int
  element_bytes: int
  resident_bytes: int


@dataclass(frozen=True)
class ResourceReport:
  """Byte counts describe device tensors. The reserve is additional headroom."""

  fit: bool
  max_input_tokens: int
  batch_size: int
  sequence_length: int
  max_choices: int
  resident_bytes: int
  workspace_bytes: int
  estimated_peak_bytes: int
  free_device_bytes: int
  available_device_bytes: int
  memory_reserve_bytes: int


def _device_memory(device):
  free, _ = torch.cuda.mem_get_info(device)
  stats = torch.cuda.memory_stats(device)
  # The driver reports PyTorch's cached blocks as occupied. Count fully idle
  # segments; exclude delayed frees and idle pieces trapped in split segments.
  cached = (stats.get("reserved_bytes.all.current", 0)
            - stats.get("active_bytes.all.current", 0)
            - stats.get("inactive_split_bytes.all.current", 0))
  return free, free + max(0, cached)


def available_device_bytes(device):
  """Estimated allocatable CUDA bytes, including this process's idle cache."""
  return _device_memory(device)[1]


def model_resources(bundle, config):
  """Validate the saved tensor manifest on CPU without materializing weights."""
  directory = Path(bundle)
  payload = json.loads((directory / "config.json").read_text(encoding="utf-8"))
  decision = DecisionConfig(**payload["decision"])
  if payload["backbone"].get("model_type") != "neobert":
    raise ValueError("InferBertDM requires a saved NeoBERT decision bundle")
  backbone = NeoBERTConfig.from_dict(payload["backbone"])
  for key in ("hidden_size", "num_attention_heads", "num_hidden_layers", "intermediate_size"):
    size = getattr(backbone, key)
    if type(size) is not int or size <= 0:
      raise ValueError(f"Invalid backbone dimension: {key}")
  # The reference model declares the exact expected keys and shapes (including
  # scoring biases and the actual rounded SwiGLU width). Meta tensors have no storage.
  with torch.device("meta"):
    model = DecisionModel(DecisionEncoder(backbone), decision)
  expected = model.state_dict()
  with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as weights:
    actual = set(weights.keys())
    if actual != expected.keys():
      missing = sorted(expected.keys() - actual)
      unexpected = sorted(actual - expected.keys())
      raise ValueError(
          f"Incompatible weights: missing={missing}, unexpected={unexpected}")
    for name, tensor in expected.items():
      entry = weights.get_slice(name)
      if tuple(entry.get_shape()) != tuple(tensor.shape):
        raise ValueError(
            f"{name}: expected {tuple(tensor.shape)}, found {entry.get_shape()}")
      if entry.get_dtype() not in ("F16", "BF16", "F32", "F64"):
        raise ValueError(
            f"{name}: unsupported weight dtype {entry.get_dtype()}")
  element_bytes = torch.finfo(config.dtype).bits // 8
  weight_bytes = sum(tensor.numel()
                     for tensor in expected.values()) * element_bytes
  # RoPE stores both real and imaginary components in float32.
  rope_bytes = decision.max_length * backbone.dim_head * 4
  ffn_width = model.backbone.transformer_encoder[0].ffn.w3.in_features
  return ModelResources(decision, backbone, ffn_width, element_bytes, weight_bytes + rope_bytes)


def _workspace_bytes(model, batch_size, length, choices):
  tokens = batch_size * length
  slots = batch_size * choices
  hidden = tokens * model.backbone.hidden_size * model.element_bytes
  # IDs, positions and groups are int64. Padding and choice-content masks are
  # booleans. Valid slots, int64 choice offsets [B,C+1] and temperature also live on GPU.
  inputs = tokens * (3 * 8 + 2) + slots + (slots + batch_size) * 8 + 8
  # Residual, normalized input, packed QKV, rotated Q/K, and outputs. The
  # fp32 score tensor is overwritten by probabilities before multiplying by V.
  scores = batch_size * model.backbone.num_attention_heads * length * length * 4
  attention = 9 * hidden + scores
  # Residual/norm/projection outputs, packed gate/value and gated activation.
  ffn = 4 * hidden + 3 * tokens * model.ffn_width * model.element_bytes
  # Final hidden state and pooled vectors, gate/value activations and the
  # per-choice logits, probabilities and reductions awaiting transfer to CPU.
  pooled = slots * model.backbone.hidden_size * model.element_bytes
  head = slots * model.decision.head_width * model.element_bytes
  scoring = 2 * hidden + 2 * pooled + 4 * head + slots * 32 + batch_size * 8
  return inputs + max(attention, ffn, scoring)


def _minimum_length(choices):
  # CLS, two shared SEP, a question token, plus content and SEP per choice.
  return 4 + 2 * choices


def check_resources(bundle, config=None, *, batch_size=1, sequence_length=None, max_choices=4):
  """Pre-load capacity for a padded batch; max_input_tokens is per example at B,C."""
  config = EngineConfig() if config is None else config
  model = model_resources(bundle, config)
  if type(batch_size) is not int or batch_size <= 0:
    raise ValueError("batch_size must be a positive integer")
  if type(max_choices) is not int or max_choices < 2:
    raise ValueError("max_choices must be an integer of at least two")
  if sequence_length is None:
    sequence_length = model.decision.max_length
  if type(sequence_length) is not int or sequence_length <= 0:
    raise ValueError("sequence_length must be a positive integer")

  free, available_device = _device_memory(config.device)
  available = available_device - config.memory_reserve_bytes - model.resident_bytes
  minimum = _minimum_length(max_choices)
  low, high = minimum, model.decision.max_length
  maximum = 0
  while low <= high:
    length = (low + high) // 2
    if _workspace_bytes(model, batch_size, length, max_choices) <= available:
      maximum = length
      low = length + 1
    else:
      high = length - 1
  workspace = _workspace_bytes(model, batch_size, sequence_length, max_choices)
  return ResourceReport(
      fit=minimum <= sequence_length <= maximum,
      max_input_tokens=maximum, batch_size=batch_size, sequence_length=sequence_length,
      max_choices=max_choices, resident_bytes=model.resident_bytes, workspace_bytes=workspace,
      estimated_peak_bytes=model.resident_bytes + workspace, free_device_bytes=free,
      available_device_bytes=available_device,
      memory_reserve_bytes=config.memory_reserve_bytes)


def can_fit_encoded_batch(model, config, encoded_examples):
  """Estimate a list of encoded examples or an already-collated batch by shape."""
  if not encoded_examples:
    raise ValueError("Cannot check an empty batch")
  if isinstance(encoded_examples, Mapping):
    ids = encoded_examples["input_ids"]
    valid = encoded_examples["valid_choice_mask"]
    if ids.ndim != 2 or valid.ndim != 2 or not ids.shape[0] or ids.shape[0] != valid.shape[0]:
      raise ValueError(
          "Collated capacity checks require [B,L] IDs and [B,C] valid slots")
    batch_size, length = ids.shape
    choices = valid.shape[1]
  else:
    batch_size = len(encoded_examples)
    length = max(len(example["input_ids"]) for example in encoded_examples)
    choices = max(len(example["valid_choice_mask"])
                  for example in encoded_examples)
  if length > model.decision.max_length or choices < 2 or length < _minimum_length(choices):
    return False
  workspace = _workspace_bytes(model, batch_size, length, choices)
  return workspace + config.memory_reserve_bytes <= available_device_bytes(config.device)
