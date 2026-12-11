"""Run a saved BertDM decision bundle with the Triton inference engine."""

import math
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from bertdm.data import ExampleError
from bertdm.tokenization import DecisionCollator, DecisionTokenizer

from .check_resources import available_device_bytes, can_fit_encoded_batch, model_resources
from .inference_config import EngineConfig


def _choice_offsets(encoded, max_choices):
  """Encode the contiguous group spans as C+1 boundaries per example on the CPU."""
  rows = []
  for example in encoded:
    groups = example["choice_group_ids"]
    starts = [i for i in range(1, len(groups)) if groups[i] != groups[i - 1]]
    rows.append(starts + [len(groups)] * (max_choices + 1 - len(starts)))
  return torch.tensor(rows, dtype=torch.int64, device="cpu")


class InferenceEngine:
  """Single-GPU forward inference. The weights and RoPE table persist across calls."""

  def __init__(self, bundle, config=None):
    self.config = EngineConfig() if config is None else config
    bundle = Path(bundle)
    self.resources = model_resources(bundle, self.config)
    decision = self.resources.decision
    backbone = self.resources.backbone
    tokenizer = AutoTokenizer.from_pretrained(bundle / "tokenizer", local_files_only=True,
                                              trust_remote_code=False)
    if tokenizer.pad_token_id != backbone.pad_token_id:
      raise ValueError("Tokenizer and bundle disagree about pad_token_id")
    if any(i < 0 or i >= backbone.vocab_size for i in tokenizer.get_vocab().values()):
      raise ValueError("Tokenizer contains IDs outside the embedding table")
    self.encode = DecisionTokenizer(tokenizer, max_length=decision.max_length,
                                    supported_length=backbone.max_length,
                                    context_truncation=decision.context_truncation)
    self.collate = DecisionCollator(tokenizer.pad_token_id)

    # Keep Triton optional for reference training and static bundle inspection.
    try:
      from .forward import forward_batch
      from .kernels.rope import make_rope_table
    except ModuleNotFoundError as exc:
      if exc.name == "triton":
        raise ImportError(
            "InferBertDM requires a CUDA-compatible Triton installation") from exc
      raise
    self._forward = forward_batch
    with torch.cuda.device(self.config.device):
      available = available_device_bytes(self.config.device)
      required = self.resources.resident_bytes + self.config.memory_reserve_bytes
      if required > available:
        raise MemoryError(f"Bundle and memory reserve require {required} bytes, "
                          f"but only {available} bytes are available")
      # Transfer each tensor in the execution dtype. The header was validated
      # against the full encoder and decision head before any device allocation.
      self._weights = {}
      with safe_open(str(bundle / "model.safetensors"), framework="pt", device="cpu") as tensors:
        for name in tensors.keys():
          tensor = tensors.get_tensor(name).to(dtype=self.config.dtype)
          self._weights[name] = tensor.to(self.config.device)
      self._rope = make_rope_table(
          decision.max_length, backbone.dim_head, self.config.device)

  @classmethod
  def from_pretrained(cls, directory, config=None):
    """Load a local bundle created by DecisionPipeline.save_pretrained."""
    return cls(directory, config)

  def can_fit_batch(self, encoded_examples):
    """Estimate whether encoded examples or a collated CPU batch fit in one pass."""
    return can_fit_encoded_batch(self.resources, self.config, encoded_examples)

  def _predict_batch(self, encoded, temperature):
    with torch.device("cpu"):
      cpu_batch = self.collate(encoded)
    names = ("input_ids", "attention_mask", "position_ids", "choice_group_ids",
             "choice_content_mask", "valid_choice_mask")
    device = self.config.device
    batch = {name: cpu_batch[name].to(device) for name in names}
    offsets = _choice_offsets(
        encoded, batch["valid_choice_mask"].shape[1]).to(device)
    outputs = self._forward(self._weights, self.resources.backbone, self._rope,
                            batch, offsets, temperature)
    result = {name: tensor.cpu() for name, tensor in outputs.items()}
    if not torch.isfinite(result["logits"][result["valid_choice_mask"]]).all():
      raise FloatingPointError(
          "Nonfinite valid choice logit during Triton inference")
    return result

  @torch.inference_mode()
  def predict(self, examples, *, temperature=1.0):
    """Predict in input order and return CPU tensors padded to the largest choice count."""
    if not isinstance(temperature, (float, int)) or not math.isfinite(temperature) or temperature <= 0:
      raise ValueError("temperature must be finite and positive")
    encoded = []
    for index, example in enumerate(examples):
      try:
        row = self.encode(example)
      except ExampleError as exc:
        raise type(exc)(f"example {index}: {exc}") from exc
      row.pop("labels", None)  # Labels were validated by the shared tokenizer.
      encoded.append(row)
    if not encoded:
      raise ValueError("predict requires at least one example")

    size = len(encoded)
    width = max(len(row["valid_choice_mask"]) for row in encoded)
    result = {
        "logits": torch.full((size, width), -math.inf, dtype=self.config.dtype, device="cpu"),
        "probabilities": torch.zeros((size, width), dtype=torch.float32, device="cpu"),
        "valid_choice_mask": torch.zeros((size, width), dtype=torch.bool, device="cpu"),
        "predictions": torch.empty(size, dtype=torch.int64, device="cpu"),
    }
    pending = [(0, size)]
    with torch.cuda.device(self.config.device):
      temperature_tensor = torch.tensor(
          temperature, dtype=torch.float64, device=self.config.device)
      while pending:
        start, stop = pending.pop()
        batch = encoded[start:stop]
        if self.can_fit_batch(batch):
          try:
            outputs = self._predict_batch(batch, temperature_tensor)
          except torch.cuda.OutOfMemoryError:
            # Exit the handler before retrying so the traceback releases
            # the failed batch's device tensors.
            pass
          else:
            local_width = outputs["logits"].shape[1]
            for name in ("logits", "probabilities", "valid_choice_mask"):
              result[name][start:stop, :local_width] = outputs[name]
            result["predictions"][start:stop] = outputs["predictions"]
            continue
          torch.cuda.empty_cache()
        if stop - start == 1:
          length = len(batch[0]["input_ids"])
          raise MemoryError(f"Example {start} with {length} encoded tokens cannot fit "
                            f"on {self.config.device} with the configured reserve")
        middle = (start + stop) // 2
        pending.extend(((middle, stop), (start, middle)))
    return result
