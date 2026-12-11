"""Compare warmed FP32 DecisionPipeline and Triton predictions on one CUDA GPU."""

import argparse
import gc
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from safetensors import safe_open
import torch

from bertdm import DecisionPipeline
from InferBertDM import EngineConfig, InferenceEngine


DEFAULT_BUNDLE = Path(__file__).resolve().parents[1] / "trained_models" / "bertdm-v1"
SCENARIOS = (
    ("Mira left her umbrella at home and walked through the rain.", "Why was Mira wet?",
     ["She got caught in the rain.", "She went swimming.", "She washed her coat.", "She had a drink."]),
    ("Leo took a cake out of the oven and left it on the counter.", "Why did Leo wait?",
     ["He lost the recipe.", "The cake needed to cool.", "The oven was broken.", "The cake was frozen."]),
)


def _check_bundle(directory):
  errors = []
  if not (directory / "config.json").is_file():
    errors.append("missing config.json")
  try:
    with safe_open(str(directory / "model.safetensors"), framework="pt", device="cpu") as weights:
      if not weights.keys():
        errors.append("empty model.safetensors")
  except Exception as exc:
    errors.append(f"model.safetensors: {exc}")
  if not (directory / "tokenizer").is_dir():
    errors.append("missing tokenizer/ directory")
  if errors:
    raise ValueError(f"Cannot benchmark bundle {directory}: " + "; ".join(errors))


def _examples(encode, size, length):
  if length > encode.max_length:
    raise ValueError(f"Requested {length} tokens exceeds bundle limit {encode.max_length}")
  rows = []
  for index in range(size):
    context, question, choices = SCENARIOS[index % len(SCENARIOS)]
    row = {"context": context, "question": question, "choices": choices}
    # Repeat a context token to produce identical, reproducible input shapes.
    missing = length - len(encode(row)["input_ids"])
    if missing < 0:
      raise ValueError(f"Use a length of at least {length - missing} tokens for these examples")
    row["context"] += " ." * missing
    if len(encode(row)["input_ids"]) != length:
      raise ValueError(f"Could not construct a {length}-token example with this tokenizer")
    rows.append(row)
  return rows


class _SingleBatchEngine(InferenceEngine):
  """A comparison for [B,L] must complete B examples in a single forward pass."""

  def predict(self, examples):
    self.benchmark_batch_size = len(examples)
    return super().predict(examples)

  def _predict_batch(self, encoded, temperature):
    if len(encoded) != self.benchmark_batch_size:
      raise MemoryError("Triton split the requested batch; try a smaller batch size or length")
    return super()._predict_batch(encoded, temperature)


def _timed(predict, rows, device, warmup, repeats):
  for _ in range(warmup):
    predict(rows)
  times = []
  for _ in range(repeats):
    torch.cuda.synchronize(device)
    start = perf_counter()
    predict(rows)
    torch.cuda.synchronize(device)
    times.append(perf_counter() - start)
  return median(times)


def _reference_runs(args, device):
  pipeline = DecisionPipeline.from_pretrained(args.bundle, device=device)
  if any(p.dtype != torch.float32 for p in pipeline.model.parameters()):
    raise ValueError("Reference parameters must be FP32 for this comparison")

  def predict(rows):
    return {k: v.cpu() for k, v in pipeline.predict(rows, return_pooled=False).items()}

  cases = []
  for length in args.lengths:
    for size in args.batch_sizes:
      rows = _examples(pipeline.encode, size, length)
      expected = predict(rows)
      seconds = _timed(predict, rows, device, args.warmup, args.repeats)
      cases.append((length, rows, expected, seconds))
  return cases   # CPU results only. The reference model goes out of scope here.


def _compare(actual, expected):
  valid = expected["valid_choice_mask"]
  torch.testing.assert_close(actual["valid_choice_mask"], valid)
  errors = {}
  for key in ("logits", "probabilities"):
    errors[key] = (actual[key][valid] - expected[key][valid]).abs().max().item()
  matches = (actual["predictions"] == expected["predictions"]).sum().item()
  print(f"  Max absolute logit error {errors['logits']:.6g}, probability error "
        f"{errors['probabilities']:.6g}, matching predictions {matches}/{len(valid)}", flush=True)
  torch.testing.assert_close(actual["predictions"], expected["predictions"])
  for key in ("logits", "probabilities"):
    torch.testing.assert_close(actual[key], expected[key], atol=3e-4, rtol=3e-4)


def _benchmark(args):
  _check_bundle(args.bundle)
  config = EngineConfig(device=args.device, dtype="float32")
  device = config.device
  torch.set_float32_matmul_precision("highest")
  print(f"{torch.cuda.get_device_name(device)} ({device}), torch {torch.__version__}, FP32\n"
        f"Bundle {args.bundle}\n"
        f"End-to-end predict, raw text to CPU tensors. Each shape uses {args.warmup} warm-up "
        f"and {args.repeats} timed calls per backend. Load and first-call JIT are excluded.", flush=True)
  print("Running DecisionPipeline reference.", flush=True)
  cases = _reference_runs(args, device)
  gc.collect()
  with torch.cuda.device(device):
    torch.cuda.empty_cache()
  print("Loading Triton engine.", flush=True)
  engine = _SingleBatchEngine.from_pretrained(args.bundle, config)
  for length, rows, expected, reference_seconds in cases:
    size = len(rows)
    print(f"B={size}, L={length}, choices=4", flush=True)
    _compare(engine.predict(rows), expected)
    seconds = _timed(engine.predict, rows, device, args.warmup, args.repeats)
    for name, elapsed in (("DecisionPipeline", reference_seconds), ("InferBertDM", seconds)):
      print(f"  {name:16} {elapsed * 1000:9.2f} ms   {size / elapsed:9.2f} examples/s   "
            f"{size * length / elapsed:10.1f} tokens/s")
    print(f"  Reference latency / Triton latency: {reference_seconds / seconds:.3f}x", flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--bundle", type=Path,
                      default=Path(os.environ.get("BERTDM_TRAINED_BUNDLE", DEFAULT_BUNDLE)))
  parser.add_argument("--device", default="cuda")
  parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4])
  parser.add_argument("--lengths", type=int, nargs="+", default=[64, 128],
                      help="Exact encoded tokens per synthetic example, including choices and specials")
  parser.add_argument("--warmup", type=int, default=2)
  parser.add_argument("--repeats", type=int, default=5)
  args = parser.parse_args()
  if min(*args.batch_sizes, *args.lengths, args.warmup, args.repeats) < 1:
    parser.error("batch sizes, lengths, warmup and repeats must all be positive")
  try:
    _benchmark(args)
  except Exception as exc:
    parser.exit(1, f"Benchmark failed ({type(exc).__name__}): {exc}\n")


if __name__ == "__main__":
  main()
