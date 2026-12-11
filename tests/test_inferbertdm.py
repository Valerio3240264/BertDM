"""Offline checks for InferBertDM, plus optional parity with a local trained bundle."""

import os
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer

from bertdm import DecisionPipeline
from InferBertDM import EngineConfig, InferenceEngine, check_resources
from InferBertDM.check_resources import model_resources


@pytest.fixture
def saved_bundle(pipeline, tmp_path):
  directory = tmp_path / "decision"
  pipeline.save_pretrained(directory)
  return directory


@pytest.fixture
def triton_cuda():
  if not torch.cuda.is_available() or torch.version.cuda is None:
    pytest.skip("Requires NVIDIA CUDA")
  pytest.importorskip("triton")


@pytest.fixture
def engine(triton_cuda, saved_bundle):
  return InferenceEngine.from_pretrained(saved_bundle, EngineConfig(dtype="float32"))


def _assert_predictions(actual, expected, *, atol=2e-5, rtol=1e-4):
  for key in ("logits", "probabilities", "valid_choice_mask", "predictions"):
    assert actual[key].device.type == "cpu"
  for key in ("logits", "probabilities"):
    torch.testing.assert_close(actual[key], expected[key].cpu(), atol=atol, rtol=rtol)
  for key in ("valid_choice_mask", "predictions"):
    assert torch.equal(actual[key], expected[key].cpu())
  invalid = ~actual["valid_choice_mask"]
  assert torch.isneginf(actual["logits"][invalid]).all()
  assert (actual["probabilities"][invalid] == 0).all()
  torch.testing.assert_close(actual["predictions"], actual["probabilities"].argmax(-1))


def test_capacity_boundary_and_token_limit_without_gpu(saved_bundle, pipeline, monkeypatch):
  # Supply a deterministic device snapshot. Bundle inspection uses only CPU/meta tensors.
  memory = import_module("InferBertDM.check_resources")
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
  config = EngineConfig(device="cuda:0", dtype="float16", memory_reserve_bytes=1024)
  available = 1 << 30
  monkeypatch.setattr(memory, "_device_memory", lambda device: (available, available))
  shape = {"batch_size": 2, "sequence_length": 22, "max_choices": 3}
  report = check_resources(saved_bundle, config, **shape)
  length_limit = pipeline.model.config.max_length
  rope_bytes = length_limit * pipeline.model.backbone.config.dim_head * 4
  assert report.resident_bytes == sum(p.numel() * 2 for p in pipeline.model.parameters()) + rope_bytes
  assert report.estimated_peak_bytes == report.resident_bytes + report.workspace_bytes
  assert report.fit and report.max_input_tokens == length_limit

  available = report.estimated_peak_bytes + config.memory_reserve_bytes
  exact = check_resources(saved_bundle, config, **shape)
  assert exact.fit and exact.max_input_tokens == shape["sequence_length"]
  available -= 1
  over = check_resources(saved_bundle, config, **shape)
  assert not over.fit and over.max_input_tokens < shape["sequence_length"]


def test_mixed_batch_matches_reference_and_preserves_isolation(engine, pipeline, examples,
                                                               batch, monkeypatch):
  forward = import_module("InferBertDM.forward")
  encoder_block = forward._encoder_block
  states = []

  def capture_block(*args):
    hidden = encoder_block(*args)
    states.append(hidden.cpu())
    return hidden

  monkeypatch.setattr(forward, "_encoder_block", capture_block)
  mixed = engine.predict(examples, temperature=0.7)
  _assert_predictions(mixed, pipeline.predict(examples, temperature=0.7))
  original_states = states.copy()
  states.clear()

  choices = list(examples[0]["choices"])
  choices[0] = "delta choice"  # Same length and positions as "first choice".
  changed = engine.predict([dict(examples[0], choices=choices), examples[1]], temperature=0.7)
  unaffected = batch["choice_group_ids"] != 1
  unaffected[1] = True
  assert len(states) == len(original_states) == pipeline.model.backbone.config.num_hidden_layers
  for original, modified in zip(original_states, states):
    assert torch.equal(original[unaffected], modified[unaffected])
    assert (original[~batch["attention_mask"]] == 0).all()
  assert mixed["logits"][0, 0] != changed["logits"][0, 0]
  torch.testing.assert_close(mixed["logits"][:, 1:], changed["logits"][:, 1:], rtol=0, atol=0)
  torch.testing.assert_close(mixed["logits"][1], changed["logits"][1], rtol=0, atol=0)


def test_capacity_splits_preserve_order_and_variable_choice_slots(engine, saved_bundle, examples,
                                                                 monkeypatch):
  complete = engine.predict(examples)
  encoded = [engine.encode(row) for row in examples]
  largest_single = max(
      check_resources(saved_bundle, engine.config, batch_size=1, sequence_length=len(row["input_ids"]),
                      max_choices=len(row["valid_choice_mask"])).workspace_bytes
      for row in encoded
  )
  # Emulate the available capacity *after* the loaded engine owns its weights.
  available = largest_single + engine.config.memory_reserve_bytes
  memory = import_module("InferBertDM.check_resources")
  monkeypatch.setattr(memory, "_device_memory", lambda device: (available, available))
  assert all(engine.can_fit_batch([row]) for row in encoded)
  assert not engine.can_fit_batch(encoded)
  assert not engine.can_fit_batch(engine.collate(encoded))
  _assert_predictions(engine.predict(examples), complete)

  available = 0
  with pytest.raises(MemoryError, match=rf"Example 0 with {len(encoded[0]['input_ids'])} encoded tokens"):
    engine.predict(examples)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_attention_edges_for_each_head_and_padded_row(triton_cuda, dtype):
  from InferBertDM.kernels.attention import group_attention

  if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
    pytest.skip("Device does not support BF16")
  groups = torch.tensor([[0, 0, 1, 1, 2, 2, -1]], device="cuda")
  q = torch.zeros((1, 7, 3, 8), dtype=dtype, device="cuda")
  # V is a strided view of per-head [Q,K,V], as in the actual engine.
  packed = torch.arange(7 * 3 * 24, device="cuda", dtype=torch.float32).to(dtype).view(1, 7, 3, 24)
  v = packed[..., 16:]
  result = group_attention(q, q, v, groups).view_as(q)
  # All QK scores are zero, so each row is exactly a mean over its allowed keys.
  permitted = [[0, 1], [0, 1], [0, 1, 2, 3], [0, 1, 2, 3],
               [0, 1, 4, 5], [0, 1, 4, 5], [6]]
  expected = torch.stack([v[0, indices].float().mean(0) for indices in permitted]).to(dtype)
  torch.testing.assert_close(result[0], expected, rtol=0, atol=0)


def test_local_trained_bundle_parity(request):
  path = request.config.getoption("--trained-bundle") or os.environ.get("BERTDM_TRAINED_BUNDLE")
  if not path:
    pytest.skip("Pass --trained-bundle or set BERTDM_TRAINED_BUNDLE for full checkpoint parity")
  directory = Path(path).expanduser()
  if not directory.is_dir():
    pytest.fail(f"Trained bundle directory does not exist: {directory}", pytrace=False)

  # Check the tensor header, expected keys and shapes, and offline tokenizer
  # before deciding whether this host can run the GPU comparison.
  problems = []
  try:
    model_resources(directory, SimpleNamespace(dtype=torch.float32))
  except Exception as exc:
    problems.append(f"config.json / model.safetensors: {exc}")
  if not (directory / "tokenizer").is_dir():
    problems.append("missing tokenizer/ directory")
  else:
    try:
      AutoTokenizer.from_pretrained(directory / "tokenizer", local_files_only=True, trust_remote_code=False)
    except Exception as exc:
      problems.append(f"tokenizer/: {exc}")
  if problems:
    pytest.fail(f"Incomplete or invalid trained bundle {directory}\n" + "\n".join(problems), pytrace=False)
  request.getfixturevalue("triton_cuda")

  # Fixed inputs exercise different sequence lengths, padded choice slots, a
  # repeated distractor, and a question that links two facts in the context.
  examples = [
      {"context": "Mira was halfway to the park when it started to pour. She went back for her umbrella.",
       "question": "Why did Mira go back?",
       "choices": ["To stay dry.", "To meet her sister.", "To lock her bike.", "To meet her sister."]},
      {"context": "Nora put the milk in the fridge.",
       "question": "Where is the milk?",
       "choices": ["In the fridge.", "On the counter."]},
      {"context": "The Northwick observatory houses the telescope that discovered Alder's comet. "
                  "Northwick lies on the River Wren. The River Hale passes through a different "
                  "town where the telescope's mirror was originally made.",
       "question": "Which river runs through the town where the comet was discovered?",
       "choices": ["River Hale", "River Wren", "River Lea", "River Avon", "River Tees"]},
  ]
  temperature = 0.7
  reference = DecisionPipeline.from_pretrained(directory, device="cpu")
  encoded = [reference.encode(row) for row in examples]
  expected = reference.predict(examples, temperature=temperature)
  del reference

  engine = InferenceEngine.from_pretrained(directory, EngineConfig(dtype="float32"))
  assert [engine.encode(row) for row in examples] == encoded
  assert engine.can_fit_batch(encoded), "The trained parity batch must run in one padded forward pass"
  actual = engine.predict(examples, temperature=temperature)
  counts = [len(row["choices"]) for row in examples]
  lengths = [len(row["input_ids"]) for row in encoded]
  valid = torch.arange(max(counts))[None, :] < torch.tensor(counts)[:, None]
  assert min(lengths) < max(lengths) and not valid.all()
  assert torch.equal(expected["valid_choice_mask"], valid)
  _assert_predictions(actual, expected, atol=3e-4, rtol=3e-4)
  torch.testing.assert_close(actual["probabilities"].sum(-1), torch.ones(len(examples)))

  # Removing batch padding from the shortest input must leave its scores intact.
  shortest = lengths.index(min(lengths))
  alone = engine.predict([examples[shortest]], temperature=temperature)
  width = counts[shortest]
  expected_alone = {name: tensor[shortest:shortest + 1] for name, tensor in expected.items()}
  for name in ("logits", "probabilities", "valid_choice_mask"):
    expected_alone[name] = expected_alone[name][:, :width]
  _assert_predictions(alone, expected_alone, atol=3e-4, rtol=3e-4)

  logit_error = (actual["logits"][valid] - expected["logits"][valid]).abs().max().item()
  prob_error = (actual["probabilities"] - expected["probabilities"]).abs().max().item()
  print(f"FP32 reference parity for {directory}: lengths={lengths}, choices={counts}, "
        f"predictions={actual['predictions'].tolist()}, max absolute logit error={logit_error:.6g}, "
        f"max absolute probability error={prob_error:.6g}")
