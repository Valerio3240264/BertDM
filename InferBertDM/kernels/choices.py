"""Choice-content pooling and the distribution over valid choices."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pool_choices(Hidden, Content, Offsets, Pooled, L, C,
                  H: tl.constexpr, TOKEN_TILE: tl.constexpr, FEATURE_TILE: tl.constexpr):
  # Offsets delimit the original choice slots, including repeated answer strings.
  program = tl.program_id(0).to(tl.int64)
  feature_tiles = tl.cdiv(H, FEATURE_TILE)
  slot = program // feature_tiles
  batch = slot // C
  choice = slot % C
  features = (program % feature_tiles) * \
      FEATURE_TILE + tl.arange(0, FEATURE_TILE)
  start = tl.load(Offsets + batch * (C + 1) + choice)
  end = tl.load(Offsets + batch * (C + 1) + choice + 1)
  total = tl.full((FEATURE_TILE,), 0, tl.float32)
  count = tl.full((), 0, tl.int32)
  for block in range(tl.cdiv(end - start, TOKEN_TILE)):
    tokens = start + block * TOKEN_TILE + tl.arange(0, TOKEN_TILE)
    rows = batch * L + tokens
    content = tl.load(Content + rows, mask=tokens < end, other=0).to(tl.int1)
    values = tl.load(Hidden + rows[:, None] * H + features[None, :],
                     mask=content[:, None] & (features[None, :] < H), other=0)
    total += tl.sum(values.to(tl.float32), axis=0)
    count += tl.sum(content.to(tl.int32), axis=0)
  tl.store(Pooled + slot * H + features, total /
           tl.maximum(count, 1), mask=features < H)


def pool_choices(hidden, content_mask, offsets):
  """Return [B,C,H] content means, with zero vectors for empty padded slots."""
  batch, length, width = hidden.shape
  choices = offsets.shape[1] - 1
  pooled = torch.empty((batch, choices, width),
                       dtype=hidden.dtype, device=hidden.device)
  grid = (batch * choices * triton.cdiv(width, 32),)
  _pool_choices[grid](hidden, content_mask, offsets,
                      pooled, length, choices, width, 32, 32)
  return pooled


@triton.jit
def _choice_probabilities(Logits, Valid, Temperature, Probabilities, Predictions,
                          C, BLOCK: tl.constexpr):
  row = tl.program_id(0).to(tl.int64)
  choices = tl.arange(0, BLOCK)
  offsets = row * C + choices
  valid = tl.load(Valid + offsets, mask=choices < C, other=0).to(tl.int1)
  logits = tl.load(Logits + offsets, mask=valid,
                   other=-float("inf")).to(tl.float32)
  centered = logits - tl.max(logits, axis=0)
  # FP64 division keeps every positive Python float temperature representable.
  scaled = centered.to(tl.float64) / tl.load(Temperature)
  numerators = tl.exp(scaled.to(tl.float32))
  probabilities = numerators / tl.sum(numerators, axis=0)
  tl.store(Logits + offsets, logits, mask=choices < C)
  tl.store(Probabilities + offsets, tl.where(valid,
           probabilities, 0), mask=choices < C)
  tl.store(Predictions + row, tl.argmax(probabilities,
           axis=0, tie_break_left=True))


def choice_outputs(logits, valid, temperature):
  """Mask raw logits in place and compute FP32 probabilities and zero-based indices."""
  batch, choices = logits.shape
  probabilities = torch.empty(
      (batch, choices), device=logits.device, dtype=torch.float32)
  predictions = torch.empty(batch, device=logits.device, dtype=torch.int64)
  _choice_probabilities[(batch,)](logits, valid, temperature, probabilities, predictions,
                                  choices, triton.next_power_of_2(choices))
  return {"logits": logits, "probabilities": probabilities, "predictions": predictions,
          "valid_choice_mask": valid}
