# InferBertDM validation

## Complete trained checkpoint, 2026-12-11

The new `trained_models/bertdm-v1/bertdm-complete.zip` passed ZIP CRC verification
and contains the complete 888,258,616-byte weights file, config, and tokenizer.
It was extracted to `trained_models/bertdm-v1/complete/`. The weights SHA-256 is
`45c0ddf41f398b60eae750f4bd0bd2880b130916146ae988e7b4db29597b7899`.
All 175 tensor names and shapes match the saved architecture. The bundle has
28 encoder layers and a 512-token input limit.

The complete inference test file passed **7 tests**, including the trained
checkpoint comparison. For mixed input lengths 51, 26, and 72 and choice counts
4, 2, and 5, both engines predicted `[0, 0, 1]`. Maximum absolute differences
were **2.29e-5** for valid logits and **4.03e-7** for probabilities. Padding
invariance, valid-choice masks, and probability normalization passed.

The FP32 benchmark ran on the RTX 4050 Laptop GPU with PyTorch 2.13.0+cu130.
Each shape used three warm-up calls and eleven timed calls per engine. The
median timings include text processing, device transfers and CPU results.
Both engines used the same trained weights and identical synthetic four-choice
inputs. Model loading and first-call compilation were outside the timed region.

| Examples | Tokens per example | PyTorch ms/batch | Triton ms/batch |
| ---: | ---: | ---: | ---: |
| 1 | 64 | 21.00 | 26.13 |
| 4 | 64 | 29.19 | 88.87 |
| 1 | 128 | 21.31 | 46.31 |
| 4 | 128 | 54.23 | 175.32 |
| 1 | 256 | 31.13 | 91.48 |
| 4 | 256 | 110.22 | 353.31 |
| 1 | 512 | 62.66 | 185.93 |
| 4 | 512 | 247.79 | 741.11 |

All predictions matched across the eight benchmark shapes. The maximum absolute
differences were **2.53e-5** for logits and **4.00e-6** for probabilities, within
the benchmark's `atol=3e-4, rtol=3e-4` checks. These results establish agreement
on the tested FP32 inputs. Task accuracy, reduced-precision full-model agreement
and Kaggle throughput require their own measurements.

```bash
python -m pytest -q -s tests/test_inferbertdm.py --trained-bundle=trained_models/bertdm-v1/complete
python examples/benchmark_inference.py --bundle trained_models/bertdm-v1/complete --batch-sizes 1 4 --lengths 64 128 256 512 --warmup 3 --repeats 11
```

## ZIP recheck, 2026-12-11

The supplied `trained_models/bertdm-v1/bertdm-best-model.zip` passed ZIP CRC
verification. Its only two members are `bertdm-best-model/config.json` and
`bertdm-best-model/model.safetensors`. The latter remains 762,839,040 bytes.
Its SHA-256, `c06b8ab54a6fb6ea1a8e97b3269dab483671815ca7c8a73b2fd7bd51370847d1`,
is identical to the earlier incomplete weights. The ZIP contains no tokenizer.

The archive was extracted under `trained_models/bertdm-v1/zip-export/`.
The explicit trained parity test and benchmark both failed during bundle loading
with the same incomplete-file and missing-tokenizer errors. The archive itself
preserves the incomplete export. Recovery requires packaging the original complete
checkpoint from the training run.

## Earlier incomplete trained bundle, 2026-11-12

Both the trained-bundle test and the benchmark found an incomplete export in
`trained_models/bertdm-v1/`. The safetensors header describes 175 FP32 tensors and
requires a file of **888,258,616 bytes** including the header. The file is
**762,839,040 bytes**, leaving **125,419,576 bytes missing**. The file ends inside
`backbone.transformer_encoder.5.ffn.w3.weight` in serialization order. In total,
33 tensors are incomplete or absent, including all five scoring-head tensors.
The safetensors loader reports `incomplete metadata, file not fully covered`.
The offline `tokenizer/` directory is also missing. Both failures precede inference.

To recover, copy the entire saved checkpoint directory identified by the training
run's `best.json`, including the original `model.safetensors`, `config.json`, and
`tokenizer/`. Compare the SHA-256 of the source and copied weights before
rerunning the trained test and benchmark. The missing learned values require the
original training artifact. The supplied files were left in place.

## Engine comparison on a complete reference bundle

The independent check used the existing offline `.cache/full-bundle` from the
[original validation](validation.md). It contains the same 28-layer, 768-wide
NeoBERT architecture, a newly initialized decision head, and a 256-token decision
limit. The supplied trained config specifies 512. This comparison exercises the
full inference code with a different set of weights.

On three prompts with encoded lengths 51, 26, and 72 and choice counts 4, 2,
and 5, the FP32 Triton engine matched the PyTorch reference's zero-based
predictions `[0, 0, 4]`. Maximum absolute differences were **1.67e-5** for valid
logits and **7.75e-7** for probabilities. The test also checked that scoring the
shortest input alone preserved its scores. The six focused engine tests passed,
including per-layer isolation, padded rows and batch splitting. The full routine
suite passed 67 tests with the opt-in trained-bundle test skipped. The explicit
trained-bundle invocation failed with the two export errors recorded above.

## Benchmark

Windows, NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), Python 3.12.10, PyTorch
2.13.0+cu130 and triton-windows 3.8.0.post29. Each FP32 measurement timed a
complete call from text through CPU result tensors. Both engines used the same
four-choice inputs, one unsplit batch, three warm-ups and eleven synchronized
timed calls per shape. The table reports medians. Weights were loaded separately
on the same device. Model loading and first-call kernel compilation were excluded.
For the Windows run, `CUDA_PATH` pointed to the installed toolkit containing
`bin/nvcc.exe`, and `TRITON_CACHE_DIR` pointed to a writable workspace cache.

| Examples | Tokens per example | PyTorch ms/batch | Triton ms/batch | PyTorch examples/s | Triton examples/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 64  | 25.16 | 25.99  | 39.74  | 38.47 |
| 4 | 64  | 33.49 | 85.08  | 119.42 | 47.01 |
| 1 | 128 | 22.98 | 44.24  | 43.52  | 22.61 |
| 4 | 128 | 56.72 | 167.90 | 70.53  | 23.82 |

All predictions matched across the four timed shapes. The largest absolute
differences were 6.82e-5 for logits and 2.02e-6 for probabilities. The timings
describe this GPU and synthetic workload. This earlier run preceded the
complete trained checkpoint comparison recorded above.

```bash
python -m pytest -q -s tests/test_inferbertdm.py::test_local_trained_bundle_parity --trained-bundle=.cache/full-bundle
python examples/benchmark_inference.py --bundle .cache/full-bundle --batch-sizes 1 4 --lengths 64 128 --warmup 3 --repeats 11
```
