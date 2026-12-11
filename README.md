# BertDM

NeoBERT decision model: one sequence contains shared context/question and every
choice. Each choice reads context and itself through an additive asymmetric mask.
Reusable code lives in `bertdm/*.py`; examples live in `examples/`.

## Kaggle setup

Copy the repository to `/kaggle/working/BertDM`, then run in a notebook:

```python
%cd /kaggle/working/BertDM
%pip install -e '.[data,test]'
```

Python 3.10+ / PyTorch 2.5+ are required. No xFormers, FlashAttention, or legacy
Hugging Face dataset scripts are needed. Default checkpoint:
`chandar-lab/NeoBERT@5424c8efeea6491b151d62dee55a752165407430`.
Compatible NeoBERT checkpoint IDs/paths and immutable revisions are configurable.
For offline Kaggle, attach the checkpoint/tokenizer snapshot and data files as
Kaggle Datasets; pass the local checkpoint path and `local_files_only=True`.

## Data and training

For joint training, open [train.ipynb](train.ipynb). Its single configuration cell
controls paths, balanced dataset sampling, choice-order augmentation, AMP,
accumulation, activation checkpointing, separate validation metrics, and resumable
best/latest checkpoints. Attach the repository alongside the notebook on Kaggle;
see [notebook validation](docs/notebook-validation.md) for executed checks and limits.
`requirements-kaggle.txt` pins notebook dependencies while preserving Kaggle's
installed CUDA PyTorch wheel. Reusable training logic is in
`bertdm/training.py` and `bertdm/training_data.py`.

Use [tune_alphanli_social_iqa.ipynb](tune_alphanli_social_iqa.ipynb) to continue
from `trained_models/bertdm-v1` on αNLI (ART) and Social IQa. It loads the full
saved encoder, head, and tokenizer, starts a new optimizer, and evaluates the
two official development splits separately. See [data provenance](docs/data.md)
for the pinned files and label mapping.

For multiple allocated GPUs, set `CFG["distributed"]["num_processes"] = 2`
(or `"auto"`) in the notebook. It launches one DDP worker per GPU. The global
effective batch is `GPUs × micro_batch_size × gradient_accumulation`; use
accumulation 4 with two GPUs and microbatch 1 to preserve an effective batch of 8.
Keep the same worker count when resuming. CUDA DDP uses Linux/NCCL; each GPU holds
the full model and AdamW state. See [distributed training](docs/distributed.md).

The same JSON configuration saved by the notebook can be launched directly:

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=2 examples/train_distributed.py --config /kaggle/working/bertdm-run/notebook-config.json
```

```bash
python -m bertdm.download cosmos --output /kaggle/working/data/cosmos
python -m bertdm.download wikihop --output /kaggle/working/data/wikihop
python examples/train.py --dataset cosmos --train-file /kaggle/working/data/cosmos/train.csv --validation-file /kaggle/working/data/cosmos/valid.csv --max-length 512 --batch-size 1 --output /kaggle/working/decision
```

Official train/validation membership is preserved. Cosmos downloads the authors'
pinned CSVs; WikiHop downloads pinned native Parquet train/validation files from
a mirror of the original unmasked dataset. Local CSV, JSON/JSONL, Parquet, and
QAngaroo ZIP preparation are supported. WikiHop joins supports in source order,
keeps all candidates, and maps the exact answer to a zero-based candidate index.
See [data sources and downloading](docs/data.md) for paths, hashes, and archive support.

Normalization yields `{context, question, choices, label}`. The deterministic
budget reserves **all complete choices, specials, and the full question before
truncating context**. Set `max_length` within the checkpoint limit (4096 for this
snapshot); configure `context_truncation="head"` or `"tail"`. Malformed rows,
empty tokenized choices, and impossible budgets raise errors with split/index;
records and choices are never silently dropped. Labels never select evidence.

```python
from bertdm import DecisionConfig, DecisionPipeline, load_splits

pipeline = DecisionPipeline.from_checkpoint(DecisionConfig(
    max_length=512, head_width=256, dropout=0.1))
splits = load_splits("wikihop",
    train_file="/kaggle/working/data/wikihop/train.parquet",
    validation_file="/kaggle/working/data/wikihop/validation.parquet")
encoded = pipeline.tokenize_splits(splits)
batch = pipeline.collate(encoded["train"][:2])
output = pipeline.model(**batch, return_pooled=True)
output.loss.backward()
```

## Model and inference

The inspected [upstream NeoBERT implementation](https://huggingface.co/chandar-lab/NeoBERT/blob/5424c8efeea6491b151d62dee55a752165407430/model.py)
is reused with its pretrained QKV layout, RoPE, RMSNorms, residuals, internal
SwiGLUs, and final norm. Only attention dispatch/sequence orchestration change.
Every head/layer uses additive `0/-inf` masking: context reads context; choice i
reads context and choice i. Math SDPA is forced; packing is rejected. Safe padded
query rows avoid NaNs, then their states are zeroed. Dynamic metadata tracks
context, individual choices, content, specials, padding, and valid choice slots.
See [architecture](docs/architecture.md) and [source provenance](bertdm/_vendor/NOTICE.md).

Choice content means feed one shared head:
`h = SiLU(Wg*u + bg) * (Wv*u + bv); score = Wo*Dropout(h)`.
Outputs provide `logits`, `valid_choice_mask`, optional `pooled_representations`,
and optional CE `loss`. `output.probabilities(temperature=1.0)` applies masked
softmax; invalid slots have zero probability and `-inf` logits.

```python
pipeline.save_pretrained("/kaggle/working/decision")
restored = DecisionPipeline.from_pretrained("/kaggle/working/decision", device="cuda")
result = restored.predict([{
    "context": "It rained. Mira had no umbrella.",
    "question": "Why was Mira wet?",
    "choices": ["She walked in the rain.", "The sun dried her."],
}], temperature=1.0)
print(result["probabilities"], result["predictions"])
```

Or run `python examples/infer.py --bundle /kaggle/working/decision`. Bundles include
all encoder/head weights, both configs, and tokenizer, and reload offline with
this package installed. Optimizer/RNG state is separate. Use autocast for mixed
precision while keeping weights/RoPE buffers in fp32. New heads need fine-tuning.

### Triton inference with InferBertDM

`InferBertDM` runs the saved decision model on one NVIDIA GPU. All numerical
forward operations use local Triton kernels, including matrix multiplication,
RMSNorm, RoPE, choice-isolated attention, SwiGLU, pooling, and scoring. It uses
the same tokenizer, context budget, sequential positions, and choice ordering as
training. The PyTorch pipeline above provides the math SDPA reference.

In a Linux CUDA environment with a GPU supported by the installed Triton
release, install the engine with `python -m pip install -e ".[inference]"`.
See [Triton platform compatibility](https://github.com/triton-lang/triton#compatibility).
Use the local checkpoint directory containing `config.json`,
`model.safetensors`, and `tokenizer/`. The training run's `best.json` identifies
the selected directory relative to the run folder.

```python
from InferBertDM import EngineConfig, InferenceEngine, check_resources

bundle = "/kaggle/working/decision"
config = EngineConfig(device="cuda:0", dtype="float32", memory_reserve_bytes=256 * 1024**2)
report = check_resources(bundle, config, batch_size=4, sequence_length=256, max_choices=4)
print(report.fit, report.max_input_tokens, report.estimated_peak_bytes)

engine = InferenceEngine.from_pretrained(bundle, config)
examples = [{
    "context": "Mira left her umbrella at home. It rained on her walk.",
    "question": "Why did Mira get wet?",
    "choices": ["She walked in the rain.", "She stayed indoors."],
}]
print(engine.can_fit_batch([engine.encode(example) for example in examples]))
result = engine.predict(examples)
print(result["probabilities"], result["predictions"])
```

`check_resources` reads tensor shapes from the bundle before loading weights
on the GPU. It counts weights in the selected dtype and the RoPE table in FP32,
then estimates peak workspace for the requested padded batch. The attention
score buffer takes `4 * batch_size * heads * padded_length**2` bytes and is reused
for probabilities. `max_input_tokens` is the maximum estimated **per-example**
encoded length at the specified batch size and choice count, capped by the saved
decision limit. Estimates depend on current free memory, reclaimable allocator
cache, and the configured reserve. The default weight and activation dtype is
`float32`. `float16` and `bfloat16` are also available on compatible hardware.

`predict` splits oversized batches between examples. If one example cannot
fit, the error includes its index and encoded length. Returned CPU tensors
preserve input order. `logits`, `probabilities`, and `valid_choice_mask` have
shape `[examples, largest_choice_count]`, with invalid logits set to `-inf`
and invalid probabilities to zero. `predictions` holds one zero-based index per
example.

To check a local trained bundle, place the complete export in
`trained_models/bertdm-v1/` and run:

```bash
python -m pytest -q -s tests/test_inferbertdm.py::test_local_trained_bundle_parity --trained-bundle
python examples/benchmark_inference.py
```

For a different directory, use `--trained-bundle=PATH` with pytest and
`--bundle PATH` with the benchmark, or set `BERTDM_TRAINED_BUNDLE` for both.
The test checks mixed-length inputs, choice masks, logits, probabilities,
predictions and padding invariance. The benchmark compares the PyTorch and
Triton prediction APIs on the same GPU in FP32, using identical text and CPU
outputs. Set `--batch-sizes`, `--lengths`, `--warmup`, or `--repeats` to
change the workload. See the [local results and trained export diagnosis](docs/inference-validation.md).

## Checks and limitations

Run `python -m pytest -q`. Tiny tests cover all heads/layers, flow isolation,
padding, pooling, gradients, probabilities, budgets, readers/downloads, strict
pretrained loading, and full offline round trips. [Validation notes](docs/validation.md)
record actual checks and remaining limits.

Sequential positions preserve RoPE but make scores sensitive to choice order and
earlier choice lengths. Isolation holds at fixed lengths/positions. Context
truncation can remove multi-hop evidence. Math attention costs O(L²) per head per
layer; start with short sequences and batch size 1 on Kaggle. Full task training,
accuracy, and Kaggle GPU memory/performance require measurement on the target runtime.
