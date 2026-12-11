# Data sources and tokenization

All readers preserve the supplied train/validation memberships and record order.
There is no random repartitioning, deduplication, support reordering, or choice
selection. `load_splits` accepts separate explicit paths and returns `train` and
`validation` lists of `{context, question, choices, label}`. Labels are zero-based.
Training/validation rows need labels; direct inference can omit `label`.

## Downloads and offline Kaggle

```bash
python -m bertdm.download cosmos --output /kaggle/working/data/cosmos
python -m bertdm.download wikihop --output /kaggle/working/data/wikihop
python -m bertdm.download alphanli --output /kaggle/working/data/alphanli
python -m bertdm.download social_iqa --output /kaggle/working/data/social_iqa
```

Cosmos uses the authors' raw
[train.csv and valid.csv](https://github.com/wilburOne/cosmosqa/tree/b6eb99cca4e2a51dd28a9a6f562534872d851639/data),
pinned to commit `b6eb99cca4e2a51dd28a9a6f562534872d851639`. It maps `answer0..3`
to four indexed choices. Repeated answer text in 10 official training rows is
retained as separate slots; the numeric supervision is preserved.

WikiHop's default download uses the original **unmasked** WikiHop files in the
[native Parquet distribution](https://huggingface.co/datasets/community-datasets/qangaroo/tree/a6842a0767a929f86efd2aa1d7a18f4a6d954266/wikihop),
pinned to `a6842a0767a929f86efd2aa1d7a18f4a6d954266`. The mirror maps the official
train/dev to train/validation (43,738 / 5,129 rows). Downloading is a direct HTTPS
file transfer; no dataset loader script is executed. Reading Parquet requires the
`data` extra (`pip install 'bertdm[data]'`). The `test` extra also installs PyArrow.

Alternatively, use the original QAngaroo v1.1 ZIP with `--archive`:

```bash
python -m bertdm.download wikihop --archive /kaggle/input/qangaroo/qangaroo_v1.1.zip --output /kaggle/working/data/wikihop-json
```

`--archive` also accepts an explicit current HTTPS ZIP URL, optionally with
`--sha256 HASH`. Only `wikihop/train.json` and `wikihop/dev.json` are copied to
fixed output paths; masked datasets and unrelated archive members are ignored.
Historical archive links can require manual acquisition; see the
[official QAngaroo page](https://qangaroo.cs.ucl.ac.uk/). Support documents are
already inside WikiHop records; no Wikipedia crawling is necessary. Respect the
source datasets' licenses, including QAngaroo's CC BY-SA 3.0 attribution.

Download helpers write manifests with source URLs/revisions and per-split SHA256
hashes. Use them to stage files as Kaggle Datasets for Internet-disabled sessions.
Arbitrary supplied local files remain the caller's provenance responsibility.

## αNLI and Social IQa continuation

The [continuation notebook](../tune_alphanli_social_iqa.ipynb) starts from a
saved DecisionPipeline bundle. The download helpers write `train.parquet`,
`validation.parquet`, and `manifest.json` in each dataset directory. The pinned
Parquet conversions preserve the publishers' train/dev splits.

| Dataset | Pinned files | Train | Validation (dev) |
|---|---|---:|---:|
| αNLI (ART) | [allenai/art at `df6c96b`](https://huggingface.co/datasets/allenai/art/tree/df6c96ba77462a86dc1cf530c12a69da47ea42e7/anli) | 169,654 | 1,532 |
| Social IQa | [allenai/social_i_qa at `f96e243`](https://huggingface.co/datasets/allenai/social_i_qa/tree/f96e243fd5228e9431b13b9f3bba849a8ec1d013/data) | 33,410 | 1,954 |

| Dataset | Train SHA256 | Validation SHA256 |
|---|---|---|
| αNLI | `5ed3125b054c0918b77e84e5babb0cc41d3636093b7ba66e135017a564c129c8` | `466c1f53fe13a20101d612a5b7d837ec5b5101bf7a0f8c64e32ea0277b754f61` |
| Social IQa | `31a8b873707e730997789ef49708016fedd44614de95e523a2983c7cdf4d9922` | `b9409c77fe87b26917ccde7e79c83afd30544a6f4e59b62ac740980ddd8a119e` |

`load_splits("alphanli", ...)` expects the Parquet fields `observation_1`,
`observation_2`, `hypothesis_1`, `hypothesis_2`, and `label`. The two
observations form the shared context, and a fixed question asks what most
plausibly happened between them. `load_splits("social_iqa", ...)` uses the
original `context`, `question`, `answerA` through `answerC`, and `label`.
Both readers convert one-based labels to zero-based indices and retain
repeated choice text in its original slots. Equivalent local records must
include their labels in the same row.

## Local formats

CSV, JSON arrays, JSONL/NDJSON, and Parquet are supported. For already normalized
records use `dataset="normalized"`. Official WikiHop JSON and native Parquet use
`query`, `supports`, `candidates`, and `answer`. Supports are joined with blank
lines in source order; candidates keep their original order and length. The
answer must match exactly one candidate string.

```python
from bertdm import load_splits

splits = load_splits("wikihop",
    train_file="/kaggle/working/data/wikihop/train.parquet",
    validation_file="/kaggle/working/data/wikihop/validation.parquet")
```

Malformed fields, empty text/choice lists, ambiguous WikiHop answer matches, and
missing/out-of-range labels raise descriptive errors with source split/index.
Loaders never silently drop records. They cannot certify arbitrary local files
as official or detect all possible contamination in caller-provided files.

## Length budget and metadata

Layout: `[CLS] context [SEP] question [SEP] choice0 [SEP] ... choiceN [SEP]`.
Reserve all complete choices, every separator, CLS, and the complete question
before truncating context. `context_truncation="head"` keeps the beginning;
`"tail"` keeps the end. Labels never influence selection. Choices-only overflow,
question overflow, and empty tokenized choice content are explicit errors.
`tokenize_splits` stops with split/index context on a rejection. No filtering,
choice dropping, answer-dependent evidence retrieval, or auto budget growth is
performed. If implementing a different rejection policy, report its impact on
split counts and validation coverage.

The budget is checked against `backbone.config.max_length` (4096 for the default
snapshot), not the tokenizer's legacy BERT nominal limit. A fixed configured
budget and source text always yield the same layout. Very long WikiHop documents
may lose multi-hop evidence even when complete candidates fit.

Per-token fields are `input_ids`, sequential `position_ids`, `attention_mask`
(true for real tokens), `context_mask` (shared context/question and specials),
`choice_group_ids` (0 shared, 1..C choices, -1 padding), `choice_content_mask`, and
`special_tokens_mask`. A separate `valid_choice_mask` tracks actual choice slots.
Pooling excludes every tokenizer special ID, including special IDs appearing
inside user text. Each valid choice must still have positive content count.
The collator dynamically right-pads sequence lengths and choice counts.
