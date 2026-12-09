# vi_noisy: Vietnamese without diacritics, teencode, abbreviations

Teaches an adapter to answer "ko bit dc" as the model answers "không biết được". The base model
reads unaccented and teencode text quite differently from accented text, and an adapter trained
on accented Vietnamese does not fix that: every writing style has to be in the training data.

What it cannot do: the adapter learns to answer noisy text *as the base model answers clean
text*. Where the base model is wrong on clean text, the adapter is wrong the same way.

## Files

| File | |
|---|---|
| `__init__.py` | the task: variants `strip`, `partial`, `teen`; duplicate key ignoring diacritics; `--min-diacritic-rate` filter for `distill.py` |
| `noise.py` | noise generator and the small built-in lexicon |
| `text.py` | diacritic helpers |
| `questions.json` | general question set (intent, sentiment, topic, negation, request, question, offensive, urgency) |
| `build_lexicon.py` | builds a lexicon TSV from ViTeenNorm's `vocabs` column |

## Data (download on the training machine)

Nothing is downloaded by the scripts. Put files under `training/data/vi_noisy/` (gitignored).

| Source | Use | Licence | Get it |
|---|---|---|---|
| [ViTeenNorm cleaned](https://www.kaggle.com/datasets/nguyentranthienan/viteennorm-cleaned) | train split: lexicon and clean text to distill; test split: real pairs for `consistency.py` | CC-BY-4.0 (the Kaggle page lists "Unknown") | see below, 1.1 MB |
| [WanJuan-Vietnamese](https://huggingface.co/datasets/opendatalab/WanJuan-Vietnamese) | more clean text to distill (field `content`) | CC-BY-4.0 | stream the start of one or two files; each is about 2.8 GB |
| Your own logs, if any | the best text to distill, it looks like real traffic | yours | |

Both licences are CC-BY-4.0: credit the source wherever the data or an adapter trained on it
is distributed.

underthesea's `text_normalize` only fixes encoding and tone placement (no abbreviation list),
and VietnameseTextNormalizer keeps its dictionaries inside C++ sources; neither is needed.

```sh
cd training && mkdir -p data/vi_noisy

# ViTeenNorm: CSVs with id, original (noisy), normalized (clean), vocabs
curl -L -o data/vi_noisy/viteennorm.zip \
    https://www.kaggle.com/api/v1/datasets/download/nguyentranthienan/viteennorm-cleaned
unzip -o data/vi_noisy/viteennorm.zip -d data/vi_noisy

# WanJuan: first 20k documents of one local_life file, without downloading all of it
curl -sL https://huggingface.co/datasets/opendatalab/WanJuan-Vietnamese/resolve/main/raw/local_life/common_crawl/part-677f75d865d8-000510.jsonl.gz \
    | gzip -dc | head -n 20000 | gzip > data/vi_noisy/wanjuan-local_life.jsonl.gz
```

Other categories are listed under `raw/` on the dataset page (`culture`, `encyclopedia`,
`general`, `history_policy`, `local_life`, `news`, `professional_field`).

## Steps

An agent can run all of this with the `distill-lora` skill (`.agents/skills/distill-lora/`).
Run from `training/`, with a server on the base checkpoint and the quantization you serve with
(`make serve`, or `make serve DEVICE=cuda` after `make build-gpu`). Use `.venv/Scripts/python.exe`
on Windows.

```sh
# 1. lexicon from the train split (test stays for evaluation)
.venv/bin/python tasks/vi_noisy/build_lexicon.py data/vi_noisy/viteennorm/train_cleaned.csv \
    -o data/vi_noisy/lexicon.tsv

# 2. the gap before training, on real pairs and on fully unaccented copies
.venv/bin/python consistency.py --task vi_noisy --pairs data/vi_noisy/viteennorm/test_cleaned.csv \
    --clean-field normalized --noisy-field original --report data/vi_noisy/gap-teen.json
.venv/bin/python consistency.py --task vi_noisy --input data/vi_noisy/viteennorm/test_cleaned.csv \
    --field normalized --synthetic strip --report data/vi_noisy/gap-strip.json

# 3. teacher answers on clean text (--resume continues an interrupted run)
.venv/bin/python distill.py --task vi_noisy -o data/vi_noisy/distill.jsonl --limit 5000 \
    --input data/vi_noisy/viteennorm/train_cleaned.csv --input data/vi_noisy/wanjuan-local_life.jsonl.gz \
    --field normalized,content --split-sentences

# 4. noisy copies with the teacher's answers; noisy-only eval file
.venv/bin/python augment.py --task vi_noisy data/vi_noisy/distill.jsonl -o data/vi_noisy/train.jsonl \
    --lexicon data/vi_noisy/lexicon.tsv --variants strip,partial,teen,teen \
    --eval-frac 0.1 --eval-out data/vi_noisy/eval.jsonl --eval-variants-only

# 5. train, install, measure again
.venv/bin/python lora.py --data data/vi_noisy/train.jsonl --eval-data data/vi_noisy/eval.jsonl \
    --name vi-noisy --loss soft-ce
# copy out/vi-noisy/ to adapters/multilingual/vi-noisy/, POST /v1/adapters/reload, then step 2
# again with --adapter vi-noisy
```

With `gold` rows, "accuracy" in `lora.py`'s report means agreement with the teacher. In
`consistency.py`, `lora noisy` should approach 1 while `lora clean` stays near 1 (the adapter
must not change answers on accented text). Steps 2 and 5 use `test_cleaned.csv`, which
neither the lexicon nor the distilled text came from.

If you have your application's own questions, pass them with `--questions` to `distill.py` and
`consistency.py`: an adapter learns the question wording it is trained with.

## Lexicon format

UTF-8 TSV, `#` starts a comment. `standard<TAB>variant1|variant2`, most common variant first
(`teen` picks a variant with weight 1 / rank). `--lexicon-format noisy-standard` reads
`noisy<TAB>standard` lines instead. Entries can span several words; the longest match wins.

The ViTeenNorm lexicon is real usage, including contextual rewrites ("bạn" written as "fen",
"tôi" as "tao"). Raise `build_lexicon.py --min-count` to keep only frequent forms.

## Measured so far (CPU, q8_0, small samples: treat as indications)

| Pairs | Base model agrees with itself on clean text | On confident answers (≥ 0.6) |
|---|---|---|
| 40 real ViTeenNorm test pairs | 0.75 | 0.84 |
| 10 sentences, all diacritics stripped | 0.31 | – |
| 10 sentences, synthetic `teen` | 0.65 | 0.68 |

Real teencode mostly keeps its diacritics; fully unaccented text is the larger gap. Stripping
can make a sentence truly ambiguous ("đừng huỷ" and "dùng huỷ" both become "dung huy"), so read
a sample of `train.jsonl` before training.
