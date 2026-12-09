---
name: train-lora
description: Train a LoRA adapter for the babayaga server on labelled decisions, check it against held-out data, and install it for serving. Use when asked to train or retrain a LoRA, adapt the model to a language, domain or customer, or fix wrong answers (negation, text without diacritics, domain vocabulary) that calibration cannot fix.
---

# Train a LoRA adapter

A LoRA adapter is a small set of low-rank weight deltas (about 1% of the model's weights,
about 14 MB at the default rank) trained on the user's labelled data while the base
checkpoint stays frozen. The server applies an adapter only to requests that name it, so
several adapters can share one server.

`training/lora.py` wraps the LoRA layers around upstream Laya's own data pipeline, loss
(RLCD) and training loop (`laya.train.train_model`). After training, it fits temperatures
with the adapter active on a held-out 10% slice, so the adapter arrives calibrated.

The user guide is `README.md`, section "Adapting the model to your data". Setup details are
in `training/README.md`.

## When a LoRA is the right tool

- **Use one** when answers are wrong on the user's traffic: a language or writing style
  (e.g. Vietnamese without diacritics), negation ("do not cancel"), or domain vocabulary.
- **Calibration is enough** (`calibrate` skill) when answers are right but over- or
  under-confident.
- **Use a full fine-tune** (`fine-tune` skill) only if a LoRA stops improving on held-out
  data while more data is available.

Before training, check the cheaper fix. For questions with a negation trap, a two-option
`choice` with neutral labels (`"A"`, `"B"`) and descriptions that spell out the negated case
can work better than a `noul` question. Measure it with the evaluate-only recipe in the
`calibrate` skill.

## What a LoRA can and cannot do (tell the user)

- It re-aligns what the encoder already represents. It cannot add knowledge the base model
  lacks.
- It improves the kinds of input it was trained on. In this repo's tests, an adapter trained
  on Vietnamese with diacritics did not improve Vietnamese without diacritics, nor English.
  Every writing style and language that matters must be in the training data.
- With little or repetitive data it memorises. Only a separate evaluation set shows the
  difference.

## Inputs

| Input | Default | Notes |
|---|---|---|
| Training file (`DATA`) | none | JSONL (format in the `calibrate` skill), or CSV with `text`/`label` columns. Path relative to the repo root. |
| Evaluation file (`--eval-data`) | none | **Ask for one.** 100 to 300 cases, never trained on, ideally from a different period or source. |
| Adapter name (`NAME`) | none | Letters, digits, `-`, `_`, `.`. Output goes to `training/out/<NAME>/`. |
| Base (`--base`) | `multilingual` | Must be the checkpoint the server runs. |
| Machine | | An NVIDIA GPU is strongly preferred. CPU works for a few hundred cases, slowly. |

Data guidance (rough guides, not measured limits):

- About 500 to a few thousand labelled cases. More varied, realistic data beats more epochs.
- Questions are worded exactly as the application sends them.
- Every answer is reasonably represented. Include **minimal pairs** that differ only in
  negation ("hủy giúp tôi" / "đừng hủy giúp tôi"), plus every spelling variant the traffic
  has (with and without diacritics, typos, mixed language).
- LLM-generated variants are acceptable, but someone must check their labels: a generated
  "negated" sentence often keeps its original meaning.
- No near-duplicates across the training and evaluation files.
- Labelled data under `training/data/` is gitignored apart from `example.jsonl`. Never commit
  the user's data.

## Procedure

On Windows use `mingw32-make` for `make`. The Make targets call `training/.venv`'s Python.

### 1. Set up the training machine (once)

```sh
git clone https://github.com/qxbao/babayaga.git && cd babayaga
python scripts/fetch_models.py multilingual
cd training
uv venv --python 3.12
uv pip install torch --index-url https://download.pytorch.org/whl/cu128   # match the machine's CUDA
uv pip install -r pyproject.toml                                          # upstream laya at the pinned commit
cd ..
```

Check with `training/.venv/bin/python -c "import torch, laya; print(torch.cuda.is_available())"`.

### 2. Validate the data

```sh
make train-lora DATA=<train file> NAME=<name> ARGS="--eval-data <eval file> --dry-run"
```

It prints `train items N, calibration items N, eval items N, skipped {...}` and the number of
optimizer updates. Then:

- Investigate any non-empty `skipped`. `options_collapsed` / `options_beyond_max_len` mean
  the options are too long for the head budget: shorten the descriptions.
- A bad label stops the run with a `ValueError` naming it.
- Fewer than about 100 optimizer updates on small data: raise `--epochs`.

`make calibrate DATA=<file> NAME=check ARGS="--dry-run"` validates the same file with the
Rust engine, which is stricter about the `noul` schema.

### 3. Train

```sh
make train-lora DATA=<train file> NAME=<name> ARGS="--eval-data <eval file>"
```

Defaults: rank 16, alpha 32, dropout 0.05, all four projections (`attn.Wqkv`, `attn.Wo`,
`mlp.Wi`, `mlp.Wo`) on every layer, 4 epochs, learning rate 2e-4 cosine, micro-batch 8 ×
grad-accum 4. Useful changes:

| Situation | Change |
|---|---|
| Small data (< 1000 cases), or the evaluation got worse | `--rank 8`, `--epochs 2` or 3, `--label-smoothing 0.1` |
| Choice answers that may depend on option position | `--shuffle-options choice` |
| Out of GPU memory | `--micro-batch 4 --grad-accum 8`, or `--gradient-checkpointing on` |
| Large, varied data and the evaluation still improving | `--rank 32`, more epochs |
| Re-running under the same name | `--force` (ask first: it overwrites `training/out/<name>/`) |

`training/lora.py --help` lists every option.

### 4. Judge the result

At the end the script prints a table on the evaluation file:

```text
on 240             before     after
accuracy           0.6000     0.9000
loss               2.6100     0.2200
ece                0.3200     0.0800
mean_confidence    ...        ...
(<eval source>)
```

- Look at **accuracy** first. `before` is the base model, since the LoRA starts as a no-op.
- If the source line says `calibration slice (in-sample ...)`, no evaluation file was given.
  The numbers are then optimistic. Say so, and do not present them as the adapter's quality.
- Check `epoch_loss` in `training/out/<name>/train_report.json`. If training loss keeps
  falling while evaluation accuracy barely moves, the adapter memorised the data: retrain with
  fewer epochs, a lower rank, or more varied data.
- A warning about prior collapse means the model answers almost the same option for
  everything. Check the class balance of the data.

Output in `training/out/<name>/`: `adapter_model.safetensors`, `adapter_config.json`
(LoRA settings and fitted temperatures), `train_report.json`, `babayaga-manifest.json`.

### 5. Install on the serving machine

```sh
rsync -a training/out/<name>/ <server>:babayaga/adapters/multilingual/<name>/
curl -X POST http://127.0.0.1:7885/v1/adapters/reload
curl http://127.0.0.1:7885/v1/adapters                  # confirm it loaded
```

The server checks every delta's shape against the checkpoint and refuses an adapter that does
not fit. Requests select it with `"model": "multilingual:<name>"`. Requests without it keep
using the base model.

### 6. Verify on the serving engine

The Python numbers come from PyTorch in fp32. The server runs the Rust engine, usually with
q8_0. Measure the evaluation file there, for both base and adapter:

```sh
make calibrate DATA=<eval file> NAME=eval ARGS="--holdout 0 --dry-run"
make calibrate DATA=<eval file> NAME=eval ARGS="--holdout 0 --dry-run --adapter <name>"
```

Compare the `before` lines. Accuracy should match the Python table within a point or two. A
larger gap is a bug: report it with both outputs.

### 7. Report to the user

Include:

- the data used (training and evaluation counts, and anything skipped);
- the settings, if they differ from the defaults;
- the before/after accuracy on the evaluation file, from both Python and the Rust check;
- signs of overfitting, if any;
- the adapter's location and the `"model"` value requests must send.

Point out what the evaluation file does not cover. For example: "no text without diacritics
was evaluated".

Later, temperatures can be refreshed on new labelled data without retraining, using the
`calibrate` skill with `ARGS="--adapter <name>"`.
