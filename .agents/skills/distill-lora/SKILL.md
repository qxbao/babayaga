---
name: distill-lora
description: Train a LoRA adapter without labelled data, by self-distillation on a training task under training/tasks/ (for example vi_noisy, Vietnamese without diacritics, teencode and abbreviations), measure it without labels and install it. Use when asked to make the model understand a writing style or noise it handles worse than clean text, and there is no labelled data; with labelled data use train-lora.
---

# Train a LoRA adapter by self-distillation

The base model answers clean text better than noisy text (missing diacritics, teencode,
abbreviations). Self-distillation needs no labels:

1. the served base model answers questions about clean text (the teacher), saved as `gold`
   probabilities (`training/distill.py`);
2. a task's noise makes noisy copies that keep those answers (`training/augment.py`);
3. a LoRA is trained on them (`training/lora.py --loss soft-ce`);
4. the adapter is compared, on noisy text, with the base model on clean text
   (`training/consistency.py`).

What lives where: the tools above and `training/common/` are shared. Everything specific to one
kind of noise is a task package, `training/tasks/<task>/`, whose `README.md` gives its data
sources, licences and exact commands. **Read that README first**; this skill is the procedure
around it. `training/README.md`, section "Tasks and shared tools", describes the split.

## What to tell the user up front

- The adapter learns to answer noisy text *as the base model answers clean text*. It does not
  become more correct: where the base model is wrong on clean text, the adapter is wrong too.
- All numbers here compare the model with itself. They say nothing about accuracy. Accuracy
  needs labelled data (`train-lora`, `calibrate` skills).
- An adapter learns the question wording it was trained with. If the user's application has
  its own questions, use them (`--questions`) instead of the task's general set.

## Inputs

| Input | Default | Notes |
|---|---|---|
| Task | none | Folder under `training/tasks/`, e.g. `vi_noisy`. |
| Questions | the task's `questions.json` | **Ask** whether the application has its own question set. |
| Clean text | the task README's sources | Real traffic (unlabelled logs) beats public corpora. Ask if any exists. |
| Adapter name | none | e.g. `vi-noisy`. Output goes to `training/out/<name>/`. |
| Base | `multilingual` | Must be the checkpoint the server runs. |
| Machine | | NVIDIA GPU for training. The teacher server runs on CPU too (about 0.8 texts/s with 8 questions). |

## Procedure

On Windows use `mingw32-make` for `make` and `.venv/Scripts/python.exe` for `.venv/bin/python`.
Commands below run from `training/` unless they start with `make`.

### 1. Set up the machine (once)

Follow step 1 of the `train-lora` skill (clone, `python scripts/fetch_models.py multilingual`,
the `training/.venv` with torch and upstream laya). The teacher is the Rust server, so the
machine also needs Rust (`rust-toolchain.toml`) and `make build`; for a GPU server,
`make build-gpu`. Check `torch.cuda.is_available()` as in `train-lora`.

### 2. Get the data

Run the download commands in `training/tasks/<task>/README.md`, into `training/data/<task>/`
(gitignored: never commit it). Report each source's licence to the user as the README states
it, and say plainly when it is unknown.

### 3. Start the teacher

```sh
make serve                          # CPU, q8_0; or DEVICE=cuda after make build-gpu
curl http://127.0.0.1:7885/health
```

Serve the base checkpoint with no adapter in the request. The served quantization should be
the one production uses where possible: CUDA runs fp16 / w8a16, CPU runs q8_0, and the two
differ slightly. Keep the same server for every measurement in steps 4 and 8.

### 4. Measure the gap

Run the task README's "gap" commands (`consistency.py`, real pairs and synthetic copies) with
`--limit 500 --report ...`. Read the `ALL` rows for `base noisy`:

- `agree` and `agree_c` (agreement where the teacher is confident) close to 1: the base model
  already copes. Tell the user an adapter is probably not worth it and stop unless they insist.
- Otherwise record the numbers: they are the "before" of the final report.

Read the `pairs that differ most`: they show what the noise breaks.

### 5. Distill

```sh
.venv/bin/python distill.py --task <task> <task README's inputs> --dry-run          # sample texts
.venv/bin/python distill.py --task <task> <task README's inputs> --limit 5000 -o data/<task>/distill.jsonl
```

Look at the dry-run sample: the texts must be clean (accented, for vi_noisy) and look like the
user's traffic, not menus, boilerplate or other languages. Tighten `--min-words`,
`--max-words` or the task's filter if not. An interrupted run continues with `--resume` and
the same arguments. Start with 3000 to 5000 texts; more varied sources beat more texts.

### 6. Add noise

Run the task README's `augment.py` command (train file plus a noisy-only eval file,
`--eval-variants-only`). Then read about 20 random lines of the train file. Check that noisy
copies still say the same thing; for vi_noisy, stripping diacritics can make a sentence truly
ambiguous ("đừng huỷ" / "dùng huỷ" → "dung huy"). Report what you saw.

### 7. Train

```sh
make train-lora DATA=training/data/<task>/train.jsonl NAME=<name> \
    ARGS="--eval-data training/data/<task>/eval.jsonl --loss soft-ce --dry-run"
make train-lora DATA=training/data/<task>/train.jsonl NAME=<name> \
    ARGS="--eval-data training/data/<task>/eval.jsonl --loss soft-ce"
```

Use `--loss soft-ce`: the targets are the teacher's probabilities. Settings and the
overfitting checks are those of the `train-lora` skill, steps 2 to 4. With `gold` rows, the
report's "accuracy" means agreement with the teacher's top answer on noisy text.

### 8. Install and measure

Install as in `train-lora` step 5 (`adapters/multilingual/<name>/`, then
`POST /v1/adapters/reload`, confirm with `GET /v1/adapters`). Run the step 4 commands again
with `--adapter <name>`. Judge:

| Row | Wanted |
|---|---|
| `lora noisy` | clearly above `base noisy`, close to 1 |
| `lora clean` | close to 1: the adapter must not change answers on clean text |

These are rough guides, not measured limits. If `lora clean` drops noticeably, the adapter is
drifting: retrain with fewer epochs, `--rank 8`, or more original (clean) rows in the training
mix. If `lora noisy` barely moves, check the noise matches the real pairs (step 4's worst
pairs) and add more varied text.

### 9. Report to the user

- sources and counts (texts distilled, train / eval rows, anything filtered), with licences;
- the gap before and after: `base noisy`, `lora noisy`, `lora clean`, `agree` and `agree_c`,
  for real pairs and synthetic copies;
- `lora.py`'s before/after table, and any sign of overfitting;
- where the adapter is and the `"model"` value requests send (`"multilingual:<name>"`);
- what was not measured: correctness (no labels), and any writing style not in the eval data.

Do not commit anything under `training/data/` or `training/out/`.
