---
name: fine-tune
description: Fully fine-tune a Laya checkpoint for the babayaga server with upstream laya-train, check it on held-out data, and serve it as a new model. Use when asked for a full fine-tune or a new checkpoint, or when a LoRA adapter has stopped improving and more labelled data is available.
---

# Full fine-tune

A full fine-tune trains every weight of the checkpoint, or only the decision heads with
`--freeze-encoder`. It produces a new model of about 650 MB, not an add-on.
`training/train.py` runs upstream `laya-train` against the pinned base checkpoint and adds a
`babayaga-manifest.json` recording what was run.

The user guide is `README.md`, section "Adapting the model to your data". Setup details are
in `training/README.md`.

## Prefer a LoRA first

Compared with a LoRA adapter (`train-lora` skill), a full fine-tune:

- needs more data (several thousand cases) and more GPU memory;
- runs as its own server process (`MODEL=<name>`) instead of being chosen per request;
- can drift on inputs it was not trained on, because every weight moves.

Recommend it only when a LoRA trained on the same data has plateaued on the evaluation file
and more varied data is available, or when the user asks for it explicitly. Say which case
applies.

## Inputs

| Input | Default | Notes |
|---|---|---|
| Training file (`DATA`) | none | JSONL (format in the `calibrate` skill) or CSV (`--text-column`, `--label-column`, `--question-id`, `--instructions`). Path relative to the repo root. |
| Evaluation file (`--eval-data`) | none | **Ask for one.** Without it, `laya-train` reports in-sample numbers (`"is_held_out": false`). |
| Name (`NAME`) | none | Output goes to `training/out/<NAME>/`; it is served as `models/<NAME>/`. |
| Base (`--base`) | `multilingual` | A folder in `models/`. |
| Machine | | An NVIDIA GPU. CPU only works for smoke tests. |

The data guidance in the `train-lora` skill applies here too: realistic and varied inputs,
minimal pairs for negation, every spelling variant, no overlap with the evaluation file, and
no user data in git.

## Procedure

On Windows use `mingw32-make` for `make`. Setting up the training machine is the same as in
the `train-lora` skill, step 1.

### 1. Validate the data

```sh
make train DATA=<train file> NAME=<name> ARGS="--eval-data <eval file> --dry-run"
```

`laya-train --dry-run` builds the items and prints counts and the optimizer budget without
loading weights. Investigate any non-empty `skipped`. Validate the file with the Rust engine
as well: `make calibrate DATA=<file> NAME=check ARGS="--dry-run"`.

### 2. Train

```sh
make train DATA=<train file> NAME=<name> ARGS="--eval-data <eval file>"
```

`train.py` handles `--data`, `--name`, `--base`, `--models-dir` and `--out-dir`. It passes
every other option to `laya-train`. The useful ones (`laya-train --help` lists all):

| Option | Default | Use |
|---|---|---|
| `--epochs` | 4 | Small data needs more epochs to reach a similar number of updates. |
| `--encoder-lr` / `--head-lr` | 2.5e-5 / 1e-4 | Lower `--encoder-lr` if evaluation accuracy drops after the first epoch. |
| `--micro-batch` / `--grad-accum` | 8 / 8 | Lower the micro-batch when out of GPU memory. |
| `--freeze-encoder` | off | Heads only. Cheaper, but upstream reports it gains much less than a full fine-tune. |
| `--shuffle-options` | off | Random option order for choice questions. |
| `--label-smoothing` | 0 | 0.1 on small or noisy data. |
| `--loss` | `rlcd` | `soft-ce` drops the RLCD term; upstream measured no gain from that term on its typed-decisions split. |
| `--device` | `auto` | `cuda`, `cpu`, `mps`. |

### 3. Judge the result

`laya-train` prints a before/after table and writes `training/out/<name>/train_report.json`:

- Check `is_held_out`. If it is `false`, the numbers come from the calibration slice the
  temperatures were fitted on. Say so, and do not present them as the model's quality.
- Look at accuracy first, then loss and ECE. `by_type` breaks them down per question type.
- Read `calibration.<type>.issues`. For example, "not fitted: fewer than 10 items" means
  that type kept temperature 1.0.
- If the evaluation shows the fine-tune barely beating the base model, the problem is more
  likely the data than the method. Tell the user.

### 4. Install on the serving machine

The output has the same layout as the base checkpoint (`model.safetensors`, `encoder/`,
`tokenizer/`, `rl_agent_config.json`, `questions.json`, reports). `laya-train` also writes a
full duplicate in `checkpoint_latest/`. Skip it when copying:

```sh
rsync -a --exclude checkpoint_latest training/out/<name>/ <server>:babayaga/models/<name>/
make serve MODEL=<name>                      # a separate server process, e.g. with PORT=7886
curl http://127.0.0.1:7886/health            # "model" should be <name>
```

A fine-tuned model is a new base. Adapters trained or calibrated for `multilingual` do not
apply to it; its own adapters go in `adapters/<name>/`.

### 5. Verify on the serving engine

```sh
make calibrate MODEL=<name> DATA=<eval file> NAME=eval ARGS="--holdout 0 --dry-run"
make calibrate MODEL=multilingual DATA=<eval file> NAME=eval ARGS="--holdout 0 --dry-run"
```

Compare the `before` lines (fine-tune against base) and check that accuracy agrees with
`laya-train`'s table. `make parity` covers only the pinned base checkpoints. A fine-tuned
model answers differently by design, so the evaluation file is the test.

To refresh temperatures later without retraining, use the `calibrate` skill with
`MODEL=<name>`.

### 6. Report to the user

Include:

- the data counts, and anything skipped;
- the options that differ from the defaults;
- before/after on the evaluation file, from both `laya-train` and the Rust check, and whether
  it is held out;
- calibration issues;
- the model's location, and how to start a server for it;
- a comparison with the LoRA result, if there is one.
