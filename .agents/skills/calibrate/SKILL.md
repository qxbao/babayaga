---
name: calibrate
description: Fit confidence temperatures for the babayaga server on labelled data (pure Rust, no GPU or Python) and install them as an adapter. Use when asked to calibrate or recalibrate a model or LoRA adapter, fix over-confident answers, suggest a min_confidence threshold, or measure how accurate the served model is on a labelled file.
---

# Calibrate

Calibration rescales each answer's `confidence` so that it matches how often the model is
right on the user's data. It fits one temperature per question type (`choice`, `score`,
`noul`) and writes them into an adapter folder that the server picks per request.

It does **not** change which option ranks first, so it never fixes wrong answers. If accuracy
is the problem, say so and point to the `train-lora` skill.

The user guide is `README.md`, section "Adapting the model to your data". This skill is the
procedure for doing the work.

## Before you start

Confirm these with the user, or take them from the request:

| Input | Default | Notes |
|---|---|---|
| Labelled data file | none | JSONL in the format below. CSV is not accepted here. |
| Adapter name (`NAME`) | none | Folder `adapters/<model>/<NAME>/`. Letters, digits, `-`, `_`, `.`; must not start with `.`. |
| Language (`--lang`) | all languages | With `--lang vi` the fit only applies to requests that send `"lang": "vi"`. |
| Existing LoRA (`--adapter X`) | none | Recalibrates adapter `X`. Its tensors are kept. |
| `DEVICE` / `QUANT` | `cpu` / `auto` (q8_0 on CPU) | Use the same values the server runs with. |
| Model (`MODEL`) | `multilingual` | Must match the served checkpoint. |

Preconditions:

- `models/<MODEL>/model.safetensors` exists. If it does not, run `make models`.
- On Windows, use `mingw32-make` instead of `make`, and make sure `~/.cargo/bin` is on `PATH`.
  `make calibrate` builds the release binary first.

## Data format (shared with training)

Each line is a JSON object with `state`, `questions` and either `expected` or `gold`:

```json
{"state": "Làm ơn đừng hủy gói của tôi.", "questions": {"cancel": {"type": "noul", "instructions": "Khách hàng có muốn hủy dịch vụ không?", "criteria": {"false": "Không muốn hủy", "true": "Muốn hủy dịch vụ"}}}, "expected": {"cancel": false}}
```

- `choice`: `criteria` is `{label: description}` or `[label, ...]`. `expected` is a label.
- `noul`: `criteria` is optional `{"false": ..., "true": ...}`. `expected` is `true`/`false`
  (also `"yes"`/`"no"`, `1`/`0`). `if_false` / `if_true` are rejected.
- `score`: `criteria` is an array of levels, lowest first. `expected` is the level index from
  0. A fraction such as `1.5` splits the weight between two levels.
- `gold`: `{"qid": {"probabilities": {...}}}` instead of `expected`. Keys are labels for
  `choice`, `"false"`/`"true"` for `noul`, and `"0"`, `"1"`, ... for `score`.
- The questions must be worded exactly as the application sends them. A calibration fitted
  on one wording does not carry over to another.

## Procedure

### 1. Validate the data

```sh
make calibrate DATA=<file> NAME=check ARGS="--dry-run"
```

This loads the model, reads every row and writes nothing. It stops at the first bad row with
a message like `row 12: ... label for 'department': 'refund' is not one of [...]`. Fix the
data, or report the problem to the user, before going on.

Common errors:

- A label that is not in `criteria`: usually a typo, or a mismatch between label and
  description.
- A `noul` written with `if_false` / `if_true`: rewrite it as
  `"criteria": {"false": ..., "true": ...}`.
- A `score` answer outside `0..levels-1`: the answer was written as a 1-based value.

### 2. Check that there is enough data

The dry run prints how many answers there are per question type:

- A type needs at least 10 answers (`--min-type-n`) to be fitted. With fewer, it keeps its
  current temperature (`kept: n < --min-type-n`).
- A per-option-count bucket (e.g. `choice:3`) needs 2000 answers (`--min-bucket-n`).
- 20% of the answers are held out to measure the result (`--holdout 0.2`). Under 100
  measured answers the report warns that the numbers are noisy. Tell the user if so.

### 3. Fit and write

```sh
make calibrate DATA=<file> NAME=<name> ARGS="--lang vi"                       # new calibration-only adapter
make calibrate DATA=<file> NAME=<lora> ARGS="--adapter <lora>"                # recalibrate a LoRA in place
make calibrate DATA=<file> NAME=<new> ARGS="--adapter <lora>"                 # copy of a LoRA with new temperatures
make calibrate DATA=<file> NAME=<name> QUANT=q8_0 DEVICE=cpu ARGS="..."       # match the server explicitly
```

- If the target folder already exists, the command refuses to run. Ask the user before
  adding `--force`. Recalibrating in place (`NAME` equal to `--adapter`) needs no `--force`.
- Other flags: `--holdout`, `--seed`, `--min-type-n`, `--min-bucket-n`, `--target-error`
  (default 0.05), `--batch` (default 32).

Output in `adapters/<model>/<name>/`:

- `adapter_config.json`: the temperatures. For a LoRA it also holds the LoRA settings.
- `calibration_report.json`: the fit plus before/after metrics.
- `adapter_model.safetensors`: only when copying from `--adapter`.

`adapters/` is gitignored. Do not commit adapters or the user's data.

### 4. Read the report

```text
  choice T 1.000 -> 4.170
  noul   T 1.000 -> 5.000
  note: noul fitted T=182.492, clamped to 5.000
  before   n=86    acc=0.570  nll=3.1672  ece=0.3210  mean_conf=0.876
  after    n=86    acc=0.570  nll=1.0872  ece=0.1695  mean_conf=0.662
[calibrate] min_confidence 0.700 answers 58% at 96.0% accuracy (target error 5.0%)
```

- `acc` is the same before and after. If it is low, calibration is not enough; recommend
  `train-lora`.
- `ece` (lower is better, about 0.05 or less is good) and `nll` (lower is better) should fall
  from `before` to `after`.
- Compare `mean_conf` with `acc`. If `mean_conf` is well above `acc`, the model was
  over-confident.
- `T > 1` means the model was over-confident; `T < 1` means it was too cautious.
- A fit **clamped at 5** means the model has almost no signal on that question type. Say so
  plainly: those answers are close to guesses until the model is trained.
- `min_confidence` is the suggested threshold for the application: accept answers whose
  `confidence` is at or above it, and route the rest to a person. "No min_confidence reaches
  X% error" means no threshold meets the target on this data.

### 5. Install and check

The server reads `adapters/` at start. To pick up a new adapter without a restart:

```sh
curl -X POST http://127.0.0.1:7885/v1/adapters/reload
curl http://127.0.0.1:7885/v1/adapters                       # confirm it is listed
curl http://127.0.0.1:7885/v1/systemone -H 'Content-Type: application/json' \
  -d '{"model": "multilingual:<name>", "lang": "vi", "state": "...", "questions": {...}}'
```

The response carries `"adapter": "<name>"`. Without `"model"`, requests use the base model,
so existing clients are unaffected.

### 6. Report to the user

Include:

- the before/after `acc`, `ece` and `nll`, and on how many held-out answers they were measured;
- the fitted temperatures, and any clamped ones with what that means;
- the suggested `min_confidence` and its coverage;
- where the adapter was written, and the `"model"` / `"lang"` values requests must send;
- whether accuracy is good enough, or whether the next step is a LoRA adapter.

## Evaluate only (no fit)

To measure the model as currently served on a labelled file, for example an evaluation set
or a LoRA before and after:

```sh
make calibrate DATA=<eval file> NAME=eval ARGS="--holdout 0 --dry-run"                    # base model
make calibrate DATA=<eval file> NAME=eval ARGS="--holdout 0 --dry-run --adapter <name>"   # with an adapter
```

Read the `before` line: it is the served model's accuracy and calibration on every row. In
this mode the `after` line is fitted and measured on the same rows, so it is optimistic.
Ignore it.

## Do not

- Report numbers measured on the rows that were also fitted as if they were held out.
- Calibrate with one `QUANT` and serve with another. The differences are small, but the fit
  belongs to the engine it was measured on.
- Use an adapter with a different base model. The server refuses an adapter whose shapes do
  not fit, and warns when the recorded base differs.
