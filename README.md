# babayaga

A Rust inference engine and server for [Laya](https://github.com/NandhaKishorM/laya) decision
models, kept in step with the upstream Python reference through golden parity tests.

## Layout

| Path | What it is |
|---|---|
| `crates/laya-core` | Tokenizer, sequence building, config, weight loading, LoRA, answer decoding, language routing |
| `crates/laya-cpu` | CPU backend (AVX2/AVX-VNNI/NEON kernels, `q8_0` / `q4_0` / `fp16` / `fp32`) |
| `crates/laya-cuda` | CUDA backend (driver loaded at runtime; prebuilt PTX used when `nvcc` is absent) |
| `crates/laya-wgpu` | WebGPU backend (Vulkan / DX12 / Metal) |
| `crates/laya-wasm` | Browser bindings over `laya-wgpu` |
| `crates/parity-tests` | Golden parity checks against the upstream Python reference (`make parity`) |
| `fixtures/golden/` | Goldens copied from upstream `laya-rust/tests/golden` |
| `sync/` | `upstream.lock` (pinned upstream commit + checkpoint revisions and sha256), `watch.json`, `sync.py` |
| `scripts/fetch_models.py` | Downloads and verifies the pinned checkpoints into `models/` |
| `training/` | LoRA adapters and full fine-tunes on a separate GPU machine, on upstream Laya (see `training/README.md`) |
| `crates/babayaga-server` | `babayaga` binary: `serve` (HTTP, with LoRA / calibration adapters) and `calibrate` |

The engine is a Rust port of the Python reference: the Python package defines tokenization,
sequence building and answer decoding, and this repository has to reproduce them exactly.

## Requirements

- Rust stable (1.88 or newer); `rust-toolchain.toml` pins the channel.
- GNU make (on Windows, `mingw32-make` from WinLibs/MSYS2 works).

## Quick start

```sh
make help     # list targets
make models   # download the pinned checkpoint(s) into models/ and verify sha256
make build    # release build of the whole workspace
make test     # unit tests
make parity   # compare the engine with the upstream goldens
make serve    # serve models/multilingual on http://127.0.0.1:7885 (CPU, q8_0)
```

GPU backends are behind cargo features: `make build-gpu`, then `make serve DEVICE=cuda` or
`DEVICE=wgpu`. The CUDA driver is loaded at runtime, so the build works without the CUDA toolkit.

### Quantization

The server quantizes weights when it loads them: `make serve QUANT=q8_0` (the CPU default),
`fp32`, `fp16`, `w8a16` or `q4_0`. Measured on CPU against fp32, on 544 answers from the
Vietnamese test set and the negation cases:

| `QUANT` | Answers that change | Mean probability shift | Latency (p50) | Model memory |
|---|---|---|---|---|
| `fp32` | – | – | 288 ms | 479 MB |
| `q8_0` | 13 (2.4%) | 0.017 | 259 ms | 137 MB |
| `q4_0` | 67 (12%) | 0.11 | 867 ms | 78 MB |

Keep `q8_0`. `q4_0` changes too many answers and is slower on CPU; use it only after
measuring it on your own evaluation file. On GPU the backend substitutes what it supports
(CUDA runs `fp16` or `w8a16`, WebGPU runs `fp32` or `q8_0`), and the server warns when it does.

`make quantize QUANT=q8_0` writes a pre-quantized copy to `quantized/q8_0/<model>/`, served
with `make serve MODELS_DIR=quantized/q8_0`; `QUANT=auto` then takes the pack's format. It
saves only 100 to 170 MB, because the token embeddings stay fp16. Two things are not yet
explained: a pack's answers are not bit-identical to quantizing at load time, and one run
measured the q8_0 pack at about twice the latency. Check both before relying on packs.

## Adapting the model to your data

The base model answers general questions in many languages. On your own traffic it can be
wrong (a domain it has not seen, text without diacritics, negation) or sure of itself when it
should not be. Three tools address that, cheapest first:

| | Calibration | LoRA adapter | Full fine-tune |
|---|---|---|---|
| Changes | how confident the answers are | the answers, through a small add-on | the whole model |
| Fixes wrong answers | no | yes | yes |
| Runs on | the serving machine, Rust only | a GPU machine with Python (CPU works, slowly) | a GPU machine with Python |
| Labelled data | a few hundred answers | about 500 to a few thousand cases | several thousand cases |
| Output | `adapters/<model>/<name>/`, a few KB | `adapters/<model>/<name>/`, about 14 MB | `models/<name>/`, about 650 MB |
| Serving | chosen per request; many per server | chosen per request; many per server | one server per model |

A usual path:

1. Label a sample of real requests (step 1 below).
2. Calibrate the base model on it (step 2). The report shows the base model's accuracy on
   your data. If that is good enough, you are done.
3. If not, train a LoRA adapter on the same kind of data (step 3) and compare it on cases it
   did not see.
4. Use a full fine-tune only if a LoRA adapter stops improving.

The data amounts in the table are rough guides, not measured limits. More data that looks
like your real traffic helps more than more epochs.

### Step 1: prepare labelled data

All three tools read the same file: JSONL (UTF-8, one JSON object per line). Each line holds
the input, the questions your application asks, and the correct answers:

```json
{"state": "Tôi bị trừ tiền hai lần cho hoá đơn 4411, nhờ shop hoàn lại giúp.",
 "questions": {
   "department": {"type": "choice", "instructions": "Which team should handle this request?",
                  "criteria": {"billing": "invoices, payments, refunds",
                               "tech": "bugs, outages, login problems",
                               "sales": "quotes, new purchases"}},
   "cancel":     {"type": "noul", "instructions": "Does the customer ask to cancel the service?",
                  "criteria": {"false": "no cancellation request", "true": "asks to cancel"}},
   "urgency":    {"type": "score", "instructions": "How urgent is this?",
                  "criteria": ["not urgent", "can wait a day", "needs action today"]}},
 "expected": {"department": "billing", "cancel": false, "urgency": 2}}
```

The example is spread over several lines here for reading. In the file, each case must be on
a single line.

| Question type | `criteria` | Answer in `expected` |
|---|---|---|
| `choice` | `{"label": "description", ...}` or `["label", ...]` | one label, e.g. `"billing"` |
| `noul` (yes/no) | optional: `{"false": "...", "true": "..."}` | `true` / `false` (also `"yes"`/`"no"`, `1`/`0`) |
| `score` | an array of levels, lowest first | the level's position from 0, e.g. `2` for the third level |

Things that matter:

- **Ask the questions exactly as your application does**: same ids, instructions and criteria
  text. The model reads the criteria, so an adapter learns the wording it was trained on.
- **Use real inputs as users write them**: typos, missing diacritics, mixed languages, long
  messages.
- **Cover every answer** reasonably evenly. Include the hard cases you care about, such as
  negations ("please do *not* cancel").
- **Keep a separate evaluation file** (100 to 300 cases) that is never used for training.
  Without one, the "after" numbers are measured on data the tool has already seen
  and look better than they are. Avoid near-duplicates across the two files.
- A line does not need an answer for every question. A question with no answer is skipped.
- For a noul, write the option texts as `"criteria": {"false": ..., "true": ...}`.
  `if_false` / `if_true` are not part of the Laya schema and are rejected.
- When the right answer is uncertain, give probabilities instead of `expected`:
  `"gold": {"department": {"probabilities": {"sales": 0.8, "billing": 0.2}}}`.
- Training (not calibration) also reads a CSV file with a `text` and a `label` column; each
  row becomes one `choice` question.

To check a file without changing anything, run a dry run. It stops at the first bad line and
names it:

```sh
make calibrate DATA=data/tickets.jsonl NAME=check ARGS="--dry-run"
# [babayaga] error: invalid question: row 12: invalid question: label for 'department': 'refund' is not one of ["billing", "tech", "sales"]
```

`training/data/example.jsonl` holds a few more examples. Git ignores everything else in
`training/data/`, so labelled data kept there stays on your machine.

### Step 2: calibrate

**What it does.** Every answer comes with a `confidence`. Calibration rescales those numbers
so that answers given with confidence 0.9 are right about 90% of the time on your data. It
does not change which option ranks first, so it cannot fix a wrong answer (the averaged value
of a `score` can shift a little). It tells you when to trust the model and when to hand a
request to a person.

**What you need.** The server built (`make build`), the model downloaded (`make models`) and
a labelled file from step 1. At least 10 answers per question type are needed to fit
anything; a few hundred give numbers worth trusting. No GPU and no Python.

**Run it:**

```sh
make calibrate DATA=data/tickets.jsonl NAME=vi-calib ARGS="--lang vi"
```

- `NAME` is the adapter's name, the folder `adapters/multilingual/vi-calib/`.
- `--lang vi` makes the fit apply only to requests that send `"lang": "vi"`. Leave it out to
  apply it to every request.
- 20% of the answers are kept aside (`--holdout`) to measure the result. `--dry-run` reports
  without writing.

**Read the report.** This is the base model on 240 made-up Vietnamese support tickets:

```text
[calibrate] 480 labelled questions from 240 rows (0 unlabelled) in 76.5s
[calibrate] 394 samples fitted, 86 held out
  choice T 1.000 -> 4.170
  noul   T 1.000 -> 5.000
  note: noul fitted T=182.492, clamped to 5.000
[calibrate] measured on held-out rows:
  before   n=86    acc=0.570  nll=3.1672  ece=0.3210  mean_conf=0.876
  after    n=86    acc=0.570  nll=1.0872  ece=0.1695  mean_conf=0.662
[calibrate] no min_confidence reaches 5.0% error on this data
[calibrate] warning: only 86 samples measured; these numbers are noisy
```

- `acc` is the share of correct answers. Calibration leaves it unchanged. Here 57% is too
  low, so this data calls for a LoRA adapter (step 3).
- `mean_conf` against `acc`: before calibration the model claimed 88% confidence while being
  right 57% of the time. After calibration it claims 66%.
- `ece` is the average gap between confidence and accuracy. Lower is better; below about 0.05
  is well calibrated.
- `nll` measures how much probability went to the right answer. Lower is better.
- `T` is the fitted temperature. Above 1 the model was over-confident; below 1 it was too
  cautious. A fit clamped at 5 means the model has almost no signal on that question type
  (here: yes/no questions in Vietnamese). Only training can help there.
- `min_confidence` is a suggested threshold: your application accepts answers whose
  `confidence` is at or above it and sends the rest to a person. A line such as
  `min_confidence 0.700 answers 58% at 96.0% accuracy` means 58% of requests would be handled
  automatically, with 96% of those right. Here no threshold reaches the target. Set the error you accept
  with `--target-error` (default 0.05).
- Below about 100 measured answers the numbers are noisy, and the report warns about it.

The full report is saved in `calibration_report.json` beside the adapter.

**Use it.** Restart the server, or reload adapters, then ask for the adapter by name:

```sh
curl -X POST localhost:7885/v1/adapters/reload
curl localhost:7885/v1/systemone -d '{"model": "multilingual:vi-calib", "lang": "vi",
  "state": "...", "questions": {...}}'
```

Calibrate again whenever the traffic changes or the questions are reworded.

### Step 3: train a LoRA adapter

**What it does.** A LoRA adapter is a small add-on (about 1% of the model's weights) trained on
your data. The base model stays unchanged. The server applies the adapter only to requests
that ask for it, so one server can hold several adapters, for example one per language or per
customer.

**What you need.**

- Labelled data from step 1: a training file and a separate evaluation file.
- A machine with an NVIDIA GPU, Python 3.12 and several GB of disk for PyTorch. A CPU works for small
  experiments but is much slower.
- The base model on that machine.

**1. Set up the training machine** (once):

```sh
git clone https://github.com/qxbao/babayaga.git && cd babayaga
python scripts/fetch_models.py multilingual
cd training
uv venv --python 3.12
uv pip install torch --index-url https://download.pytorch.org/whl/cu128   # match your CUDA version
uv pip install -r pyproject.toml
cd ..
```

Without `uv`: `python -m venv training/.venv`, activate it, then the same two `pip install`
lines.

**2. Check the data** (counts the cases and the training steps, trains nothing):

```sh
make train-lora DATA=training/data/tickets.jsonl NAME=vi-tickets ARGS="--dry-run"
```

**3. Train:**

```sh
make train-lora DATA=training/data/tickets.jsonl NAME=vi-tickets \
    ARGS="--eval-data training/data/tickets-eval.jsonl"
```

The defaults (4 epochs, rank 16, learning rate 2e-4) are a reasonable start. Useful options:

- `--epochs`: more passes over the data. Raise it on small data if the evaluation still
  improves; lower it if evaluation gets worse while training loss keeps falling.
- `--rank`: adapter size. 8 is smaller; 32 learns more but needs more data.
- `--micro-batch 4`: use it if the GPU runs out of memory.

At the end, the adapter is calibrated on 10% of the training data that was kept aside. The
script prints accuracy, loss and calibration before and after, measured on `--eval-data`.
Judge the adapter by those numbers, and by accuracy above all.

**4. Install it on the serving machine.** The output is in `training/out/vi-tickets/`. Copy
the folder and reload:

```sh
rsync -a training/out/vi-tickets/ server:babayaga/adapters/multilingual/vi-tickets/
curl -X POST localhost:7885/v1/adapters/reload
```

Requests then pick it with `"model": "multilingual:vi-tickets"`. Requests without that field
still use the plain base model, so you can compare the two side by side.

**5. Later**, recalibrate it on fresh labelled data without retraining. This runs on the
serving machine:

```sh
make calibrate DATA=new.jsonl NAME=vi-tickets ARGS="--adapter vi-tickets"
```

An adapter works only with the model it was trained on. The server refuses one that does not
fit.

### Full fine-tune

This trains every weight and produces a new model instead of an add-on. The setup is the same
as for LoRA:

```sh
make train DATA=training/data/tickets.jsonl NAME=tickets-v1 \
    ARGS="--eval-data training/data/tickets-eval.jsonl"
rsync -a --exclude checkpoint_latest training/out/tickets-v1/ server:babayaga/models/tickets-v1/
make serve MODEL=tickets-v1          # on the server
```

It needs more data and GPU memory, and each fine-tuned model runs as its own server. Try a
LoRA adapter first. See `training/README.md` for every option.

### Serving reference

The server loads every folder under `adapters/<model>/` at start. An adapter is a folder with
`adapter_config.json` and, for a LoRA, `adapter_model.safetensors` (PEFT layout, targets
`attn.Wqkv`, `attn.Wo`, `mlp.Wi`, `mlp.Wo`). A folder with only `adapter_config.json` is a
calibration-only adapter.

| Request | Result |
|---|---|
| `"model"` left out, or `"multilingual"` | base model |
| `"model": "multilingual:vi-tickets"` or `":vi-tickets"` | base model with the adapter |
| unknown adapter | 404 |
| a base model this server does not serve | 422 |

```sh
curl localhost:7885/v1/adapters                 # what is loaded
curl -X POST localhost:7885/v1/adapters/reload  # re-read adapters/ without restarting
```

Reload has no authentication. Keep the server on localhost (the default) or behind a proxy
that guards `/v1/adapters/reload`.

## Staying in sync with upstream Laya

Upstream (`NandhaKishorM/laya`, Python) defines what the engine must produce. Syncing is not a
git merge: changes to tokenization, sequence building, routing or decoding are ported by hand,
and the goldens prove the port agrees.

```sh
make sync-check     # upstream commits since sync/upstream.lock touching watched paths, per Rust module
# ...port what changed (upstream's own Rust port in laya-rust/src is a good reference)...
make sync-goldens   # copy upstream goldens into fixtures/golden
make parity         # must pass
make sync-bump      # record the upstream commit in sync/upstream.lock, then commit
```

`sync/watch.json` maps each watched upstream file to the modules that port it. Checkpoint pins
move separately with `make models-update`.

## License

Apache-2.0. See `LICENSE` and `NOTICE`.
