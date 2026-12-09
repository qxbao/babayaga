# training

Training runs on a separate GPU machine, on top of upstream Laya at the commit pinned in
`sync/upstream.lock`. There are two ways to adapt a checkpoint:

| | `lora.py` (babayaga) | `train.py` (wraps upstream `laya-train`) |
|---|---|---|
| Trains | low-rank deltas on encoder projections; checkpoint frozen | the whole model (or the head with `--freeze-encoder`) |
| Output | adapter, a few MB: `adapters/<base>/<name>/` | full checkpoint, ~650 MB: `models/<name>/` |
| Serving | base + any number of adapters in one process, picked per request | one process per checkpoint |
| Fits | targeted fixes (a language, a domain, negation) | larger shifts, when an adapter is not enough |

Both use upstream's data format, loss (RLCD), training loop and temperature fitting. Upstream
itself has no LoRA; `lora.py` adds it around `laya.train.train_model`. Nothing here runs on the
serving machine, and serving needs neither Python nor torch.

## On the GPU machine

```sh
git clone https://github.com/qxbao/babayaga.git && cd babayaga
python scripts/fetch_models.py multilingual      # base checkpoint, verified against sync/upstream.lock

cd training
uv venv --python 3.12
# torch first, matching the machine's CUDA (see https://pytorch.org/get-started/locally/):
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -r pyproject.toml                  # upstream laya at the pinned commit
```

(Without `uv`: `python -m venv .venv`, activate it, then the same two `pip install` lines.)

## LoRA adapter

```sh
# check the data first: items built, calibration split, optimizer updates
.venv/bin/python lora.py --data data/tickets.jsonl --name vi-tickets --dry-run

.venv/bin/python lora.py --data data/tickets.jsonl --name vi-tickets \
    --eval-data data/tickets-eval.jsonl --epochs 4 --rank 16
```

Defaults: rank 16, alpha 32, dropout 0.05, all four projections (`attn.Wqkv`, `attn.Wo`,
`mlp.Wi`, `mlp.Wo`) on every layer, learning rate 2e-4 cosine, effective batch 32. `--targets`
and `--layers` narrow it; `--help` lists the rest. 10% of the items (at most 400) are held out
to fit temperatures with the adapter active, and the fit is stored in `adapter_config.json`, so
the adapter arrives calibrated. Without `--eval-data` the before/after table is measured on that
same calibration slice, which flatters the "after" column; give a separate eval file for numbers
you can trust.

Output in `out/<name>/`: `adapter_model.safetensors`, `adapter_config.json`, `train_report.json`
and `babayaga-manifest.json`. On the serving machine:

```sh
rsync -a out/vi-tickets/ server:babayaga/adapters/multilingual/vi-tickets/
curl -X POST localhost:7885/v1/adapters/reload           # or restart the server
# requests: {"model": "multilingual:vi-tickets", ...}
```

An adapter fits only the checkpoint it was trained on (the server rejects one whose shapes do
not match, and warns when its recorded base differs). Recalibrating later, on new labelled
data, needs no GPU: `make calibrate DATA=new.jsonl NAME=vi-tickets ARGS="--adapter vi-tickets"`.

## Full fine-tune

```sh
.venv/bin/python train.py --data data/tickets.jsonl --name tickets-v1 --dry-run
.venv/bin/python train.py --data data/tickets.jsonl --name tickets-v1 \
    --eval-data data/tickets-eval.jsonl --epochs 4
```

Any option `train.py` does not define is passed to `laya-train` (`--epochs`, `--micro-batch`,
`--freeze-encoder`, `--label-smoothing`, `--device`, ...). The output is a checkpoint in the
same layout as the base, which the Rust engine loads as is. `laya-train` also leaves a second
copy in `checkpoint_latest/`, which serving does not need:

```sh
rsync -a --exclude checkpoint_latest out/tickets-v1/ server:babayaga/models/tickets-v1/
make serve MODEL=tickets-v1                               # on the server
```

## Data

JSONL, one case per line: `state`, `questions`, and `expected` (one answer per question) or
`gold` (probabilities). The top-level `README.md`, section "Adapting the model to your data",
explains the format, how much data to collect and how to check a file. `data/example.jsonl`
shows the shape. Files in `data/` other than the example are ignored by git. Upstream's full
guide is `docs/finetune.md` in NandhaKishorM/laya.

## Tasks and shared tools

`lora.py` and `train.py` train on any labelled rows. What is specific to one kind of
adaptation (a language, a kind of noise, a question set) lives in a task package under
`tasks/<name>/`, and the shared tools load it with `--task <name>`:

| Tool | Does | Needs from the task |
|---|---|---|
| `augment.py` | adds noisy copies of labelled rows, answers unchanged; splits train/eval by duplicate group | noise variants |
| `distill.py` | labels unlabelled text with the served base model's answers (`gold`) | optional: questions, text filter |
| `consistency.py` | compares the model on noisy text with the base model on clean text, no labels needed | optional: questions, noise for synthetic pairs |

`distill.py` and `consistency.py` talk to a running server (`make serve`). Code shared by every
task is in `common/` (data files, server client, task loading); the task interface is described
in `common/tasks.py`. To add a task, create `tasks/<name>/__init__.py` with the attributes it
needs and a README saying where its data comes from.

| Task | For |
|---|---|
| [`vi_noisy`](tasks/vi_noisy/README.md) | Vietnamese without diacritics, teencode, chat abbreviations |

`make parity` checks the base checkpoint against upstream goldens; an adapted model answers
differently by design, so judge it with `--eval-data`.
