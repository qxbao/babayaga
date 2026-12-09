# training

Fine-tuning runs on a separate GPU machine with upstream Laya's own trainer (`laya-train`:
RLCD loss, then calibration). The result is a full checkpoint in the layout the babayaga engine
reads, so it is served without any conversion. Nothing here runs on the serving machine.

Upstream does not train LoRA adapters; `laya-train` fine-tunes the whole model (or only the
decision head with `--freeze-encoder`).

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

## Train

```sh
# check the data first: rows read, items built, questions skipped and why
.venv/bin/python train.py --data data/example.jsonl --name smoke --dry-run

.venv/bin/python train.py --data data/tickets.jsonl --name tickets-v1 \
    --eval-data data/tickets-eval.jsonl --epochs 4
```

Any option `train.py` does not define is passed to `laya-train` (`--epochs`, `--micro-batch`,
`--freeze-encoder`, `--label-smoothing`, `--device`, ...). Output goes to `out/<name>/` with a
`babayaga-manifest.json` recording the base checkpoint pin, the upstream commit, the data sha256
and the exact command.

## Data

JSONL, one case per line, several questions per case allowed. `expected` holds one answer per
question (a choice label, `true`/`false` for a noul, a level for a score); `gold` may hold teacher
probabilities instead. `data/example.jsonl` shows the shape, including the two weaknesses the base
model shows on Vietnamese: text without diacritics and negation. Upstream's full guide:
`docs/finetune.md` in NandhaKishorM/laya.

## Back to the serving machine

```sh
rsync -a out/tickets-v1/ server:babayaga/models/tickets-v1/
# on the server:
make serve MODEL=tickets-v1
```

`make parity` checks the base checkpoint against upstream goldens; a fine-tuned checkpoint
answers differently by design, so evaluate it with `--eval-data` instead.
