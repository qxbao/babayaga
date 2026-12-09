#!/usr/bin/env python3
"""Label unlabelled text with the served model's own answers (self-distillation).

    python distill.py --task vi_noisy --input corpus.jsonl.gz --split-sentences --limit 5000 \
        -o data/distill.jsonl

Asks a running babayaga server the --questions about each text and writes
`{state, questions, gold}` rows, `gold` being the probabilities the server returned. A task's
augment variants then copy those answers onto noisy versions of the text, and an adapter
trained on them learns to answer the noisy versions as the base model answers the clean
text. It does not make answers more correct: where the base model is wrong, the adapter
learns the same answer.

Run the server with the base checkpoint and the quantization you serve with, no adapter
(`make serve`, or `make serve DEVICE=cuda` after `make build-gpu`).

Input (--input, repeatable): .txt (one text per line), .jsonl, .csv, any of them .gz, or
.parquet (needs pyarrow). --field names the text column; by default the first of state, text,
content, sentence, comment that is present. --task (optional) supplies default questions, a
text filter and the duplicate key.

--limit draws a seeded uniform sample from everything that passes the filters, after
dropping duplicates. --resume skips states already in --out and appends, so an interrupted
run continues with the same sample.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.server import Client, answer_dist, load_questions  # noqa: E402
from common.tasks import group_key_of, task_from_argv  # noqa: E402
from common.textio import clean_space, iter_records, pick_field, split_sentences, utf8_console  # noqa: E402


def candidates(a, task):
    """Filtered, de-duplicated texts from every input, in input order."""
    key = group_key_of(task)
    accept = getattr(task, "accept", None) if task else None
    seen: set[int] = set()
    for path in a.input:
        for rec in iter_records(path):
            text = pick_field(rec, a.field)
            if not text:
                continue
            for s in (split_sentences(text) if a.split_sentences else [text]):
                s = clean_space(s)
                if not (a.min_words <= len(s.split()) <= a.max_words):
                    continue
                if accept and not accept(s, a):
                    continue
                h = hash(key(s))
                if h in seen:
                    continue
                seen.add(h)
                yield s


def sample(it, k: int, rng: random.Random) -> list[str]:
    """Uniform sample of k items (reservoir), returned in stream order."""
    res: list[tuple[int, str]] = []
    for i, x in enumerate(it):
        if len(res) < k:
            res.append((i, x))
        else:
            j = rng.randint(0, i)
            if j < k:
                res[j] = (i, x)
    return [x for _, x in sorted(res)]


def parse_args(argv=None):
    utf8_console()
    task = task_from_argv(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", help="task under training/tasks/ (default questions, filter, duplicate key)")
    ap.add_argument("--input", type=Path, action="append", required=True, help="text source, repeatable")
    ap.add_argument("--field", help="text column(s) in .jsonl / .csv / .parquet records, comma-separated: the first present is used")
    default_q = getattr(task, "QUESTIONS", None) if task else None
    ap.add_argument("--questions", type=Path, default=default_q, required=default_q is None,
                    help="JSON object of questions to ask" + (f" (default {default_q})" if default_q else ""))
    ap.add_argument("--per-row", type=int, default=0, help="ask a random subset of N questions per text (0 = all)")
    ap.add_argument("-o", "--out", type=Path, help="rows to write (not needed with --dry-run)")
    ap.add_argument("--resume", action="store_true", help="append to --out, skipping states it already has")
    ap.add_argument("--server", default="http://127.0.0.1:7885")
    ap.add_argument("--model", help='"model" sent with each request (default: the served base)')
    ap.add_argument("--workers", type=int, default=4, help="requests in flight")
    ap.add_argument("--limit", type=int, default=0, help="sample this many texts (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="filter and sample, print a few texts, ask nothing")
    f = ap.add_argument_group("filters")
    f.add_argument("--split-sentences", action="store_true", help="split documents into sentences first")
    f.add_argument("--min-words", type=int, default=4)
    f.add_argument("--max-words", type=int, default=60)
    if task and hasattr(task, "add_args"):
        task.add_args(ap, "distill")
    a = ap.parse_args(argv)
    a.task_module = task
    if not a.dry_run and a.out is None:
        ap.error("-o/--out is required unless --dry-run")
    if not a.dry_run and a.out.exists() and not a.resume:
        ap.error(f"{a.out} exists; pass --resume to continue it or choose another path")
    for p in a.input:
        if not p.exists():
            ap.error(f"{p}: not found")
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    questions = load_questions(a.questions)
    rng = random.Random(a.seed)

    texts = candidates(a, a.task_module)
    texts = sample(texts, a.limit, rng) if a.limit else list(texts)
    print(f"{len(texts)} texts after filters", file=sys.stderr)

    if a.dry_run:
        out = sys.stdout
        for t in texts[:10]:
            out.write(t + "\n")
        return 0

    done: set[str] = set()
    if a.resume and a.out.exists():
        with a.out.open(encoding="utf-8") as f:
            done = {json.loads(line)["state"] for line in f if line.strip()}
        print(f"{len(done)} already in {a.out}", file=sys.stderr)
    todo = [t for t in texts if t not in done]
    if not todo:
        print("nothing to do", file=sys.stderr)
        return 0

    qids = list(questions)
    q_rng = random.Random(a.seed + 1)
    jobs = []
    for t in todo:
        ids = q_rng.sample(qids, a.per_row) if 0 < a.per_row < len(qids) else qids
        jobs.append((t, {k: questions[k] for k in ids}))

    client = Client(a.server)
    client.ask(todo[0], questions, a.model)  # fail fast on a bad server or question

    def run(job):
        state, qs = job
        answers = client.ask(state, qs, a.model)
        return {"state": state, "questions": qs, "gold": {k: {"probabilities": answer_dist(answers[k])} for k in qs}}

    a.out.parent.mkdir(parents=True, exist_ok=True)
    started, n = time.time(), 0
    with a.out.open("a", encoding="utf-8", newline="\n") as out, ThreadPoolExecutor(a.workers) as ex:
        for row in ex.map(run, jobs):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            if n % 100 == 0 or n == len(jobs):
                out.flush()
                rate = n / max(time.time() - started, 1e-9)
                print(f"  {n}/{len(jobs)}  {rate:.1f} texts/s", file=sys.stderr)
    print(f"{a.out}: {n} rows written", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
