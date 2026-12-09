#!/usr/bin/env python3
"""Measure, without labels, whether the model answers noisy text as it answers clean text.

    # real pairs, e.g. a normalisation corpus with a clean and a noisy column
    python consistency.py --task vi_noisy --pairs pairs.csv --clean-field normalized \
        --noisy-field original --adapter vi-noisy

    # no pairs: noisy copies made from clean text by the task's noise
    python consistency.py --task vi_noisy --input clean.txt --synthetic strip

The reference is the base model on the clean text. Each pair is compared against it:

    base  noisy   the gap: what the noise costs the base model
    lora  noisy   with --adapter: how much of the gap the adapter closes
    lora  clean   with --adapter: drift, how much the adapter changes answers on clean text

For each, `agree` is the share of questions whose top answer matches the reference, `agree_c`
the same over questions the reference answers with at least --confident probability (a flat
reference flips on any change, which inflates the gap), `n_c` how many those are, and `tv` the
mean total-variation distance between the two answer distributions (0 = identical,
1 = disjoint). A useful adapter raises `agree` on noisy text close to 1 while its clean-text
`agree` stays close to 1. These numbers say nothing about correctness: they only compare the
model with itself.

The server must serve the base checkpoint (and the adapter under adapters/<base>/<name>/).
Input formats are those of distill.py (.txt, .jsonl, .csv, .gz, .parquet).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.server import Client, answer_dist, load_questions  # noqa: E402
from common.tasks import noise_of, task_from_argv  # noqa: E402
from common.textio import clean_space, iter_records, nfc, pick_field, utf8_console  # noqa: E402


def compare(ref: dict, other: dict) -> tuple[bool, float]:
    keys = list(ref)
    p = [ref[k] for k in keys]
    q = [other.get(k, 0.0) for k in keys]
    agree = max(range(len(p)), key=p.__getitem__) == max(range(len(q)), key=q.__getitem__)
    return agree, 0.5 * sum(abs(x - y) for x, y in zip(p, q))


def load_pairs(a) -> list[tuple[str, str]]:
    pairs = []
    if a.pairs:
        for rec in iter_records(a.pairs):
            c, n = pick_field(rec, a.clean_field), pick_field(rec, a.noisy_field)
            if c and n and c.strip() and n.strip() and c.strip() != n.strip():
                pairs.append((nfc(c.strip()), nfc(n.strip())))
    else:
        if a.task_module is None or not a.synthetic:
            raise SystemExit("--input needs --task and --synthetic <variant> to make the noisy copies")
        noise = noise_of(a.task_module, a, random.Random(a.seed))
        for rec in iter_records(a.input):
            c = pick_field(rec, a.field)
            if c and c.strip():
                c = clean_space(c)
                n = noise(a.synthetic, c)
                if n != c:
                    pairs.append((c, n))
    rng = random.Random(a.seed)
    if a.limit and len(pairs) > a.limit:
        pairs = rng.sample(pairs, a.limit)
    return pairs


def parse_args(argv=None):
    utf8_console()
    task = task_from_argv(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", help="task under training/tasks/ (default questions, --synthetic noise)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pairs", type=Path, help="records holding a clean and a noisy text")
    src.add_argument("--input", type=Path, help="clean texts; noisy copies made with --synthetic")
    ap.add_argument("--clean-field", default="clean")
    ap.add_argument("--noisy-field", default="noisy")
    ap.add_argument("--field", help="text column(s) for --input records, comma-separated: the first present is used")
    variants = list(getattr(task, "VARIANTS", {})) if task else []
    ap.add_argument("--synthetic", choices=variants or None, help="task variant for --input")
    default_q = getattr(task, "QUESTIONS", None) if task else None
    ap.add_argument("--questions", type=Path, default=default_q, required=default_q is None)
    ap.add_argument("--adapter", help="adapter name on the server")
    ap.add_argument("--server", default="http://127.0.0.1:7885")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=500, help="pairs to measure (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--confident", type=float, default=0.6, help="reference probability for agree_c")
    ap.add_argument("--show", type=int, default=5, help="print the N pairs that differ most")
    ap.add_argument("--report", type=Path, help="write the numbers as JSON")
    if task and hasattr(task, "add_args"):
        task.add_args(ap, "consistency")
    a = ap.parse_args(argv)
    a.task_module = task
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    questions = load_questions(a.questions)
    pairs = load_pairs(a)
    if not pairs:
        raise SystemExit("no pairs to measure (check --clean-field / --noisy-field or --field)")
    print(f"{len(pairs)} pairs, {len(questions)} questions", file=sys.stderr)

    client = Client(a.server)
    lora = f":{a.adapter}" if a.adapter else None
    client.ask(pairs[0][0], questions, lora)  # fail fast: server, questions, adapter name

    def run(pair):
        clean, noisy = pair
        r = {"ref": client.ask(clean, questions), "base noisy": client.ask(noisy, questions)}
        if lora:
            r["lora noisy"] = client.ask(noisy, questions, lora)
            r["lora clean"] = client.ask(clean, questions, lora)
        return {k: {q: answer_dist(v[q]) for q in questions} for k, v in r.items()}

    stats = defaultdict(lambda: defaultdict(lambda: [0, 0.0, 0, 0, 0]))  # cond -> qid -> [agree, tv, n, agree_c, n_c]
    worst = []
    out = sys.stdout
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (pair, res) in enumerate(zip(pairs, ex.map(run, pairs)), 1):
            score = 0.0
            for cond, dists in res.items():
                if cond == "ref":
                    continue
                for qid, d in dists.items():
                    ag, tv = compare(res["ref"][qid], d)
                    s = stats[cond][qid]
                    s[0] += ag
                    s[1] += tv
                    s[2] += 1
                    if max(res["ref"][qid].values()) >= a.confident:
                        s[3] += ag
                        s[4] += 1
                    if cond == ("lora noisy" if lora else "base noisy"):
                        score += tv
            worst.append((score, pair))
            if i % 50 == 0:
                print(f"  {i}/{len(pairs)}", file=sys.stderr)

    report = {}
    def row(v):
        return {"agree": v[0] / v[2], "tv": v[1] / v[2], "agree_c": v[3] / v[4] if v[4] else None, "n_c": v[4]}

    def fmt(cond, q, r):
        ac = f"{r['agree_c']:>7.3f}" if r["agree_c"] is not None else f"{'-':>7}"
        return f"{cond:<12} {q:<14} {r['agree']:>7.3f} {ac} {r['n_c']:>5} {r['tv']:>7.3f}\n"

    out.write(f"\n{'condition':<12} {'question':<14} {'agree':>7} {'agree_c':>7} {'n_c':>5} {'tv':>7}\n")
    for cond, per_q in stats.items():
        tot = [sum(v[i] for v in per_q.values()) for i in range(5)]
        report[cond] = {**row(tot), "by_question": {q: row(v) for q, v in per_q.items()}}
        for q, v in per_q.items():
            out.write(fmt(cond, q, row(v)))
        out.write(fmt(cond, "ALL", report[cond]) + "\n")

    if a.show:
        out.write(f"pairs that differ most ({'lora' if lora else 'base'} on noisy vs base on clean):\n")
        for score, (c, n) in sorted(worst, key=lambda x: -x[0])[: a.show]:
            out.write(f"  [{score:.2f}] {c}\n         {n}\n")
    out.flush()

    if a.report:
        report["pairs"] = len(pairs)
        report["adapter"] = a.adapter
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
