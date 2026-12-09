#!/usr/bin/env python3
"""Add noisy copies of labelled rows, keeping each row's answers. The noise comes from a task.

    python augment.py --task vi_noisy data/rows.jsonl -o data/rows-aug.jsonl
    python augment.py --task vi_noisy data/rows.jsonl -o data/train.jsonl \
        --eval-frac 0.1 --eval-out data/eval.jsonl --eval-variants-only
    python augment.py --task vi_noisy --help        # the task's variants and options

Every input row is written as is (unless --no-original), followed by one copy per name in
--variants with only `state` rewritten; `questions`, `expected` and `gold` are copied, since a
variant is meant to mean the same thing. Repeat a name to draw it more than once. A variant
equal to the original or to an earlier variant of the same row is skipped.

--eval-frac splits before augmenting, by the task's duplicate key, so a row and a near copy
of it (for a Vietnamese task: the same text without diacritics) never land on both sides.
The evaluation file gets the same variants, seeded separately; --eval-variants-only leaves its
originals out, since on those the model is only compared with itself.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.tasks import group_key_of, noise_of, task_from_argv  # noqa: E402
from common.textio import nfc, read_rows, utf8_console, write_rows  # noqa: E402


def augment(rows, variants, keep_original, noise, stats: Counter):
    for row in rows:
        orig = nfc(row["state"])
        seen = {orig}
        if keep_original:
            stats["original"] += 1
            yield row
        for name in variants:
            new = noise(name, orig)
            if new in seen:
                stats[f"{name} (skipped: unchanged or repeated)"] += 1
                continue
            seen.add(new)
            stats[name] += 1
            yield {**row, "state": new}


def parse_args(argv=None):
    utf8_console()
    task = task_from_argv(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, help="task under training/tasks/ that supplies the noise")
    ap.add_argument("input", type=Path, help="labelled rows (.jsonl)")
    ap.add_argument("-o", "--out", type=Path, required=True, help="augmented rows (.jsonl)")
    variants = getattr(task, "VARIANTS", {}) if task else {}
    ap.add_argument("--variants", default=getattr(task, "DEFAULT_VARIANTS", None),
                    help="comma-separated, repeatable: "
                         + ("; ".join(f"{k} = {v}" for k, v in variants.items()) or "see --task <name> --help"))
    ap.add_argument("--no-original", action="store_true", help="write only the variants")
    ap.add_argument("--eval-frac", type=float, default=0.0, help="share of row groups for --eval-out")
    ap.add_argument("--eval-out", type=Path, help="evaluation rows, split before augmenting")
    ap.add_argument("--eval-variants-only", action="store_true", help="leave the originals out of --eval-out")
    ap.add_argument("--seed", type=int, default=0)
    if task and hasattr(task, "add_args"):
        task.add_args(ap, "augment")
    a = ap.parse_args(argv)
    a.task_module = task

    a.variants = [v.strip() for v in (a.variants or "").split(",") if v.strip()]
    bad = [v for v in a.variants if v not in variants]
    if bad:
        ap.error(f"unknown variant(s) {', '.join(bad)}; choose from {', '.join(variants) or 'nothing'}")
    if a.no_original and not a.variants:
        ap.error("--no-original with no --variants writes nothing")
    if (a.eval_frac > 0) != (a.eval_out is not None):
        ap.error("--eval-frac and --eval-out go together")
    if not 0 <= a.eval_frac < 1:
        ap.error("--eval-frac must be in [0, 1)")
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    task = a.task_module
    key = group_key_of(task)
    rows = read_rows(a.input)

    train_rows, eval_rows = rows, []
    if a.eval_out:
        groups: dict[str, list[dict]] = {}
        for row in rows:
            groups.setdefault(key(row["state"]), []).append(row)
        keys = sorted(groups)
        random.Random(a.seed).shuffle(keys)
        n_eval = round(len(keys) * a.eval_frac)
        if n_eval == 0 or n_eval == len(keys):
            raise SystemExit(f"{len(keys)} row groups cannot be split at --eval-frac {a.eval_frac}")
        eval_keys = set(keys[:n_eval])
        train_rows = [r for r in rows if key(r["state"]) not in eval_keys]
        eval_rows = [r for r in rows if key(r["state"]) in eval_keys]

    def run(part_rows, out, seed, keep):
        stats = Counter()
        noise = noise_of(task, a, random.Random(seed))
        if seed == a.seed and getattr(noise, "description", None):
            print(noise.description, file=sys.stderr)
        n = write_rows(out, augment(part_rows, a.variants, keep, noise, stats))
        print(f"{out}: {n} rows from {len(part_rows)} input rows", file=sys.stderr)
        for k, v in sorted(stats.items()):
            print(f"  {k}: {v}", file=sys.stderr)

    run(train_rows, a.out, a.seed, not a.no_original)
    if a.eval_out:
        run(eval_rows, a.eval_out, a.seed + 1, not (a.no_original or a.eval_variants_only))
    return 0


if __name__ == "__main__":
    sys.exit(main())
