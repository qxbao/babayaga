#!/usr/bin/env python3
"""Build a teencode lexicon (TSV) from ViTeenNorm's `vocabs` column.

    python tasks/vi_noisy/build_lexicon.py viteennorm/train_cleaned.csv -o data/vi_noisy/lexicon.tsv

ViTeenNorm (kaggle.com/datasets/nguyentranthienan/viteennorm-cleaned) has one CSV per split
with `original`, `normalized` and `vocabs`, the last a Python-literal list of
(noisy, standard) pairs. Use only the train split here and keep test for consistency.py, so the
evaluation sentences are not the ones the lexicon came from.

Output is `standard<TAB>noisy1|noisy2|...`, most frequent first, the format augment.py reads by
default (--lexicon). Pairs seen fewer than --min-count times are dropped.
"""

from __future__ import annotations

import argparse
import ast
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks.vi_noisy.text import nfc  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path, nargs="+", help="ViTeenNorm split(s) with a `vocabs` column")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--column", default="vocabs")
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--max-words", type=int, default=4, help="longest standard form kept")
    a = ap.parse_args(argv)

    counts: Counter[tuple[str, str]] = Counter()
    bad = 0
    for path in a.csv:
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if a.column not in (reader.fieldnames or []):
                raise SystemExit(f"{path}: no `{a.column}` column (has {reader.fieldnames})")
            for row in reader:
                try:
                    pairs = ast.literal_eval(row[a.column] or "[]")
                except (ValueError, SyntaxError):
                    bad += 1
                    continue
                for pair in pairs:
                    if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
                        continue
                    noisy, std = (nfc(str(x).strip().lower()) for x in pair)
                    if noisy and std and noisy != std and len(std.split()) <= a.max_words and "\t" not in noisy + std:
                        counts[(noisy, std)] += 1

    by_std: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for (noisy, std), n in counts.items():
        if n >= a.min_count:
            by_std[std].append((n, noisy))
    order = sorted(by_std, key=lambda s: -sum(n for n, _ in by_std[s]))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(f"# built from {', '.join(p.name for p in a.csv)} by build_lexicon.py, min count {a.min_count}\n")
        for std in order:
            variants = [v for _, v in sorted(by_std[std], key=lambda x: (-x[0], x[1]))]
            f.write(f"{std}\t{'|'.join(variants)}\n")
    kept = sum(len(v) for v in by_std.values())
    print(f"{a.out}: {len(order)} standard forms, {kept} variants "
          f"({len(counts)} distinct pairs seen, {bad} unreadable rows)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
