"""vi_noisy: Vietnamese without diacritics, teencode and chat abbreviations.

Teaches the model to answer "ko bit dc" as it answers "không biết được". See README.md here.
"""

from __future__ import annotations

from pathlib import Path

from .noise import Noiser, load_lexicon
from .text import diacritic_rate, group_key  # noqa: F401  (group_key is part of the task interface)

DESCRIPTION = "Vietnamese without diacritics, teencode and chat abbreviations"

VARIANTS = {
    "strip": "all diacritics removed, đ -> d",
    "partial": "per word: kept, tone marks dropped (ê/ơ/ă kept), or all marks dropped",
    "teen": "lexicon abbreviations, spelling rules (ph->f, qu->w, gi->j, final c/ch->k), usually unaccented",
}
DEFAULT_VARIANTS = "strip,partial,teen"

QUESTIONS = Path(__file__).resolve().parent / "questions.json"


def add_args(ap, tool: str) -> None:
    if tool in ("augment", "consistency"):
        g = ap.add_argument_group("vi_noisy: noise")
        g.add_argument("--lexicon", type=Path, action="append", default=[],
                       help="TSV lexicon, repeatable (see tasks/vi_noisy/README.md)")
        g.add_argument("--lexicon-format", choices=("standard-noisy", "noisy-standard"), default="standard-noisy")
        g.add_argument("--no-builtin-lexicon", action="store_true")
        g.add_argument("--partial-keep", type=float, default=0.4, help="partial: share of words left as is")
        g.add_argument("--teen-rate", type=float, default=0.6, help="teen: share of lexicon matches replaced")
        g.add_argument("--rule-rate", type=float, default=0.3, help="teen: share of other words given spelling rules")
        g.add_argument("--teen-strip", type=float, default=0.6, help="teen: chance the result is fully unaccented")
        g.add_argument("--teen-lower", type=float, default=0.5, help="teen: chance the result is lowercased")
        g.add_argument("--teen-stretch", type=float, default=0.1, help="teen: chance of one stretched word (quaaa)")
    if tool == "distill":
        g = ap.add_argument_group("vi_noisy: filter")
        g.add_argument("--min-diacritic-rate", type=float, default=0.4,
                       help="share of words carrying a diacritic; keeps accented Vietnamese, "
                            "drops unaccented text and other languages")


def make_noise(args, rng):
    lexicon = load_lexicon(args.lexicon, args.lexicon_format, not args.no_builtin_lexicon)
    noiser = Noiser(lexicon, rng, args)

    def noise(variant: str, text: str) -> str:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        return noiser.apply(variant, text)

    noise.description = f"lexicon: {len(lexicon)} entries"
    return noise


def accept(text: str, args) -> bool:
    return diacritic_rate(text) >= args.min_diacritic_rate
