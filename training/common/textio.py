"""Reading text sources and writing `{state, questions, ...}` rows."""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
import unicodedata
from pathlib import Path

# Columns tried, in order, when a record's text field is not named.
TEXT_FIELDS = ("state", "text", "content", "sentence", "comment")

_SENT_RE = re.compile(r"(?<=[.!?…])\s+|\n+")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def clean_space(s: str) -> str:
    return nfc(" ".join(s.split()))


def split_sentences(text: str) -> list[str]:
    return [p for p in _SENT_RE.split(text) if p.strip()]


def default_key(s: str) -> str:
    """Duplicate key: words only, case folded. Tasks may supply a looser one."""
    return " ".join(re.findall(r"\w+", s.casefold()))


def _open_text(path: Path):
    if path.suffix == ".gz":
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8-sig", errors="replace")
    return path.open(encoding="utf-8-sig", errors="replace", newline="")


def iter_records(path: Path):
    """Yield dicts from .txt (one text per line, as `text`), .jsonl, .csv, any of them .gz,
    or .parquet (needs pyarrow)."""
    kind = path.suffixes[-2] if path.suffix == ".gz" and len(path.suffixes) > 1 else path.suffix
    if kind == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise SystemExit(f"{path}: reading parquet needs pyarrow (pip install pyarrow)")
        for batch in pq.ParquetFile(path).iter_batches():
            yield from batch.to_pylist()
        return
    with _open_text(path) as f:
        if kind == ".csv":
            yield from csv.DictReader(f)
        elif kind in (".jsonl", ".json", ".ndjson"):
            for n, line in enumerate(f, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as e:
                        raise SystemExit(f"{path}:{n}: not JSON: {e}")
        else:
            for line in f:
                yield {"text": line.rstrip("\r\n")}


def pick_field(rec: dict, field: str | None) -> str | None:
    """The record's text: the first of `field` (comma-separated names) that is present, or of
    TEXT_FIELDS when no field is given."""
    names = [f.strip() for f in field.split(",")] if field else TEXT_FIELDS
    return next((rec[k] for k in names if isinstance(rec.get(k), str)), None)


def read_rows(path: Path) -> list[dict]:
    """Labelled rows: JSONL objects with a string `state`."""
    rows = []
    with path.open(encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{n}: not JSON: {e}")
            if not isinstance(row, dict) or not isinstance(row.get("state"), str):
                raise SystemExit(f"{path}:{n}: each line needs a string `state`")
            rows.append(row)
    return rows


def write_rows(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def utf8_console() -> None:
    """Print non-ASCII text (help, samples, reports) on a Windows console too."""
    import sys
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
