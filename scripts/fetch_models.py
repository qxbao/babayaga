#!/usr/bin/env python3
"""Download the checkpoints pinned in sync/upstream.lock and verify their sha256.

    python scripts/fetch_models.py                    # every checkpoint in the lock
    python scripts/fetch_models.py multilingual       # just one
    python scripts/fetch_models.py --update-lock      # move pins to the latest Hugging Face revision

Files go to models/<checkpoint>/ (git-ignored). A file whose sha256 already matches is skipped.
A pin of `null` means "not pinned yet": the file is downloaded and its sha256 is reported;
`--update-lock` writes it into the lock. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "sync" / "upstream.lock"
MODELS = ROOT / "models"
HF = "https://huggingface.co"
UA = {"User-Agent": "babayaga-fetch-models"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def latest_revision(repo: str) -> str:
    req = urllib.request.Request(f"{HF}/api/models/{repo}", headers=UA)
    with urllib.request.urlopen(req) as r:
        return json.load(r)["sha"]


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req) as r, tmp.open("wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        show = total > 50 << 20 and sys.stdout.isatty()
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if show:
                print(f"\r    {done >> 20}/{total >> 20} MB", end="", flush=True)
        if show:
            print()
    tmp.replace(dest)


def fetch(name: str, spec: dict, update: bool) -> bool:
    repo = spec["hf_repo"]
    if update:
        rev = latest_revision(repo)
        if rev != spec["revision"]:
            print(f"{name}: revision {spec['revision'][:12]} -> {rev[:12]}")
            spec["revision"] = rev
            spec["files"] = {f: None for f in spec["files"]}
    rev = spec["revision"]
    ok = True
    for rel, pin in spec["files"].items():
        dest = MODELS / name / rel
        if pin and dest.is_file() and sha256(dest) == pin:
            print(f"  ok      {name}/{rel}")
            continue
        print(f"  get     {name}/{rel} @ {rev[:12]}")
        download(f"{HF}/{repo}/resolve/{rev}/{rel}", dest)
        got = sha256(dest)
        if pin is None:
            print(f"  unpinned {name}/{rel}: sha256 {got}")
            if update:
                spec["files"][rel] = got
        elif got != pin:
            print(f"  MISMATCH {name}/{rel}: expected {pin}, got {got}", file=sys.stderr)
            ok = False
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="*", help="checkpoint names (default: all in the lock)")
    ap.add_argument("--update-lock", action="store_true", help="pin the latest revision and all hashes")
    args = ap.parse_args()

    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    names = args.checkpoints or list(lock["checkpoints"])
    unknown = [n for n in names if n not in lock["checkpoints"]]
    if unknown:
        sys.exit(f"not in sync/upstream.lock: {', '.join(unknown)}")

    ok = all([fetch(n, lock["checkpoints"][n], args.update_lock) for n in names])
    if args.update_lock:
        LOCK.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print("sync/upstream.lock updated.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
