#!/usr/bin/env python3
"""Keep babayaga in step with upstream Laya (NandhaKishorM/laya).

The engine here is a Rust port of the Python reference, so syncing is not a git merge: upstream
changes to tokenization, sequence building, routing or answer decoding have to be ported by hand.
This script finds those changes and refreshes the goldens that prove the port still agrees.

    python sync/sync.py check [--diff]     # upstream commits since the lock that touch watched paths
    python sync/sync.py goldens [--ref R]  # copy upstream goldens at R (default: upstream branch tip)
    python sync/sync.py bump [--ref R]     # record R as synced in sync/upstream.lock

Typical round: `check` -> port the changes -> `goldens` -> `make parity` -> `bump` -> commit.
Standard library only. The upstream clone lives in sync/.upstream (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYNC = ROOT / "sync"
CLONE = SYNC / ".upstream"
LOCK = SYNC / "upstream.lock"
WATCH = SYNC / "watch.json"
FIXTURES = ROOT / "fixtures" / "golden"


def git(*args: str, cwd: Path = CLONE, check: bool = True) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8"
    )
    if check and proc.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed:\n{proc.stderr.strip()}")
    return proc.stdout


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_lock(lock: dict) -> None:
    LOCK.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def sparse_paths(lock: dict, watch: dict) -> list[str]:
    paths = {"/laya/", "/pyproject.toml", "/LICENSE"}
    paths.add("/" + lock["goldens"]["source"].strip("/") + "/")
    for p in watch["paths"]:
        paths.add("/" + p if p.endswith("/") else "/" + p)
    return sorted(paths)


def ensure_clone(lock: dict, watch: dict) -> None:
    """Blobless, sparse clone of upstream, fetched up to date."""
    up = lock["upstream"]
    if not (CLONE / ".git").is_dir():
        print(f"cloning {up['repo']} into {CLONE.relative_to(ROOT)} ...")
        git("clone", "--filter=blob:none", "--no-checkout", up["repo"], str(CLONE), cwd=ROOT)
    git("sparse-checkout", "set", "--no-cone", *sparse_paths(lock, watch))
    git("fetch", "--quiet", "origin", up["branch"])


def resolve(ref: str | None, lock: dict) -> str:
    target = ref or f"origin/{lock['upstream']['branch']}"
    return git("rev-parse", "--verify", f"{target}^{{commit}}").strip()


def upstream_version(commit: str) -> str | None:
    text = git("show", f"{commit}:pyproject.toml", check=False)
    for line in text.splitlines():
        if line.strip().startswith("version"):
            return line.split("=", 1)[1].strip().strip('"')
    return None


def cmd_check(args: argparse.Namespace) -> int:
    lock, watch = load_json(LOCK), load_json(WATCH)
    ensure_clone(lock, watch)
    base = lock["upstream"]["commit"]
    head = resolve(args.ref, lock)
    print(f"locked : {base[:12]}  (laya {lock['upstream'].get('laya_version', '?')})")
    print(f"target : {head[:12]}  (laya {upstream_version(head) or '?'})")
    if base == head:
        print("up to date.")
        return 0
    behind = subprocess.run(["git", "merge-base", "--is-ancestor", head, base], cwd=CLONE)
    if behind.returncode == 0:
        print("target is older than the locked commit: nothing to port.")
        return 0

    total = git("rev-list", "--count", f"{base}..{head}").strip()
    print(f"{total} upstream commits since the lock.\n")
    pending = 0
    for path, targets in watch["paths"].items():
        log = git("log", "--format=%h %cs %s", f"{base}..{head}", "--", path).strip()
        if not log:
            continue
        lines = log.splitlines()
        pending += len(lines)
        print(f"== {path}  ->  {', '.join(targets)}  ({len(lines)} commits)")
        for line in lines:
            print(f"   {line}")
        if args.diff and not path.endswith("/"):
            print(git("diff", "--stat", f"{base}..{head}", "--", path).rstrip())
        print()
    if pending == 0:
        print("no watched path changed: `bump` is safe after `make parity`.")
    else:
        print("port the changes above, then: sync.py goldens -> make parity -> sync.py bump")
    return 0


def cmd_goldens(args: argparse.Namespace) -> int:
    lock, watch = load_json(LOCK), load_json(WATCH)
    ensure_clone(lock, watch)
    head = resolve(args.ref, lock)
    git("checkout", "--quiet", "--detach", head)
    src_root = CLONE / lock["goldens"]["source"]
    for ckpt in lock["goldens"]["checkpoints"]:
        src, dst = src_root / ckpt, FIXTURES / ckpt
        if not src.is_dir():
            sys.exit(f"upstream {head[:12]} has no goldens for '{ckpt}' at {src}")
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        print(f"copied {ckpt}: {sum(1 for _ in dst.iterdir())} files from {head[:12]}")
    stat = git("diff", "--stat", "--", "fixtures/golden", cwd=ROOT).strip()
    print(stat or "goldens unchanged.")
    print("next: make parity")
    return 0


def cmd_bump(args: argparse.Namespace) -> int:
    lock, watch = load_json(LOCK), load_json(WATCH)
    ensure_clone(lock, watch)
    head = resolve(args.ref, lock)
    old = lock["upstream"]["commit"]
    lock["upstream"]["commit"] = head
    lock["upstream"]["laya_version"] = upstream_version(head) or lock["upstream"].get("laya_version")
    save_lock(lock)
    print(f"upstream.lock: {old[:12]} -> {head[:12]} (laya {lock['upstream']['laya_version']})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check", help="list upstream changes to watched paths since the lock")
    p.add_argument("--ref", help="upstream ref to compare against (default: branch tip)")
    p.add_argument("--diff", action="store_true", help="also print a diffstat per watched file")
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("goldens", help="copy upstream goldens into fixtures/golden")
    p.add_argument("--ref", help="upstream ref to take goldens from (default: branch tip)")
    p.set_defaults(func=cmd_goldens)
    p = sub.add_parser("bump", help="record an upstream commit as synced")
    p.add_argument("--ref", help="upstream ref to record (default: branch tip)")
    p.set_defaults(func=cmd_bump)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
