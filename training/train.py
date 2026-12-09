#!/usr/bin/env python3
"""Fine-tune a Laya checkpoint with upstream `laya-train` and record where the result came from.

    python train.py --data data/tickets.jsonl --name tickets-v1 [laya-train options...]

Runs `laya-train --base <models>/<base> --data <data> --out out/<name> ...` and then writes
`out/<name>/babayaga-manifest.json` with the base checkpoint pin, the upstream commit, the data
file's sha256 and the exact command. Every option this script does not know is passed through to
`laya-train` (see `laya-train --help`, e.g. --epochs, --eval-data, --freeze-encoder, --dry-run).

The output directory has the checkpoint layout the babayaga engine reads: copy it to
`models/<name>/` on the serving machine and run `make serve MODEL=<name>`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCK = ROOT / "sync" / "upstream.lock"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(out: Path, name: str, base: str, data: Path, command: list, started: dt.datetime,
                   **extra) -> Path:
    """Records the base checkpoint pin, upstream commit, data hash and command beside a run."""
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    manifest = {
        "name": name,
        "base": {"checkpoint": base, **lock["checkpoints"].get(base, {})},
        "upstream": lock["upstream"],
        "data": {"path": str(data), "sha256": sha256(data)},
        "command": command,
        **extra,
        "started_utc": started.isoformat(timespec="seconds"),
        "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "host": {"python": platform.python_version(), "platform": platform.platform()},
    }
    try:
        import torch  # noqa: PLC0415

        manifest["host"]["torch"] = torch.__version__
        manifest["host"]["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            manifest["host"]["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    path = out / "babayaga-manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="training data (.jsonl or .csv)")
    ap.add_argument("--name", required=True, help="output name: written to out/<name>/")
    ap.add_argument("--base", default="multilingual", help="base checkpoint in --models-dir")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--out-dir", type=Path, default=HERE / "out")
    args, passthrough = ap.parse_known_args()

    base_dir = args.models_dir / args.base
    if not (base_dir / "model.safetensors").is_file():
        sys.exit(f"base checkpoint not found at {base_dir} (run `make models` first)")
    if not args.data.is_file():
        sys.exit(f"data file not found: {args.data}")
    # Prefer the script next to this interpreter, so an unactivated venv's python finds its own.
    exe = shutil.which("laya-train", path=str(Path(sys.executable).parent)) or shutil.which("laya-train")
    if exe is None:
        sys.exit("laya-train not on PATH: install training/ first (see training/README.md)")

    out = args.out_dir / args.name
    cmd = [exe, "--base", str(base_dir), "--data", str(args.data), "--out", str(out), *passthrough]
    print("+", " ".join(cmd), flush=True)
    started = dt.datetime.now(dt.timezone.utc)
    code = subprocess.call(cmd)
    if code != 0 or "--dry-run" in passthrough:
        return code

    write_manifest(out, args.name, args.base, args.data, cmd, started)
    print(f"wrote {out / 'babayaga-manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
