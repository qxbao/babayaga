#!/usr/bin/env python3
"""Train a LoRA adapter for a Laya checkpoint, in the format the babayaga server loads.

    python lora.py --data data/tickets.jsonl --name vi-tickets [--rank 16 --epochs 4 ...]

The base checkpoint stays frozen, decision head included. Low-rank deltas
`W' = W + B @ A * (alpha / rank)` are trained on the encoder projections named by --targets,
with upstream Laya's own data pipeline, loss (RLCD by default) and training loop
(`laya.train.train_model`), so data rows and training knobs mean what they mean for
`laya-train`. Temperatures are then fitted on a held-out calibration slice with LoRA active
(`laya.calibrate.fit_temperature_map`, as `laya-train` does) and stored in the adapter config.

Output in out/<name>/:
    adapter_model.safetensors   lora_A [r, in] / lora_B [out, r] per projection, fp32
    adapter_config.json         r, lora_alpha, targets, base, fitted temperatures
    train_report.json           before / after metrics, calibration, abstention thresholds
    babayaga-manifest.json      base pin, upstream commit, data sha256, command

Copy the folder to adapters/<base>/<name>/ on the serving machine and either restart the
server or POST /v1/adapters/reload, then send `"model": "<base>:<name>"`.

The adapter only fits the checkpoint it was trained on, at that checkpoint's max_len and
head_max_len, which is why neither can be changed here.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import warnings
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train import ROOT, write_manifest  # noqa: E402

# Encoder projections babayaga can apply a delta to (laya-core `parse_lora_module_path`).
TARGETS = ("attn.Wqkv", "attn.Wo", "mlp.Wi", "mlp.Wo")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="training rows (.jsonl or .csv, as laya-train)")
    ap.add_argument("--name", required=True, help="adapter name: written to out/<name>/")
    ap.add_argument("--base", default="multilingual", help="base checkpoint in --models-dir")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--out-dir", type=Path, default=HERE / "out")
    ap.add_argument("--force", action="store_true", help="overwrite out/<name>/")

    g = ap.add_argument_group("LoRA")
    g.add_argument("--rank", type=int, default=16)
    g.add_argument("--alpha", type=float, default=32.0)
    g.add_argument("--dropout", type=float, default=0.05)
    g.add_argument("--targets", default=",".join(TARGETS),
                   help="comma-separated subset of %s" % ", ".join(TARGETS))
    g.add_argument("--layers", default=None,
                   help="encoder layers to adapt, e.g. '0-21' or '12,13,20' (default: all)")

    t = ap.add_argument_group("training (laya.train.TrainConfig)")
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--lr", type=float, default=2e-4, help="LoRA learning rate (cosine to --min-lr)")
    t.add_argument("--min-lr", type=float, default=1e-6)
    t.add_argument("--weight-decay", type=float, default=0.0)
    t.add_argument("--micro-batch", type=int, default=8)
    t.add_argument("--grad-accum", type=int, default=4)
    t.add_argument("--loss", default="rlcd", choices=("rlcd", "soft-ce"), help="training objective (see laya-train)")
    t.add_argument("--shuffle-options", default="", help="question types whose options are shuffled, e.g. choice")
    t.add_argument("--label-smoothing", type=float, default=0.0)
    t.add_argument("--calib-frac", type=float, default=0.1)
    t.add_argument("--calib-max", type=int, default=400)
    t.add_argument("--eval-data", type=Path, default=None, help="held-out rows for before/after metrics")
    t.add_argument("--target-error", type=float, default=0.10)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="auto")
    t.add_argument("--amp", choices=("auto", "on", "off"), default="auto")
    t.add_argument("--gradient-checkpointing", choices=("auto", "on", "off"), default="auto")
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--dry-run", action="store_true", help="load and count items, train nothing")
    args = ap.parse_args(argv)

    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    unknown = sorted(set(targets) - set(TARGETS))
    if unknown or not targets:
        ap.error("--targets: unknown %s (choose from %s)" % (unknown or "empty", ", ".join(TARGETS)))
    args.targets = targets
    if args.rank < 1:
        ap.error("--rank must be >= 1")
    if not 0.0 <= args.dropout < 1.0:
        ap.error("--dropout must be in [0, 1)")
    if not all(c.isalnum() or c in "-_." for c in args.name) or args.name.startswith("."):
        ap.error("--name: use only letters, digits, '-', '_' and '.'")
    return args


def parse_layers(spec, n):
    if not spec:
        return list(range(n))
    out = set()
    for part in spec.split(","):
        part = part.strip()
        lo, _, hi = part.partition("-")
        lo, hi = int(lo), int(hi or lo)
        if not 0 <= lo <= hi < n:
            raise SystemExit("--layers: %r is outside 0-%d" % (part, n - 1))
        out.update(range(lo, hi + 1))
    return sorted(out)


def tri(v):
    return None if v == "auto" else v == "on"


def main(argv=None) -> int:
    args = parse_args(argv)
    base_dir = args.models_dir / args.base
    if not (base_dir / "model.safetensors").is_file():
        sys.exit(f"base checkpoint not found at {base_dir} (run `make models` first)")
    out = args.out_dir / args.name
    if out.exists() and not args.force and not args.dry_run:
        sys.exit(f"{out} exists; pass --force to overwrite")

    import torch  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415
    from laya.calibrate import fit_abstention_thresholds, fit_temperature_map  # noqa: PLC0415
    from laya.train import (  # noqa: PLC0415
        TrainConfig, calibration_records, calibration_report, evaluate_records, items_from_rows,
        load_checkpoint, optimizer_updates, prior_collapse_message, read_data, resolve_device,
        split_calibration, train_model, uses_parallel_layout,
    )

    class LoraLinear(nn.Module):
        """`base(x) + dropout(x) @ A^T @ B^T * alpha / r`; A Kaiming-uniform, B zero (starts as a no-op)."""

        def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
            super().__init__()
            self.base = base
            for p in base.parameters():
                p.requires_grad_(False)
            self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.scale = alpha / r
            self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        def forward(self, x):
            delta = (self.drop(x) @ self.lora_A.t().to(x.dtype)) @ self.lora_B.t().to(x.dtype)
            return self.base(x) + delta * self.scale

    config = TrainConfig(
        epochs=args.epochs, micro_batch=args.micro_batch, grad_accum=args.grad_accum,
        encoder_lr=args.lr, head_lr=args.lr, min_lr=args.min_lr, weight_decay=args.weight_decay,
        loss=args.loss, shuffle_options=tuple(x for x in args.shuffle_options.split(",") if x),
        freeze_encoder=False, calib_max=args.calib_max, calib_frac=args.calib_frac, seed=args.seed,
        amp=tri(args.amp), gradient_checkpointing=tri(args.gradient_checkpointing),
        log_every=args.log_every, label_smoothing=args.label_smoothing,
        eval_data=str(args.eval_data) if args.eval_data else None, target_error=args.target_error,
    )
    config.validate()

    started = dt.datetime.now(dt.timezone.utc)
    dev = resolve_device(args.device)
    model, tok, cfg = load_checkpoint(str(base_dir))
    max_len, head_max_len = cfg.get("max_len", 512), cfg.get("head_max_len", 192)
    parallel = uses_parallel_layout(cfg)

    rows = read_data(str(args.data))
    items, skipped = items_from_rows(tok, rows, max_len, head_max_len, label_smoothing=args.label_smoothing)
    if not items:
        sys.exit(f"{args.data} produced no training items (skipped: {skipped})")
    train_items, calib_items = split_calibration(items, config.calib_max, config.calib_frac, config.calib_seed)
    eval_items, eval_source = calib_items, "calibration slice (in-sample for the temperature fit)"
    if args.eval_data:
        eval_rows = read_data(str(args.eval_data))
        eval_items, _ = items_from_rows(tok, eval_rows, max_len, head_max_len)
        eval_source = str(args.eval_data)

    layers = model.encoder.layers
    layer_ids = parse_layers(args.layers, len(layers))
    print("train items %d, calibration items %d, eval items %d, skipped %r, device %s"
          % (len(train_items), len(calib_items), len(eval_items), skipped, dev), flush=True)
    print("LoRA r=%d alpha=%g on %s of %d/%d layers; %d optimizer updates"
          % (args.rank, args.alpha, ",".join(args.targets), len(layer_ids), len(layers),
             optimizer_updates(len(train_items), args.micro_batch, args.grad_accum, args.epochs)), flush=True)
    if args.dry_run:
        return 0

    # Freeze the whole checkpoint; only LoRA parameters train.
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = {}
    for i in layer_ids:
        for t in args.targets:
            parent_name, attr = t.split(".")
            parent = getattr(layers[i], parent_name)
            lora = LoraLinear(getattr(parent, attr), args.rank, args.alpha, args.dropout)
            setattr(parent, attr, lora)
            wrapped["encoder.layers.%d.%s" % (i, t)] = lora
    model.to(dev)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print("trainable parameters %d (%.2f%% of %d)" % (n_train, 100.0 * n_train / n_total, n_total), flush=True)

    # B starts at zero, so this scores the base checkpoint exactly.
    before = None
    if eval_items:
        recs = calibration_records(model, tok, eval_items, dev, max_len, head_max_len, parallel=parallel)
        before = evaluate_records(recs, cfg.get("temperature"), cfg.get("temperature_by_options"))

    history = train_model(model, tok, train_items, config, dev, max_len, head_max_len, parallel=parallel)

    fitted = {"temperature": cfg.get("temperature", [1.0, 1.0, 1.0]), "temperature_by_options": {}}
    calibration, thresholds = {}, {}
    if calib_items:
        records = calibration_records(model, tok, calib_items, dev, max_len, head_max_len, parallel=parallel)
        msg = prior_collapse_message(records)
        if msg:
            warnings.warn(msg, RuntimeWarning, stacklevel=1)
        fitted = fit_temperature_map(records)
        calibration = calibration_report(records, fitted["temperature"])
        try:
            thresholds = fit_abstention_thresholds(
                records, temperature=fitted["temperature"],
                temperature_by_options=fitted["temperature_by_options"],
                target_error=args.target_error, min_bucket_n=config.min_abstain_n)
        except Exception as e:  # noqa: BLE001 -- a report detail, not worth failing the run
            warnings.warn("abstention thresholds: %s" % e, RuntimeWarning, stacklevel=1)
    else:
        warnings.warn("no calibration items: temperatures stay at the base checkpoint's", RuntimeWarning,
                      stacklevel=1)

    after = None
    if eval_items:
        recs = calibration_records(model, tok, eval_items, dev, max_len, head_max_len, parallel=parallel)
        after = evaluate_records(recs, fitted["temperature"], fitted["temperature_by_options"])
        print("\n%-18s %-10s %-10s" % ("on " + str(len(eval_items)), "before", "after"))
        for key in ("accuracy", "loss", "ece", "mean_confidence"):
            b, a = before.get(key), after.get(key)
            print("%-18s %-10s %-10s" % (key, "-" if b is None else "%.4f" % b, "-" if a is None else "%.4f" % a))
        print("(%s)\n" % eval_source, flush=True)

    out.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, m in wrapped.items():
        tensors[name + ".lora_A.weight"] = m.lora_A.detach().float().cpu().contiguous()
        tensors[name + ".lora_B.weight"] = m.lora_B.detach().float().cpu().contiguous()
    save_file(tensors, str(out / "adapter_model.safetensors"),
              metadata={"format": "pt", "base_model": args.base, "lora_alpha": str(args.alpha)})
    adapter_cfg = {
        "peft_type": "LORA",
        "r": args.rank,
        "lora_alpha": args.alpha,
        "lora_dropout": args.dropout,
        "target_modules": args.targets,
        "layers_to_transform": layer_ids,
        "base_model_name_or_path": args.base,
        "temperature": fitted["temperature"],
        "temperature_by_options": fitted["temperature_by_options"],
    }
    report = {
        "eval_source": eval_source,
        "eval_items": len(eval_items),
        "before": before,
        "after": after,
        "epoch_loss": history,
        "calibration": calibration,
        "abstention_thresholds": thresholds,
        "fitted": fitted,
        "skipped": skipped,
        "training": asdict(config),
        "lora": {k: adapter_cfg[k] for k in ("r", "lora_alpha", "lora_dropout", "target_modules")},
        "trainable_parameters": n_train,
    }
    for fname, obj in (("adapter_config.json", adapter_cfg), ("train_report.json", report)):
        tmp = out / (fname + ".tmp")
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8",
                       newline="\n")
        os.replace(tmp, out / fname)
    write_manifest(out, args.name, args.base, args.data, [sys.executable, *sys.argv], started,
                   kind="lora", adapter=adapter_cfg)
    print("wrote %s (%.1f MB); copy it to adapters/%s/%s/ and serve with model \"%s:%s\""
          % (out, (out / "adapter_model.safetensors").stat().st_size / 1e6, args.base, args.name,
             args.base, args.name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
