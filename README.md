# babayaga

A Rust inference engine and server for [Laya](https://github.com/NandhaKishorM/laya) decision
models, kept in step with the upstream Python reference through golden parity tests.

## Layout

| Path | What it is |
|---|---|
| `crates/laya-core` | Tokenizer, sequence building, config, weight loading, LoRA, answer decoding, language routing |
| `crates/laya-cpu` | CPU backend (AVX2/AVX-VNNI/NEON kernels, `q8_0` / `q4_0` / `fp16` / `fp32`) |
| `crates/laya-cuda` | CUDA backend (driver loaded at runtime; prebuilt PTX used when `nvcc` is absent) |
| `crates/laya-wgpu` | WebGPU backend (Vulkan / DX12 / Metal) |
| `crates/laya-wasm` | Browser bindings over `laya-wgpu` |
| `crates/parity-tests` | Golden parity checks against the upstream Python reference (`make parity`) |
| `fixtures/golden/` | Goldens copied from upstream `laya-rust/tests/golden` |
| `sync/` | `upstream.lock` (pinned upstream commit + checkpoint revisions and sha256), `watch.json`, `sync.py` |
| `scripts/fetch_models.py` | Downloads and verifies the pinned checkpoints into `models/` |
| `training/` | LoRA adapters and full fine-tunes on a separate GPU machine, on upstream Laya (see `training/README.md`) |
| `crates/babayaga-server` | `babayaga` binary: `serve` (HTTP, with LoRA / calibration adapters) and `calibrate` |

The engine is a Rust port of the Python reference: the Python package defines tokenization,
sequence building and answer decoding, and this repository has to reproduce them exactly.

## Requirements

- Rust stable (1.88 or newer); `rust-toolchain.toml` pins the channel.
- GNU make (on Windows, `mingw32-make` from WinLibs/MSYS2 works).

## Quick start

```sh
make help     # list targets
make models   # download the pinned checkpoint(s) into models/ and verify sha256
make build    # release build of the whole workspace
make test     # unit tests
make parity   # compare the engine with the upstream goldens
make serve    # serve models/multilingual on http://127.0.0.1:7885 (CPU, q8_0)
```

GPU backends are behind cargo features: `make build-gpu`, then `make serve DEVICE=cuda` or
`DEVICE=wgpu`. The CUDA driver is loaded at runtime, so the build works without the CUDA toolkit.

## Adapters and calibration

An adapter is a folder `adapters/<model>/<name>/` with `adapter_config.json` and, for a LoRA,
`adapter_model.safetensors` (PEFT layout, targets `attn.Wqkv`, `attn.Wo`, `mlp.Wi`, `mlp.Wo`).
A folder with only `adapter_config.json` is a calibration-only adapter: it changes
temperatures and adds nothing to the forward pass. The server loads every folder at start,
rejects any whose shapes do not fit the checkpoint, and picks one per request:

```sh
curl localhost:7885/v1/systemone -d '{"model": "multilingual:vi-calib", "lang": "vi", "state": "...", "questions": {...}}'
curl localhost:7885/v1/adapters                 # what is loaded
curl -X POST localhost:7885/v1/adapters/reload  # re-read the folder without restarting
```

`model` is `"<base>"`, `"<base>:<adapter>"` or `":<adapter>"`; leaving it out uses the base alone.

Calibration fits a temperature per question type (and per `type:options` bucket once a
bucket has 2000 samples) on labelled JSONL in the `laya-train` format, measures it on a
held-out share, and suggests a `min_confidence`. It runs on the serving machine, no Python:

```sh
make calibrate DATA=data.jsonl NAME=vi-calib ARGS="--lang vi"        # calibration-only adapter
make calibrate DATA=data.jsonl NAME=vi-lora  ARGS="--adapter vi-lora" # recalibrate a LoRA in place
```

With `--lang` the fit applies only to requests sending that `lang`. The fit and its before /
after numbers are kept in `calibration_report.json` beside the adapter.

## Staying in sync with upstream Laya

Upstream (`NandhaKishorM/laya`, Python) defines what the engine must produce. Syncing is not a
git merge: changes to tokenization, sequence building, routing or decoding are ported by hand,
and the goldens prove the port agrees.

```sh
make sync-check     # upstream commits since sync/upstream.lock touching watched paths, per Rust module
# ...port what changed (upstream's own Rust port in laya-rust/src is a good reference)...
make sync-goldens   # copy upstream goldens into fixtures/golden
make parity         # must pass
make sync-bump      # record the upstream commit in sync/upstream.lock, then commit
```

`sync/watch.json` maps each watched upstream file to the modules that port it. Checkpoint pins
move separately with `make models-update`.

## License

Apache-2.0. See `LICENSE` and `NOTICE`.
