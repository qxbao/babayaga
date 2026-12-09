# babayaga — run `make help` (on Windows without GNU make: `mingw32-make help`).

CARGO   ?= cargo
PYTHON  ?= python

ifeq ($(OS),Windows_NT)
EXE := .exe
TRAIN_PYTHON ?= training/.venv/Scripts/python.exe
else
EXE :=
TRAIN_PYTHON ?= training/.venv/bin/python
endif

.DEFAULT_GOAL := help
.PHONY: help build build-gpu build-debug check test fmt fmt-check lint clean serve calibrate quantize parity models models-update sync-check sync-goldens sync-bump train train-lora augment

MODELS_DIR ?= models
MODEL      ?= multilingual
DEVICE     ?= cpu
QUANT      ?= auto
PORT       ?= 7885
SERVER     := target/release/babayaga$(EXE)
ADAPTERS_DIR ?= adapters

help: ## List the available targets
	@grep -hE '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-16s %s\n", $$1, $$2}'

build: ## Build every crate in release mode
	$(CARGO) build --release --workspace

build-gpu: ## Build the server with the CUDA and WebGPU backends
	$(CARGO) build --release -p babayaga-server --features cuda,wgpu

build-debug: ## Build every crate in debug mode
	$(CARGO) build --workspace

check: ## Type-check the workspace without building binaries
	$(CARGO) check --workspace --all-targets

test: ## Run unit tests (parity tests have their own target)
	$(CARGO) test --workspace

fmt: ## Format all Rust code
	$(CARGO) fmt --all

fmt-check: ## Fail if any Rust code is not formatted
	$(CARGO) fmt --all -- --check

lint: ## Run clippy with warnings as errors
	$(CARGO) clippy --workspace --all-targets -- -D warnings

serve: build ## Run the server (MODELS_DIR, MODEL, ADAPTERS_DIR, DEVICE, QUANT, PORT)
	$(SERVER) serve --models-dir $(MODELS_DIR) --model $(MODEL) --adapters-dir $(ADAPTERS_DIR) \
		--device $(DEVICE) --quant $(QUANT) --port $(PORT)

calibrate: build ## Fit temperatures: make calibrate DATA=file.jsonl NAME=vi-calib [ARGS="--lang vi --adapter X"]
	$(SERVER) calibrate --models-dir $(MODELS_DIR) --model $(MODEL) --adapters-dir $(ADAPTERS_DIR) \
		--device $(DEVICE) --quant $(QUANT) --data $(DATA) --name $(NAME) $(ARGS)

quantize: build ## Write a pre-quantized copy: make quantize QUANT=q8_0 (to quantized/q8_0/MODEL/)
	$(SERVER) quantize --models-dir $(MODELS_DIR) --model $(MODEL) --quant $(QUANT) $(ARGS)

parity: ## Check the engine against upstream goldens (needs models/, see `make models`)
	$(CARGO) test --release -p parity-tests -- --ignored --nocapture --test-threads=1

models: ## Download the checkpoints pinned in sync/upstream.lock into models/
	$(PYTHON) scripts/fetch_models.py

models-update: ## Re-pin checkpoints to the latest Hugging Face revision, then download
	$(PYTHON) scripts/fetch_models.py --update-lock

sync-check: ## List upstream Laya changes to watched paths since the locked commit
	$(PYTHON) sync/sync.py check --diff

sync-goldens: ## Copy goldens from the upstream branch tip into fixtures/golden
	$(PYTHON) sync/sync.py goldens

sync-bump: ## Record the upstream branch tip as synced (after `make parity` passes)
	$(PYTHON) sync/sync.py bump

train: ## Fine-tune on a GPU machine: make train DATA=file.jsonl NAME=run [ARGS="--epochs 4"]
	$(TRAIN_PYTHON) training/train.py --data $(DATA) --name $(NAME) $(ARGS)

train-lora: ## Train a LoRA adapter on a GPU machine: make train-lora DATA=file.jsonl NAME=vi [ARGS="--rank 16"]
	$(TRAIN_PYTHON) training/lora.py --data $(DATA) --name $(NAME) $(ARGS)

augment: ## Add a task's noisy copies of rows: make augment TASK=vi_noisy DATA=in.jsonl OUT=out.jsonl [ARGS="..."]
	$(TRAIN_PYTHON) training/augment.py --task $(TASK) $(DATA) -o $(OUT) $(ARGS)

clean: ## Remove build output
	$(CARGO) clean
