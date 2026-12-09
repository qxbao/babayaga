# babayaga — run `make help` (on Windows without GNU make: `mingw32-make help`).

CARGO   ?= cargo
PYTHON  ?= python

ifeq ($(OS),Windows_NT)
EXE := .exe
else
EXE :=
endif

.DEFAULT_GOAL := help
.PHONY: help build build-gpu build-debug check test fmt fmt-check lint clean serve parity

MODELS_DIR ?= models
MODEL      ?= multilingual
DEVICE     ?= cpu
QUANT      ?= auto
PORT       ?= 7885
SERVER     := target/release/babayaga$(EXE)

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

serve: build ## Run the server (MODELS_DIR, MODEL, DEVICE, QUANT, PORT)
	$(SERVER) --models-dir $(MODELS_DIR) --model $(MODEL) --device $(DEVICE) --quant $(QUANT) --port $(PORT)

parity: ## Check the engine against upstream goldens (needs models/, see `make models`)
	$(CARGO) test --release -p parity-tests -- --ignored --nocapture --test-threads=1

clean: ## Remove build output
	$(CARGO) clean
