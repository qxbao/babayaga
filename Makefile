# babayaga — run `make help` (on Windows without GNU make: `mingw32-make help`).

CARGO   ?= cargo
PYTHON  ?= python

ifeq ($(OS),Windows_NT)
EXE := .exe
else
EXE :=
endif

.DEFAULT_GOAL := help
.PHONY: help build build-debug check test fmt fmt-check lint clean

help: ## List the available targets
	@grep -hE '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-16s %s\n", $$1, $$2}'

build: ## Build every crate in release mode
	$(CARGO) build --release --workspace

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

clean: ## Remove build output
	$(CARGO) clean
