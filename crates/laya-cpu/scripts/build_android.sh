#!/usr/bin/env bash
# Cross-compile `laya-cpu` (or `laya-server` CPU+WGPU) for Android ARM64 (`aarch64-linux-android`,
# e.g. LG V50 ThinQ Snapdragon 855 SM8150 with runtime `dotprod` `sdot` + Big.LITTLE `cpu4..7` pinning).
set -euo pipefail

NDK_HOME="${ANDROID_NDK_HOME:-/home/pc/Android/Sdk/ndk/28.2.13676358}"
API_LEVEL="${ANDROID_API_LEVEL:-28}"
TOOLCHAIN_BIN="${NDK_HOME}/toolchains/llvm/prebuilt/linux-x86_64/bin"
CLANG="${TOOLCHAIN_BIN}/aarch64-linux-android${API_LEVEL}-clang"
AR="${TOOLCHAIN_BIN}/llvm-ar"

if [[ ! -x "${CLANG}" ]]; then
    echo "error: Android NDK clang not found at ${CLANG}" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="${CLANG}"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_AR="${AR}"
export CC_aarch64_linux_android="${CLANG}"
export AR_aarch64_linux_android="${AR}"

cd "${WORKSPACE_DIR}"
cargo build -p laya-cpu --release --target aarch64-linux-android "$@"
echo "Built Android ARM64 library: ${WORKSPACE_DIR}/target/aarch64-linux-android/release/liblaya_cpu.rlib"
