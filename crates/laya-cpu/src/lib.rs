//! `laya-cpu`: Multi-ISA native Rust CPU inference backend for Laya.
//!
//! Optimized across every target CPU with runtime ISA feature detection (zero `-C target-cpu=native`
//! requirement so a single portable binary runs safely across all hosts):
//! - **x86_64 Tier 1a (`Core i5-12500+`)**: `AVX-VNNI` (`{vex} vpdpbusd`) + `AVX2` + `FMA`
//! - **x86_64 Tier 1b (`Ryzen 5 5600G`, `Ryzen 3 2200G`, `Xeon E5-2680 v4`)**: `AVX2` + `FMA` + `F16C`
//! - **x86_64 Tier 2 (`Intel Celeron J3455`)**: `SSE4.2` / `SSSE3` (`_mm_maddubs_epi16` — zero `SIGILL`!)
//! - **ARM64 Tier 1 (`LG V50 Snapdragon 855`)**: `NEON` + `DotProd` (`sdot`) + Big.LITTLE performance-core pinning (`cpu4..7`)
//! - **ARM64 Tier 2**: Baseline `NEON`
//! - **WASM Tier 1**: `wasm32` `simd128` + portable `Scalar` fallback

pub mod engine;
pub mod ops;
pub mod pool;
pub mod simd;

pub use engine::CpuBackend;
pub use ops::CpuWeight;
pub use pool::CpuThreadPool;
pub use simd::{Q8ActBuffer, is_tier_supported_on_host};
