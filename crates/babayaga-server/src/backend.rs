//! Picks and builds the inference backend for a device string.

use std::sync::Arc;

use laya_core::{CheckpointConfig, LayaBackend, LayaError, LayaModelWeights, QuantFormat, Result};

/// Builds a backend for `device`: `cpu`, `cuda`, `cuda:N` or `wgpu`.
///
/// `QuantFormat::Auto` resolves to `fp16` on CUDA and `q8_0` everywhere else, as in the reference
/// `laya-server`.
pub fn build(
    device: &str,
    cfg: &CheckpointConfig,
    weights: &LayaModelWeights,
    quant: QuantFormat,
    threads: Option<usize>,
) -> Result<Arc<dyn LayaBackend>> {
    let device = device.trim().to_ascii_lowercase();
    if device == "cpu" {
        return cpu(cfg, weights, resolve(quant, QuantFormat::Q8_0), threads);
    }
    if device == "cuda" || device.starts_with("cuda:") {
        let idx = device
            .strip_prefix("cuda:")
            .map(|s| {
                s.parse::<usize>()
                    .map_err(|_| LayaError::Config(format!("bad CUDA device index in '{device}'")))
            })
            .transpose()?
            .unwrap_or(0);
        return cuda(cfg, weights, idx, resolve(quant, QuantFormat::Fp16));
    }
    if device == "wgpu" || device == "webgpu" {
        return wgpu(cfg, weights, resolve(quant, QuantFormat::Q8_0));
    }
    Err(LayaError::Config(format!(
        "unknown device '{device}' (expected cpu, cuda, cuda:N or wgpu)"
    )))
}

fn resolve(requested: QuantFormat, auto: QuantFormat) -> QuantFormat {
    if requested == QuantFormat::Auto {
        auto
    } else {
        requested
    }
}

#[cfg(feature = "cpu")]
fn cpu(
    cfg: &CheckpointConfig,
    weights: &LayaModelWeights,
    quant: QuantFormat,
    threads: Option<usize>,
) -> Result<Arc<dyn LayaBackend>> {
    Ok(Arc::new(laya_cpu::CpuBackend::load(
        cfg, weights, quant, threads,
    )?))
}

#[cfg(not(feature = "cpu"))]
fn cpu(
    _: &CheckpointConfig,
    _: &LayaModelWeights,
    _: QuantFormat,
    _: Option<usize>,
) -> Result<Arc<dyn LayaBackend>> {
    Err(missing("cpu"))
}

#[cfg(feature = "cuda")]
fn cuda(
    cfg: &CheckpointConfig,
    weights: &LayaModelWeights,
    idx: usize,
    quant: QuantFormat,
) -> Result<Arc<dyn LayaBackend>> {
    Ok(Arc::new(laya_cuda::CudaBackend::load(
        cfg, weights, idx, quant,
    )?))
}

#[cfg(not(feature = "cuda"))]
fn cuda(
    _: &CheckpointConfig,
    _: &LayaModelWeights,
    _: usize,
    _: QuantFormat,
) -> Result<Arc<dyn LayaBackend>> {
    Err(missing("cuda"))
}

#[cfg(feature = "wgpu")]
fn wgpu(
    cfg: &CheckpointConfig,
    weights: &LayaModelWeights,
    quant: QuantFormat,
) -> Result<Arc<dyn LayaBackend>> {
    Ok(Arc::new(laya_wgpu::WgpuBackend::load(cfg, weights, quant)?))
}

#[cfg(not(feature = "wgpu"))]
fn wgpu(
    _: &CheckpointConfig,
    _: &LayaModelWeights,
    _: QuantFormat,
) -> Result<Arc<dyn LayaBackend>> {
    Err(missing("wgpu"))
}

#[allow(dead_code)]
fn missing(feature: &str) -> LayaError {
    LayaError::Config(format!(
        "babayaga was built without the '{feature}' feature; rebuild with --features {feature}"
    ))
}
