//! Loading a checkpoint onto a backend, shared by `serve` and `calibrate`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use clap::Args;
use laya_core::{
    CheckpointConfig, HfTokenizer, LayaModelWeights, LayaTokenizer, ModelRunner, QuantFormat,
};

use crate::adapters::LayerShapes;
use crate::backend;

#[derive(Args, Debug, Clone)]
pub struct ModelArgs {
    /// Directory holding one folder per checkpoint (e.g. `models/multilingual/`).
    #[arg(long, env = "BABAYAGA_MODELS_DIR", default_value = "models")]
    pub models_dir: PathBuf,

    /// Checkpoint folder name inside `--models-dir`.
    #[arg(long, env = "BABAYAGA_MODEL", default_value = "multilingual")]
    pub model: String,

    /// Directory of LoRA / calibration adapters, one folder per base checkpoint:
    /// `<adapters-dir>/<model>/<adapter>/adapter_config.json [+ adapter_model.safetensors]`.
    #[arg(long, env = "BABAYAGA_ADAPTERS_DIR", default_value = "adapters")]
    pub adapters_dir: PathBuf,

    /// `cpu`, `cuda`, `cuda:N` or `wgpu` (GPU devices need the matching cargo feature).
    #[arg(long, env = "BABAYAGA_DEVICE", default_value = "cpu")]
    pub device: String,

    /// `auto`, `fp32`, `fp16`, `w8a16`, `q8_0` or `q4_0`.
    #[arg(long, env = "BABAYAGA_QUANT", default_value = "auto")]
    pub quant: String,

    /// CPU worker threads; omit to use every detected core.
    #[arg(long, env = "BABAYAGA_THREADS")]
    pub threads: Option<usize>,
}

impl ModelArgs {
    /// Folder holding this checkpoint's adapters.
    pub fn adapter_root(&self) -> PathBuf {
        self.adapters_dir.join(&self.model)
    }
}

pub struct Loaded {
    pub runner: ModelRunner,
    pub device: String,
    pub shapes: LayerShapes,
}

pub fn load(args: &ModelArgs, question_cache: usize) -> Result<Loaded, Box<dyn std::error::Error>> {
    let dir = args.models_dir.join(&args.model);
    let quant: QuantFormat = args.quant.parse()?;

    let started = Instant::now();
    let cfg = Arc::new(CheckpointConfig::from_checkpoint_dir(&dir)?);
    let weights = LayaModelWeights::open_checkpoint_dir(&dir, &cfg.encoder, cfg.agent.head_layers)?;
    let shapes = LayerShapes::of(&weights);
    let tokenizer: Arc<dyn LayaTokenizer> = Arc::new(HfTokenizer::from_checkpoint_dir(&dir)?);
    let backend = backend::build(&args.device, &cfg, &weights, quant, args.threads)?;
    drop(weights);
    backend.warmup()?;
    eprintln!(
        "[babayaga] loaded '{}' from {} on {} ({:.1} MB) in {:.2}s",
        args.model,
        dir.display(),
        backend.device_info(),
        backend.memory_bytes() as f64 / 1_048_576.0,
        started.elapsed().as_secs_f64()
    );
    let device = backend.device_info();
    let runner = ModelRunner::new(args.model.clone(), cfg, tokenizer, backend, question_cache);
    Ok(Loaded {
        runner,
        device,
        shapes,
    })
}
