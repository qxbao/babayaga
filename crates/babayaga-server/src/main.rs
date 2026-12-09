//! babayaga: HTTP server for one Laya checkpoint.
//!
//! This is the starting skeleton: it loads a single checkpoint onto one backend and serves
//! `GET /health` and `POST /v1/systemone`. Routing across checkpoints, LoRA adapters, batching
//! and auth are left to be built here.

mod backend;
mod http;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use clap::Parser;
use laya_core::{
    CheckpointConfig, HfTokenizer, LayaModelWeights, LayaTokenizer, ModelRunner, QuantFormat,
};

#[derive(Parser, Debug)]
#[command(
    name = "babayaga",
    version,
    about = "Serve a Laya checkpoint over HTTP"
)]
struct Args {
    /// Address to listen on. Defaults to loopback only.
    #[arg(long, env = "BABAYAGA_HOST", default_value = "127.0.0.1")]
    host: String,

    #[arg(long, env = "BABAYAGA_PORT", default_value_t = 7885)]
    port: u16,

    /// Directory holding one folder per checkpoint (e.g. `models/multilingual/`).
    #[arg(long, env = "BABAYAGA_MODELS_DIR", default_value = "models")]
    models_dir: PathBuf,

    /// Checkpoint folder name inside `--models-dir`.
    #[arg(long, env = "BABAYAGA_MODEL", default_value = "multilingual")]
    model: String,

    /// `cpu`, `cuda`, `cuda:N` or `wgpu` (GPU devices need the matching cargo feature).
    #[arg(long, env = "BABAYAGA_DEVICE", default_value = "cpu")]
    device: String,

    /// `auto`, `fp32`, `fp16`, `w8a16`, `q8_0` or `q4_0`.
    #[arg(long, env = "BABAYAGA_QUANT", default_value = "auto")]
    quant: String,

    /// CPU worker threads; omit to use every detected core.
    #[arg(long, env = "BABAYAGA_THREADS")]
    threads: Option<usize>,

    /// Question heads kept tokenized between requests.
    #[arg(long, env = "BABAYAGA_QUESTION_CACHE", default_value_t = 4096)]
    question_cache: usize,
}

#[tokio::main]
async fn main() {
    if let Err(e) = run(Args::parse()).await {
        eprintln!("[babayaga] error: {e}");
        std::process::exit(1);
    }
}

async fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let dir = args.models_dir.join(&args.model);
    let quant: QuantFormat = args.quant.parse()?;

    let started = Instant::now();
    let cfg = Arc::new(CheckpointConfig::from_checkpoint_dir(&dir)?);
    let weights = LayaModelWeights::open_checkpoint_dir(&dir, &cfg.encoder, cfg.agent.head_layers)?;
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

    let runner = ModelRunner::new(
        args.model.clone(),
        cfg,
        tokenizer,
        Arc::clone(&backend),
        args.question_cache,
    );
    let state = Arc::new(http::AppState {
        model: args.model,
        device: backend.device_info(),
        runner,
    });

    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    eprintln!("[babayaga] listening on http://{addr}");
    axum::serve(listener, http::router(state))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
