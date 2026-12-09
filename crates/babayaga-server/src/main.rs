//! babayaga: HTTP server for one Laya checkpoint, plus its offline tools.
//!
//! `babayaga serve` loads a checkpoint onto one backend, with its LoRA and calibration
//! adapters, and serves `GET /health`, `POST /v1/systemone`, `GET /v1/adapters` and
//! `POST /v1/adapters/reload`. `babayaga calibrate` fits temperatures on labelled data and
//! writes them as an adapter. `babayaga quantize` writes a pre-quantized `.layaq` copy of a
//! checkpoint.

mod adapters;
mod backend;
mod calibrate;
mod http;
mod model;
mod quantize;

use std::net::SocketAddr;
use std::sync::Arc;

use clap::{Args, Parser, Subcommand};
use laya_core::AdapterRegistry;

#[derive(Parser, Debug)]
#[command(
    name = "babayaga",
    version,
    about = "Serve, calibrate and quantize Laya checkpoints"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Serve a checkpoint and its adapters over HTTP.
    Serve(ServeArgs),
    /// Fit temperatures on labelled JSONL and write them as an adapter.
    Calibrate(calibrate::CalibrateArgs),
    /// Write a pre-quantized (q8_0 / q4_0) copy of a checkpoint.
    Quantize(quantize::QuantizeArgs),
}

#[derive(Args, Debug)]
struct ServeArgs {
    #[command(flatten)]
    model: model::ModelArgs,

    /// Address to listen on. Defaults to loopback only; the server has no authentication.
    #[arg(long, env = "BABAYAGA_HOST", default_value = "127.0.0.1")]
    host: String,

    #[arg(long, env = "BABAYAGA_PORT", default_value_t = 7885)]
    port: u16,

    /// Question heads kept tokenized between requests.
    #[arg(long, env = "BABAYAGA_QUESTION_CACHE", default_value_t = 4096)]
    question_cache: usize,
}

fn main() {
    let result = match Cli::parse().cmd {
        Cmd::Serve(a) => serve(a),
        Cmd::Calibrate(a) => calibrate::run(a),
        Cmd::Quantize(a) => quantize::run(a),
    };
    if let Err(e) = result {
        eprintln!("[babayaga] error: {e}");
        std::process::exit(1);
    }
}

#[tokio::main]
async fn serve(args: ServeArgs) -> Result<(), Box<dyn std::error::Error>> {
    let loaded = model::load(&args.model, args.question_cache)?;
    let adapter_root = args.model.adapter_root();
    let registry = AdapterRegistry::new();
    let report = adapters::scan(&adapter_root, &registry, &loaded.shapes, &args.model.model);
    eprintln!(
        "[babayaga] {} adapter(s) from {}{}",
        report.loaded.len(),
        adapter_root.display(),
        if report.loaded.is_empty() {
            String::new()
        } else {
            format!(": {}", report.loaded.join(", "))
        }
    );
    for (name, why) in &report.failed {
        eprintln!("[babayaga] skipped adapter '{name}': {why}");
    }

    let state = Arc::new(http::AppState {
        model: args.model.model.clone(),
        device: loaded.device,
        runner: loaded.runner,
        adapters: registry,
        adapter_root,
        shapes: loaded.shapes,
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
