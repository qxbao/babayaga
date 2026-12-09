//! `babayaga quantize`: write a checkpoint's weights as a pre-quantized `.layaq` pack.
//!
//! The pack replaces `model.safetensors` in a copy of the checkpoint folder, so the server
//! loads it with no quantization step at start and the folder is smaller to ship. The engine
//! looks for `model.safetensors` first, then `model.q8_0.layaq`, then `model.q4_0.layaq`, so
//! the copy keeps every other file and drops the safetensors.

use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::Args;
use laya_core::{
    CheckpointConfig, LayaModelWeights, QuantFormat, SafeTensorsArchive, export_layaq_bytes,
};
use serde_json::json;

type BoxError = Box<dyn std::error::Error>;

#[derive(Args, Debug)]
pub struct QuantizeArgs {
    /// Directory holding the source checkpoint folder.
    #[arg(long, env = "BABAYAGA_MODELS_DIR", default_value = "models")]
    pub models_dir: PathBuf,

    /// Source checkpoint folder name inside `--models-dir`.
    #[arg(long, env = "BABAYAGA_MODEL", default_value = "multilingual")]
    pub model: String,

    /// Pack format: `q8_0` or `q4_0`.
    #[arg(long)]
    pub quant: String,

    /// Models directory to write into; the pack goes to `<out-dir>/<model>/`, so it is served
    /// with `--models-dir <out-dir> --model <model>` and keeps using `adapters/<model>/`.
    /// Defaults to `quantized/<quant>`.
    #[arg(long)]
    pub out_dir: Option<PathBuf>,

    /// Replace `<out-dir>/<model>/` if it exists.
    #[arg(long)]
    pub force: bool,
}

/// Files and folders of a checkpoint that a pack does not carry over.
fn skipped(name: &str) -> bool {
    name == "model.safetensors"
        || name.ends_with(".layaq")
        || name.ends_with(".tmp")
        || name == "checkpoint_latest"
}

fn copy_tree(src: &Path, dst: &Path) -> std::io::Result<u64> {
    std::fs::create_dir_all(dst)?;
    let mut bytes = 0;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        if skipped(&name.to_string_lossy()) {
            continue;
        }
        let to = dst.join(&name);
        if entry.file_type()?.is_dir() {
            bytes += copy_tree(&entry.path(), &to)?;
        } else {
            bytes += std::fs::copy(entry.path(), &to)?;
        }
    }
    Ok(bytes)
}

pub fn run(args: QuantizeArgs) -> Result<(), BoxError> {
    let quant: QuantFormat = args.quant.parse()?;
    if !matches!(quant, QuantFormat::Q8_0 | QuantFormat::Q4_0) {
        return Err(format!(
            "--quant {}: a pack is q8_0 or q4_0 (fp16/fp32 need no pack; the engine does not look for w8a16 packs)",
            quant.as_str()
        )
        .into());
    }
    if !crate::adapters::valid_name(&args.model) {
        return Err(format!("--model '{}' is not a valid folder name", args.model).into());
    }
    let src = args.models_dir.join(&args.model);
    let src_weights = src.join("model.safetensors");
    if !src_weights.is_file() {
        return Err(format!(
            "{} not found: the source must be a full checkpoint (run `make models`, or point --models-dir at it)",
            src_weights.display()
        )
        .into());
    }
    let out_root = args
        .out_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("quantized").join(quant.as_str()));
    let out = out_root.join(&args.model);
    if out
        .canonicalize()
        .ok()
        .is_some_and(|o| src.canonicalize().ok() == Some(o))
    {
        return Err("--out-dir must not be the source models directory".into());
    }
    if out.exists() {
        if !args.force {
            return Err(format!("{} exists; pass --force to replace it", out.display()).into());
        }
        std::fs::remove_dir_all(&out)?;
    }

    let started = Instant::now();
    let archive = SafeTensorsArchive::open_mmap(&src_weights)?;
    if archive.metadata().get("format").map(String::as_str) == Some("layaq") {
        return Err(format!("{} is already a .layaq pack", src_weights.display()).into());
    }
    let packed = export_layaq_bytes(&archive, quant)?;
    drop(archive);

    // Build the folder under a temporary name and rename it into place at the end, so an
    // interrupted run never leaves a folder the server would try to load.
    let staging = out_root.join(format!(".{}.tmp", args.model));
    if staging.exists() {
        std::fs::remove_dir_all(&staging)?;
    }
    let aux_bytes = copy_tree(&src, &staging)?;
    let pack_name = format!("model.{}.layaq", quant.as_str());
    std::fs::write(staging.join(&pack_name), &packed)?;
    let src_bytes = std::fs::metadata(&src_weights)?.len();
    let manifest = json!({
        "source": src.display().to_string(),
        "source_bytes": src_bytes,
        "quant": quant.as_str(),
        "pack": pack_name,
        "pack_bytes": packed.len(),
        "babayaga_version": env!("CARGO_PKG_VERSION"),
    });
    std::fs::write(
        staging.join("babayaga-quantized.json"),
        serde_json::to_string_pretty(&manifest)? + "\n",
    )?;

    // Prove the folder loads before publishing it.
    let cfg = CheckpointConfig::from_checkpoint_dir(&staging)?;
    let weights =
        LayaModelWeights::open_checkpoint_dir(&staging, &cfg.encoder, cfg.agent.head_layers)?;
    drop(weights);
    std::fs::rename(&staging, &out)?;

    eprintln!(
        "[quantize] {} -> {} ({:.1} MB -> {:.1} MB, plus {:.1} MB of config and tokenizer) in {:.1}s",
        src_weights.display(),
        out.join(&pack_name).display(),
        src_bytes as f64 / 1e6,
        packed.len() as f64 / 1e6,
        aux_bytes as f64 / 1e6,
        started.elapsed().as_secs_f64()
    );
    eprintln!(
        "[quantize] serve it with: babayaga serve --models-dir {} --model {}  (quant is taken from the pack)",
        out_root.display(),
        args.model
    );
    Ok(())
}
