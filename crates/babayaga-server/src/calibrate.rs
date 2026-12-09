//! `babayaga calibrate`: fit temperatures on labelled data and write them as an adapter.
//!
//! Without `--adapter` the result is a calibration-only adapter for the base checkpoint. With
//! `--adapter X` the logits come from base + X, and the result is X with the new temperatures
//! (in place when `--name` is X, otherwise a copy under `--name`).

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use clap::Args;
use laya_core::calibration::{self, Collected, FitOptions, Fitted, Metrics, Sample};
use laya_core::{LoraAdapter, QuestionType};
use serde_json::{Map, Value, json};

use crate::adapters;
use crate::model::{self, ModelArgs};

#[derive(Args, Debug)]
pub struct CalibrateArgs {
    #[command(flatten)]
    pub model: ModelArgs,

    /// JSONL of `{state, questions, expected | gold}` rows (the `laya-train` format).
    #[arg(long)]
    pub data: PathBuf,

    /// Adapter to write, under `<adapters-dir>/<model>/<name>/`.
    #[arg(long)]
    pub name: String,

    /// Calibrate this existing adapter (its LoRA weights are used for the logits).
    #[arg(long)]
    pub adapter: Option<String>,

    /// Fit for one language only (written to `lang_temperatures.<lang>`; requests must send
    /// the same `lang`). Without it the fit applies to every language.
    #[arg(long)]
    pub lang: Option<String>,

    /// Share of rows held out to measure the fit (0 = measure on the fitted rows).
    #[arg(long, default_value_t = 0.2)]
    pub holdout: f64,

    #[arg(long, default_value_t = 0)]
    pub seed: u64,

    /// Samples a question type needs before its temperature is fitted.
    #[arg(long, default_value_t = calibration::MIN_TYPE_N)]
    pub min_type_n: usize,

    /// Samples a `type:options` bucket needs for its own temperature.
    #[arg(long, default_value_t = calibration::MIN_BUCKET_N)]
    pub min_bucket_n: usize,

    /// Error rate the recommended `min_confidence` aims for among answered questions.
    #[arg(long, default_value_t = 0.05)]
    pub target_error: f64,

    /// States per forward pass.
    #[arg(long, default_value_t = 32)]
    pub batch: usize,

    /// Overwrite `--name` if it exists (implied when `--name` equals `--adapter`).
    #[arg(long)]
    pub force: bool,

    /// Fit and report without writing anything.
    #[arg(long)]
    pub dry_run: bool,
}

type BoxError = Box<dyn std::error::Error>;

fn read_rows(path: &Path) -> Result<Vec<Value>, BoxError> {
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut rows = Vec::new();
    for (i, line) in BufReader::new(f).lines().enumerate() {
        let line = line?;
        let line = line.trim().trim_start_matches('\u{feff}');
        if line.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line)
            .map_err(|e| format!("{} line {}: {e}", path.display(), i + 1))?;
        if !v.is_object() {
            return Err(format!(
                "{} line {}: row must be a JSON object",
                path.display(),
                i + 1
            )
            .into());
        }
        rows.push(v);
    }
    if rows.is_empty() {
        return Err(format!("{} has no rows", path.display()).into());
    }
    Ok(rows)
}

/// Per-type temperature in effect now, kept for types the data cannot fit.
fn current_type_temperatures(
    cfg: &laya_core::AgentConfig,
    adapter: Option<&LoraAdapter>,
    lang: Option<&str>,
) -> [f64; 3] {
    let lang = lang.map(|l| l.trim().to_ascii_lowercase());
    let mut out = cfg.temperature;
    if let Some(lt) = lang.as_deref().and_then(|l| cfg.lang_temperatures.get(l))
        && let Some(t) = lt.temperature
    {
        out = t;
    }
    if let Some(ad) = adapter {
        if let Some(t) = ad.temperature_override {
            out = t;
        }
        if let Some(lt) = lang
            .as_deref()
            .and_then(|l| ad.lang_temperatures_override.get(l))
            && let Some(t) = lt.temperature
        {
            out = t;
        }
    }
    out
}

fn fmt_metrics(label: &str, m: &Metrics) -> String {
    format!(
        "  {label:<8} n={:<5} acc={:.3}  nll={:.4}  ece={:.4}  mean_conf={:.3}",
        m.n, m.accuracy, m.nll, m.ece, m.mean_confidence
    )
}

pub fn run(args: CalibrateArgs) -> Result<(), BoxError> {
    if !adapters::valid_name(&args.name) {
        return Err(format!(
            "--name '{}': use only letters, digits, '-', '_' and '.'",
            args.name
        )
        .into());
    }
    if !(0.0..1.0).contains(&args.holdout) {
        return Err("--holdout must be in [0, 1)".into());
    }
    let root = args.model.adapter_root();
    let out_dir = root.join(&args.name);
    let in_place = args.adapter.as_deref() == Some(args.name.as_str());
    if out_dir.exists() && !in_place && !args.force && !args.dry_run {
        return Err(format!("{} exists; pass --force to overwrite", out_dir.display()).into());
    }

    let rows = read_rows(&args.data)?;
    let loaded = model::load(&args.model, 4096)?;
    let runner = &loaded.runner;

    let (adapter, src_dir) = match args.adapter.as_deref() {
        None => (None, None),
        Some(name) => {
            let dir = root.join(name);
            let ad = adapters::load_one(name, &dir, 1, &loaded.shapes)
                .map_err(|e| format!("adapter '{name}' ({}): {e}", dir.display()))?;
            (Some(ad), Some(dir))
        }
    };
    let lang = args
        .lang
        .as_deref()
        .map(str::trim)
        .filter(|l| !l.is_empty());

    let started = Instant::now();
    let Collected {
        samples,
        rows: n_rows,
        unlabelled_questions,
    } = calibration::collect_samples(
        runner,
        &rows,
        adapter.as_ref(),
        lang,
        args.holdout,
        args.seed,
        args.batch,
    )?;
    eprintln!(
        "[calibrate] {} labelled questions from {n_rows} rows ({unlabelled_questions} unlabelled) in {:.1}s",
        samples.len(),
        started.elapsed().as_secs_f64()
    );
    if samples.is_empty() {
        return Err(
            "no labelled questions: rows need 'expected' or 'gold' for their questions".into(),
        );
    }

    let train: Vec<&Sample> = samples.iter().filter(|s| !s.holdout).collect();
    let held: Vec<&Sample> = samples.iter().filter(|s| s.holdout).collect();
    let (eval_set, eval_name) = if held.is_empty() {
        (train.clone(), "fitted rows (no holdout: optimistic)")
    } else {
        (held.clone(), "held-out rows")
    };

    let current = current_type_temperatures(&runner.config.agent, adapter.as_ref(), lang);
    let fitted: Fitted = calibration::fit(
        &train,
        current,
        FitOptions {
            min_type_n: args.min_type_n,
            min_bucket_n: args.min_bucket_n,
        },
    );
    let before = calibration::evaluate(&eval_set, |s| s.current_temperature);
    let after = calibration::evaluate(&eval_set, |s| fitted.temperature_for(s));
    let threshold = calibration::recommend_min_confidence(
        &eval_set,
        |s| fitted.temperature_for(s),
        args.target_error,
        10,
    );

    eprintln!(
        "[calibrate] {} samples fitted, {} held out",
        train.len(),
        held.len()
    );
    for qt in [
        QuestionType::Choice,
        QuestionType::Score,
        QuestionType::Noul,
    ] {
        let i = qt as usize;
        let n = fitted.samples_by_type[i];
        if n == 0 {
            continue;
        }
        let note = if fitted.fitted_types[i] {
            String::new()
        } else {
            format!("  (kept: {n} < --min-type-n {})", args.min_type_n)
        };
        eprintln!(
            "  {:<6} T {:.3} -> {:.3}{note}",
            qt.as_str(),
            current[i],
            fitted.temperature[i]
        );
    }
    for (k, t) in &fitted.temperature_by_options {
        eprintln!("  {k:<12} T = {t:.3}");
    }
    for c in &fitted.clamped {
        eprintln!(
            "  note: {} fitted T={:.3}, clamped to {:.3}",
            c.key, c.fitted, c.applied
        );
    }
    eprintln!("[calibrate] measured on {eval_name}:");
    eprintln!("{}", fmt_metrics("before", &before));
    eprintln!("{}", fmt_metrics("after", &after));
    match &threshold {
        Some(t) => eprintln!(
            "[calibrate] min_confidence {:.3} answers {:.0}% at {:.1}% accuracy (target error {:.1}%)",
            t.min_confidence,
            t.coverage * 100.0,
            t.accuracy * 100.0,
            args.target_error * 100.0
        ),
        None => eprintln!(
            "[calibrate] no min_confidence reaches {:.1}% error on this data",
            args.target_error * 100.0
        ),
    }
    if eval_set.len() < 100 {
        eprintln!(
            "[calibrate] warning: only {} samples measured; these numbers are noisy",
            eval_set.len()
        );
    }

    let report = json!({
        "model": args.model.model,
        "adapter": args.adapter,
        "lang": lang,
        "data": args.data.display().to_string(),
        "rows": n_rows,
        "samples": samples.len(),
        "fit_samples": train.len(),
        "holdout_samples": held.len(),
        "holdout": args.holdout,
        "seed": args.seed,
        "options": {"min_type_n": args.min_type_n, "min_bucket_n": args.min_bucket_n},
        "temperature_before": current,
        "fitted": fitted,
        "measured_on": eval_name,
        "before": before,
        "after": after,
        "target_error": args.target_error,
        "recommended_min_confidence": threshold,
        "created_unix": SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
    });

    if args.dry_run {
        eprintln!("[calibrate] dry run: nothing written");
        return Ok(());
    }

    // Start from the source adapter's config so its LoRA settings and other languages survive.
    let mut cfg: Map<String, Value> = match &src_dir {
        Some(dir) => match std::fs::read(dir.join("adapter_config.json")) {
            Ok(b) => serde_json::from_slice(&b)?,
            Err(_) => Map::new(),
        },
        None => Map::new(),
    };
    if src_dir.is_none() {
        cfg.insert("r".into(), json!(0));
        cfg.insert("lora_alpha".into(), json!(0.0));
        cfg.insert("base_model_name_or_path".into(), json!(args.model.model));
    }
    calibration::apply_to_adapter_config(&mut cfg, &fitted, lang);

    std::fs::create_dir_all(&out_dir)?;
    if let Some(src) = &src_dir
        && !in_place
    {
        for f in ["adapter_model.safetensors", "lora.safetensors"] {
            if src.join(f).is_file() {
                std::fs::copy(src.join(f), out_dir.join(f))?;
            }
        }
    }
    write_atomic(
        &out_dir.join("adapter_config.json"),
        &serde_json::to_vec_pretty(&cfg)?,
    )?;
    write_atomic(
        &out_dir.join("calibration_report.json"),
        &serde_json::to_vec_pretty(&report)?,
    )?;

    // Load what was written, as the server will, so a broken file fails here.
    adapters::load_one(&args.name, &out_dir, 1, &loaded.shapes)
        .map_err(|e| format!("written adapter does not load: {e}"))?;
    eprintln!(
        "[calibrate] wrote {} ; serve with model \"{}:{}\" (POST /v1/adapters/reload if running)",
        out_dir.display(),
        args.model.model,
        args.name
    );
    Ok(())
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}
