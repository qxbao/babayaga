//! Shared helpers for the golden parity tests.
//!
//! Goldens live in `fixtures/golden/<checkpoint>/` and are copied from upstream Laya
//! (`laya-rust/tests/golden`) by `sync/sync.py`. Each `case_*.json` records, for one state and a
//! question set, what the Python reference produced: the token ids and marker positions of every
//! question sequence, the raw logits, and the decoded answers.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use laya_core::{
    CheckpointConfig, HfTokenizer, LayaBackend, LayaModelWeights, LayaTokenizer, QuantFormat,
};
use serde_json::Value;

/// Workspace root (two levels above this crate).
pub fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

pub fn golden_dir(checkpoint: &str) -> PathBuf {
    workspace_root()
        .join("fixtures")
        .join("golden")
        .join(checkpoint)
}

/// `BABAYAGA_MODELS_DIR`, else `<workspace>/models`.
pub fn models_dir() -> PathBuf {
    std::env::var_os("BABAYAGA_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_root().join("models"))
}

pub fn checkpoint_dir(checkpoint: &str) -> PathBuf {
    let dir = models_dir().join(checkpoint);
    assert!(
        dir.join("model.safetensors").is_file(),
        "checkpoint '{checkpoint}' not found in {} (run `make models`)",
        dir.display()
    );
    dir
}

pub fn read_json(path: &Path) -> Value {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

pub struct Case {
    pub name: String,
    pub json: Value,
}

/// Every `case_*.json` of a checkpoint, sorted by file name.
pub fn cases(checkpoint: &str) -> Vec<Case> {
    let dir = golden_dir(checkpoint);
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("read {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("case_") && n.ends_with(".json"))
        })
        .collect();
    paths.sort();
    paths
        .into_iter()
        .map(|p| Case {
            name: p.file_stem().unwrap().to_string_lossy().into_owned(),
            json: read_json(&p),
        })
        .collect()
}

/// Sequence budgets a supported case asks for.
#[derive(Debug, Clone, Copy, Default)]
pub struct Budgets {
    pub max_len: Option<usize>,
    pub head_max_len: Option<usize>,
}

/// Whether a case is in scope for the single-state checks, and with which budgets.
///
/// In scope: one state with recorded `per_question` sequences and a `result`, and no options
/// beyond positive integer `max_len` / `head_max_len`. Out of scope for now (reported, not
/// silently dropped): batches, long-document windows, error cases, per-language temperature
/// tables, abstention gates, shortlists, and Python's non-integer budget spellings.
pub fn single_state_scope(case: &Case) -> Result<Budgets, String> {
    let j = &case.json;
    for key in ["per_question", "result", "state"] {
        if j.get(key).is_none() {
            return Err(format!("no '{key}'"));
        }
    }
    for key in ["lang_temperatures", "shortlist_k", "reduced_questions"] {
        if j.get(key).is_some() {
            return Err(format!("uses '{key}'"));
        }
    }
    let mut b = Budgets::default();
    if let Some(opts) = j.get("options").and_then(Value::as_object) {
        for (k, v) in opts {
            let n = v.as_u64().filter(|n| *n > 0).map(|n| n as usize);
            match (k.as_str(), n) {
                ("max_len", Some(n)) => b.max_len = Some(n),
                ("head_max_len", Some(n)) => b.head_max_len = Some(n),
                _ => return Err(format!("option {k}={v}")),
            }
        }
    }
    Ok(b)
}

pub struct Model {
    pub config: Arc<CheckpointConfig>,
    pub tokenizer: Arc<dyn LayaTokenizer>,
    pub weights: LayaModelWeights,
}

pub fn load_model(checkpoint: &str) -> Model {
    let dir = checkpoint_dir(checkpoint);
    let config = Arc::new(CheckpointConfig::from_checkpoint_dir(&dir).expect("config"));
    let weights =
        LayaModelWeights::open_checkpoint_dir(&dir, &config.encoder, config.agent.head_layers)
            .expect("weights");
    let tokenizer: Arc<dyn LayaTokenizer> =
        Arc::new(HfTokenizer::from_checkpoint_dir(&dir).expect("tokenizer"));
    Model {
        config,
        tokenizer,
        weights,
    }
}

pub fn cpu_backend(model: &Model, quant: QuantFormat) -> Arc<dyn LayaBackend> {
    Arc::new(
        laya_cpu::CpuBackend::load(&model.config, &model.weights, quant, None)
            .expect("cpu backend"),
    )
}

/// Compares `expected` (golden) against `actual`, recursing through objects and arrays.
///
/// Every key of the golden must be present in `actual`; extra keys in `actual` are ignored.
/// Numbers must agree within `tol`, everything else exactly. Each disagreement is pushed to
/// `out` with its JSON path.
pub fn diff_json(path: &str, expected: &Value, actual: &Value, tol: f64, out: &mut Vec<String>) {
    match (expected, actual) {
        (Value::Object(e), Value::Object(a)) => {
            for (k, ev) in e {
                match a.get(k) {
                    Some(av) => diff_json(&format!("{path}.{k}"), ev, av, tol, out),
                    None => out.push(format!("{path}.{k}: missing")),
                }
            }
        }
        (Value::Array(e), Value::Array(a)) => {
            if e.len() != a.len() {
                out.push(format!("{path}: length {} != {}", e.len(), a.len()));
                return;
            }
            for (i, (ev, av)) in e.iter().zip(a).enumerate() {
                diff_json(&format!("{path}[{i}]"), ev, av, tol, out);
            }
        }
        (Value::Number(e), Value::Number(a)) => {
            let (e, a) = (e.as_f64().unwrap(), a.as_f64().unwrap());
            if (e - a).abs() > tol {
                out.push(format!(
                    "{path}: expected {e}, got {a} (|d|={:.2e})",
                    (e - a).abs()
                ));
            }
        }
        _ if expected == actual => {}
        _ => out.push(format!("{path}: expected {expected}, got {actual}")),
    }
}

/// Largest absolute difference between numeric leaves at the same path.
pub fn max_abs_diff(expected: &Value, actual: &Value) -> f64 {
    match (expected, actual) {
        (Value::Object(e), Value::Object(a)) => e
            .iter()
            .filter_map(|(k, ev)| a.get(k).map(|av| max_abs_diff(ev, av)))
            .fold(0.0, f64::max),
        (Value::Array(e), Value::Array(a)) => e
            .iter()
            .zip(a)
            .map(|(ev, av)| max_abs_diff(ev, av))
            .fold(0.0, f64::max),
        (Value::Number(e), Value::Number(a)) => (e.as_f64().unwrap() - a.as_f64().unwrap()).abs(),
        _ => 0.0,
    }
}
