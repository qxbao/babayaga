//! LoRA and calibration-only adapters for the served checkpoint.
//!
//! Each adapter is a folder `<root>/<name>/` holding `adapter_config.json` and, for a LoRA,
//! `adapter_model.safetensors` (PEFT layout). A folder with only `adapter_config.json` is a
//! calibration-only adapter: it changes temperatures and costs nothing in the forward pass.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use laya_core::{AdapterRegistry, LayaModelWeights, LoraAdapter, LoraLinearDelta};
use serde::Serialize;

/// `(out_features, in_features)` of each projection a LoRA can target, per encoder layer.
#[derive(Debug, Clone)]
pub struct LayerShapes(Vec<[(&'static str, usize, usize); 4]>);

impl LayerShapes {
    pub fn of(w: &LayaModelWeights) -> Self {
        Self(
            w.encoder_layers
                .iter()
                .map(|l| {
                    [
                        ("Wqkv", l.wqkv.rows, l.wqkv.cols),
                        ("attn.Wo", l.wo.rows, l.wo.cols),
                        ("Wi", l.wi.rows, l.wi.cols),
                        ("mlp.Wo", l.wo2.rows, l.wo2.cols),
                    ]
                })
                .collect(),
        )
    }

    /// Rejects an adapter whose deltas do not fit this checkpoint. The backends index the
    /// deltas without bounds checks, so a mismatch must never reach them.
    pub fn check(&self, ad: &LoraAdapter) -> Result<(), String> {
        if ad.layers.len() > self.0.len() {
            return Err(format!(
                "targets layer {} but the checkpoint has {} layers",
                ad.layers.len() - 1,
                self.0.len()
            ));
        }
        for (i, (ly, shapes)) in ad.layers.iter().zip(&self.0).enumerate() {
            let deltas: [Option<&LoraLinearDelta>; 4] = [
                ly.wqkv.as_ref(),
                ly.wo.as_ref(),
                ly.wi.as_ref(),
                ly.wo2.as_ref(),
            ];
            for (d, &(name, out_f, in_f)) in deltas.into_iter().zip(shapes) {
                let Some(d) = d else { continue };
                if (d.out_features, d.in_features) != (out_f, in_f) {
                    return Err(format!(
                        "layer {i} {name}: delta is {}x{}, weight is {out_f}x{in_f}",
                        d.out_features, d.in_features
                    ));
                }
                if d.lora_a.len() != d.rank * in_f || d.lora_b.len() != out_f * d.rank {
                    return Err(format!(
                        "layer {i} {name}: tensor sizes do not match rank {}",
                        d.rank
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Adapter names are path components and the part after `:` in a model spec.
pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && !name.starts_with('.')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// Loads one adapter folder and checks it against the checkpoint.
pub fn load_one(
    name: &str,
    dir: &Path,
    version: u64,
    shapes: &LayerShapes,
) -> Result<LoraAdapter, String> {
    let ad = LoraAdapter::from_path(name, dir, version).map_err(|e| e.to_string())?;
    shapes.check(&ad)?;
    Ok(ad)
}

#[derive(Debug, Default, Serialize)]
pub struct ScanReport {
    pub loaded: Vec<String>,
    /// Folders that could not be loaded, with the reason. They are not served.
    pub failed: BTreeMap<String, String>,
}

/// Loads every adapter folder under `root` and swaps the registry's contents in one step.
/// A missing `root` means no adapters.
pub fn scan(root: &Path, reg: &AdapterRegistry, shapes: &LayerShapes, model: &str) -> ScanReport {
    let mut report = ScanReport::default();
    let mut map = HashMap::new();
    let entries = match std::fs::read_dir(root) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            reg.replace_all(map);
            return report;
        }
        Err(e) => {
            report
                .failed
                .insert(root.display().to_string(), e.to_string());
            return report;
        }
    };
    let mut dirs: Vec<_> = entries.flatten().filter(|e| e.path().is_dir()).collect();
    dirs.sort_by_key(|e| e.file_name());
    for entry in dirs {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !valid_name(&name) {
            report.failed.insert(
                name,
                "name must use only letters, digits, '-', '_' and '.'".into(),
            );
            continue;
        }
        match load_one(&name, &entry.path(), reg.next_version(), shapes) {
            Ok(ad) => {
                if let Some(base) = ad.base_model.as_deref()
                    && !base_matches(base, model)
                {
                    eprintln!(
                        "[babayaga] warning: adapter '{name}' was made for base '{base}', serving it on '{model}'"
                    );
                }
                map.insert(name.clone(), Arc::new(ad));
                report.loaded.push(name);
            }
            Err(e) => {
                report.failed.insert(name, e);
            }
        }
    }
    reg.replace_all(map);
    report
}

/// Whether an adapter's recorded base names this checkpoint (`multilingual`, a path ending in
/// it, or the `laya-multilingual` HF repo).
fn base_matches(base: &str, model: &str) -> bool {
    let last = base
        .trim_end_matches(['/', '\\'])
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(base);
    last == model || last == format!("laya-{model}")
}

#[derive(Debug, Serialize)]
pub struct AdapterInfo {
    pub name: String,
    pub version: u64,
    pub rank: usize,
    pub alpha: f32,
    pub calibration_only: bool,
    pub base_model: Option<String>,
    pub memory_mb: f64,
    pub calibrated_langs: Vec<String>,
}

pub fn info(ad: &LoraAdapter) -> AdapterInfo {
    let mut langs: Vec<String> = ad.lang_temperatures_override.keys().cloned().collect();
    langs.sort();
    AdapterInfo {
        name: ad.name.clone(),
        version: ad.version,
        rank: ad.rank,
        alpha: ad.alpha,
        calibration_only: ad.is_empty_weights(),
        base_model: ad.base_model.clone(),
        memory_mb: ad.memory_bytes() as f64 / 1_048_576.0,
        calibrated_langs: langs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_bases() {
        assert!(valid_name("vi-support_v2.1"));
        for bad in ["", "..", ".hidden", "a/b", "a:b", "a b"] {
            assert!(!valid_name(bad), "{bad}");
        }
        assert!(base_matches("multilingual", "multilingual"));
        assert!(base_matches(
            "convaiinnovations/laya-multilingual",
            "multilingual"
        ));
        assert!(base_matches("C:\\models\\multilingual\\", "multilingual"));
        assert!(!base_matches("english", "multilingual"));
    }
}
