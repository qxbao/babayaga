//! Multi-LoRA adapter loader (`adapter_model.safetensors` + optional `adapter_config.json`) and
//! lock-free hot-reloadable `AdapterRegistry` (`ArcSwap`).

use crate::config::{LangTemperatureEntry, clamp_temperature, temp_bucket};
use crate::error::{LayaError, Result};
use crate::sequence::QuestionType;
use crate::weights::{RawTensorWrite, SafeTensorsArchive, TensorDtype, write_safetensors_bytes};
use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Split `"multilingual:vi-support"` into `(Some("multilingual"), Some("vi-support"))`.
pub fn split_model_and_adapter(raw: &str) -> (Option<&str>, Option<&str>) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (None, None);
    }
    if let Some((base, adapter)) = trimmed.split_once(':') {
        let base_opt = (!base.trim().is_empty()).then_some(base.trim());
        let adapter_opt = (!adapter.trim().is_empty()).then_some(adapter.trim());
        (base_opt, adapter_opt)
    } else {
        (Some(trimmed), None)
    }
}

/// Low-rank delta `Y += (X @ A^T) @ B^T * scale` for a single linear projection `[out_features, in_features]`.
/// `lora_a` has shape `[rank, in_features]` (row-major), `lora_b` has shape `[out_features, rank]` (row-major).
#[derive(Debug, Clone)]
pub struct LoraLinearDelta {
    pub rank: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub scale: f32,
    pub lora_a: Vec<f32>,
    pub lora_b: Vec<f32>,
}

impl LoraLinearDelta {
    /// Reference FP32 application: `y[m, o] += scale * ((x[m] @ A^T) @ B^T)[o]` for `m in 0..rows`.
    pub fn apply_f32(&self, x: &[f32], y: &mut [f32], rows: usize) {
        let r = self.rank;
        let k = self.in_features;
        let n = self.out_features;
        if r == 0 || rows == 0 {
            return;
        }
        let mut tmp = vec![0.0f32; r];
        for m in 0..rows {
            let x_row = &x[m * k..(m + 1) * k];
            for r_idx in 0..r {
                let a_row = &self.lora_a[r_idx * k..(r_idx + 1) * k];
                let mut acc = 0.0f32;
                for i in 0..k {
                    acc += x_row[i] * a_row[i];
                }
                tmp[r_idx] = acc * self.scale;
            }
            let y_row = &mut y[m * n..(m + 1) * n];
            for o_idx in 0..n {
                let b_row = &self.lora_b[o_idx * r..(o_idx + 1) * r];
                let mut acc = 0.0f32;
                for r_idx in 0..r {
                    acc += tmp[r_idx] * b_row[r_idx];
                }
                y_row[o_idx] += acc;
            }
        }
    }

    pub fn memory_bytes(&self) -> u64 {
        ((self.lora_a.len() + self.lora_b.len()) * 4) as u64
    }
}

#[derive(Debug, Clone, Default)]
pub struct LoraLayerDeltas {
    pub wqkv: Option<LoraLinearDelta>,
    pub wo: Option<LoraLinearDelta>,
    pub wi: Option<LoraLinearDelta>,
    pub wo2: Option<LoraLinearDelta>,
}

impl LoraLayerDeltas {
    pub fn is_empty(&self) -> bool {
        self.wqkv.is_none() && self.wo.is_none() && self.wi.is_none() && self.wo2.is_none()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LoraLangTemperatureJson {
    #[serde(default)]
    pub temperature: Option<[f64; 3]>,
    #[serde(default)]
    pub temperature_by_options: HashMap<String, f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LoraConfigJson {
    #[serde(default)]
    pub r: Option<usize>,
    #[serde(default)]
    pub lora_alpha: Option<f32>,
    #[serde(default)]
    pub base_model_name_or_path: Option<String>,
    #[serde(default)]
    pub temperature: Option<[f64; 3]>,
    #[serde(default)]
    pub temperature_by_options: Option<HashMap<String, f64>>,
    #[serde(default)]
    pub lang_temperatures: Option<HashMap<String, LoraLangTemperatureJson>>,
}

pub type AdapterConfig = LoraConfigJson;

#[derive(Debug, Clone)]
pub struct LoraAdapter {
    pub name: String,
    pub version: u64,
    pub rank: usize,
    pub alpha: f32,
    pub base_model: Option<String>,
    pub layers: Vec<LoraLayerDeltas>,
    pub temperature_override: Option<[f64; 3]>,
    pub temperature_by_options_override: Option<HashMap<String, f64>>,
    pub lang_temperatures_override: HashMap<String, LangTemperatureEntry>,
}

impl LoraAdapter {
    pub fn memory_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|ly| {
                ly.wqkv.as_ref().map_or(0, LoraLinearDelta::memory_bytes)
                    + ly.wo.as_ref().map_or(0, LoraLinearDelta::memory_bytes)
                    + ly.wi.as_ref().map_or(0, LoraLinearDelta::memory_bytes)
                    + ly.wo2.as_ref().map_or(0, LoraLinearDelta::memory_bytes)
            })
            .sum()
    }

    /// True when this adapter carries zero LoRA weight matrices (a calibration-only adapter).
    /// Backends skip all LoRA matmul deltas (`0.00 ms` overhead) while `answers.rs` still applies
    /// its custom `temperature`, `temperature_by_options`, and `lang_temperatures`.
    #[inline]
    pub fn is_empty_weights(&self) -> bool {
        self.layers.iter().all(LoraLayerDeltas::is_empty)
    }

    /// Resolve per-adapter temperature override using upstream Laya priority:
    /// `lang_temperatures[lang].temperature_by_options[bucket]` -> `lang_temperatures[lang].temperature[qtype]`
    /// -> `temperature_by_options[bucket]` -> `temperature[qtype]`.
    pub fn resolve_temperature(
        &self,
        qtype: QuestionType,
        option_count: usize,
        lang: Option<&str>,
    ) -> Option<f64> {
        let bucket = temp_bucket(qtype, option_count);
        if let Some(l) = lang {
            let code = l.trim().to_ascii_lowercase();
            let primary = code.split(['-', '_', '.']).next().unwrap_or("");
            for candidate in [code.as_str(), primary] {
                if candidate.is_empty() {
                    continue;
                }
                if let Some(lt) = self.lang_temperatures_override.get(candidate) {
                    if let Some(&t) = lt.temperature_by_options.get(&bucket) {
                        return Some(t);
                    }
                    if let Some(arr) = lt.temperature {
                        return Some(arr[qtype as usize]);
                    }
                }
            }
        }
        if let Some(ref by_opt) = self.temperature_by_options_override
            && let Some(&t) = by_opt.get(&bucket)
        {
            return Some(t);
        }
        self.temperature_override.map(|arr| arr[qtype as usize])
    }

    /// Build a calibration-only adapter directly from `adapter_config.json` bytes (0 weight tensors).
    pub fn from_config_bytes(
        name: impl Into<String>,
        config_json_bytes: &[u8],
        version: u64,
    ) -> Result<Self> {
        let empty_st = write_safetensors_bytes(&[], None)?;
        Self::from_bytes(name, empty_st, Some(config_json_bytes), version)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_path(name: impl Into<String>, path: impl AsRef<Path>, version: u64) -> Result<Self> {
        let path = path.as_ref();
        if path.is_dir() {
            let cfg_bytes = std::fs::read(path.join("adapter_config.json")).ok();
            let st_opt = if path.join("adapter_model.safetensors").is_file() {
                Some(path.join("adapter_model.safetensors"))
            } else if path.join("lora.safetensors").is_file() {
                Some(path.join("lora.safetensors"))
            } else {
                None
            };
            if let Some(st_path) = st_opt {
                let archive = SafeTensorsArchive::open_mmap(&st_path)?;
                return Self::from_archive(name, &archive, cfg_bytes.as_deref(), version);
            }
            if let Some(cfg) = cfg_bytes {
                return Self::from_config_bytes(name, &cfg, version);
            }
            return Err(LayaError::Adapter(format!(
                "no adapter_model.safetensors or adapter_config.json found in '{}'",
                path.display()
            )));
        }

        let file_name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if file_name.ends_with(".json") {
            let cfg_bytes = std::fs::read(path)?;
            let stem = file_name
                .strip_suffix(".adapter_config.json")
                .or_else(|| file_name.strip_suffix(".json"))
                .unwrap_or("");
            if !stem.is_empty()
                && stem != "adapter_config"
                && let Some(parent) = path.parent()
            {
                let sibling_st = parent.join(format!("{stem}.safetensors"));
                if sibling_st.is_file() {
                    let archive = SafeTensorsArchive::open_mmap(&sibling_st)?;
                    return Self::from_archive(name, &archive, Some(&cfg_bytes), version);
                }
            }
            return Self::from_config_bytes(name, &cfg_bytes, version);
        }

        let sibling_cfg = path.parent().and_then(|parent| {
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            let candidates = [
                parent.join(format!("{stem}.adapter_config.json")),
                parent.join(format!("{stem}.config.json")),
                parent.join("adapter_config.json"),
            ];
            candidates.into_iter().find_map(|p| std::fs::read(p).ok())
        });
        let archive = SafeTensorsArchive::open_mmap(path)?;
        Self::from_archive(name, &archive, sibling_cfg.as_deref(), version)
    }

    pub fn from_bytes(
        name: impl Into<String>,
        safetensors_bytes: Vec<u8>,
        config_json_bytes: Option<&[u8]>,
        version: u64,
    ) -> Result<Self> {
        let archive = SafeTensorsArchive::from_bytes(safetensors_bytes)?;
        Self::from_archive(name, &archive, config_json_bytes, version)
    }

    pub fn from_archive(
        name: impl Into<String>,
        archive: &SafeTensorsArchive,
        config_json_bytes: Option<&[u8]>,
        version: u64,
    ) -> Result<Self> {
        let meta = archive.metadata();
        let mut cfg: LoraConfigJson = match config_json_bytes {
            Some(bytes) => serde_json::from_slice(bytes)?,
            None => meta
                .get("adapter_config")
                .and_then(|s| serde_json::from_str::<LoraConfigJson>(s).ok())
                .unwrap_or_default(),
        };
        if cfg.temperature.is_none()
            && let Some(t_str) = meta.get("temperature")
            && let Ok(arr) = serde_json::from_str::<[f64; 3]>(t_str)
        {
            cfg.temperature = Some(arr);
        }
        if cfg.temperature_by_options.is_none()
            && let Some(b_str) = meta.get("temperature_by_options")
            && let Ok(map) = serde_json::from_str::<HashMap<String, f64>>(b_str)
        {
            cfg.temperature_by_options = Some(map);
        }
        if cfg.lang_temperatures.is_none()
            && let Some(l_str) = meta.get("lang_temperatures")
            && let Ok(lmap) = serde_json::from_str::<HashMap<String, LoraLangTemperatureJson>>(l_str)
        {
            cfg.lang_temperatures = Some(lmap);
        }

        let meta_alpha = meta
            .get("lora_alpha")
            .and_then(|s| s.parse::<f32>().ok());
        let meta_base = meta.get("base_model").cloned();

        // Discover all `*.lora_A.weight` (or `*.lora_A`) keys across PEFT & bare naming conventions.
        let mut a_keys: Vec<String> = archive
            .tensor_names()
            .filter(|k| k.ends_with(".lora_A.weight") || k.ends_with(".lora_A"))
            .map(str::to_string)
            .collect();
        a_keys.sort();

        let has_only_marker_or_empty = archive.tensor_names().all(|t| {
            matches!(
                t,
                "__calibration_only__" | "__calibration_marker__" | "calibration_marker"
            )
        });
        let has_calibration_cfg = config_json_bytes.is_some()
            || cfg.temperature.is_some()
            || cfg.temperature_by_options.is_some()
            || cfg.lang_temperatures.is_some()
            || meta.get("calibration_only").is_some_and(|v| v == "true" || v == "1");

        if a_keys.is_empty() && !has_only_marker_or_empty && !has_calibration_cfg {
            return Err(LayaError::Adapter(
                "no '*.lora_A[.weight]' tensors found in LoRA archive".into(),
            ));
        }

        let (detected_rank, alpha, layers) = if a_keys.is_empty() {
            let r = 0usize;
            let a = cfg.lora_alpha.or(meta_alpha).unwrap_or(0.0);
            (r, a, Vec::new())
        } else {
            let mut max_layer = 0usize;
            let mut parsed_entries: Vec<(usize, &str, LoraLinearDelta)> = Vec::new();
            let mut det_rank = cfg.r.unwrap_or(0);

            for a_key in &a_keys {
                let b_key = if a_key.ends_with(".lora_A.weight") {
                    format!("{}.lora_B.weight", a_key.trim_end_matches(".lora_A.weight"))
                } else {
                    format!("{}.lora_B", a_key.trim_end_matches(".lora_A"))
                };
                if !archive.contains(&b_key) {
                    return Err(LayaError::Adapter(format!(
                        "missing matching '{b_key}' for '{a_key}'"
                    )));
                }

                let (layer_idx, target) = parse_lora_module_path(a_key)?;
                max_layer = max_layer.max(layer_idx);

                let a_info = archive.info(a_key)?;
                let b_info = archive.info(&b_key)?;
                if a_info.shape.len() != 2 || b_info.shape.len() != 2 {
                    return Err(LayaError::Adapter(format!(
                        "LoRA tensors '{a_key}' / '{b_key}' must be 2D"
                    )));
                }

                // Standard PEFT: A is [r, in], B is [out, r].
                let (rank, in_features, a_data) = if a_info.shape[0] <= a_info.shape[1] {
                    (a_info.shape[0], a_info.shape[1], archive.read_f32(a_key)?)
                } else {
                    // Transposed [in, r] -> transpose to [r, in]
                    let r = a_info.shape[1];
                    let inf = a_info.shape[0];
                    let raw = archive.read_f32(a_key)?;
                    (r, inf, transpose_2d(&raw, inf, r))
                };

                let (out_features, b_data) = if b_info.shape[1] == rank {
                    (b_info.shape[0], archive.read_f32(&b_key)?)
                } else if b_info.shape[0] == rank {
                    let outf = b_info.shape[1];
                    let raw = archive.read_f32(&b_key)?;
                    (outf, transpose_2d(&raw, rank, outf))
                } else {
                    return Err(LayaError::Adapter(format!(
                        "LoRA rank mismatch between '{a_key}' {:?} and '{b_key}' {:?}",
                        a_info.shape, b_info.shape
                    )));
                };

                det_rank = det_rank.max(rank);
                let alpha = cfg.lora_alpha.or(meta_alpha).unwrap_or(rank as f32);
                let scale = if rank > 0 { alpha / (rank as f32) } else { 0.0 };

                parsed_entries.push((
                    layer_idx,
                    target,
                    LoraLinearDelta {
                        rank,
                        in_features,
                        out_features,
                        scale,
                        lora_a: a_data,
                        lora_b: b_data,
                    },
                ));
            }

            let alpha = cfg
                .lora_alpha
                .or(meta_alpha)
                .unwrap_or(det_rank as f32);
            let mut built_layers = vec![LoraLayerDeltas::default(); max_layer + 1];
            for (layer_idx, target, delta) in parsed_entries {
                let slot = &mut built_layers[layer_idx];
                match target {
                    "wqkv" => slot.wqkv = Some(delta),
                    "wo" => slot.wo = Some(delta),
                    "wi" => slot.wi = Some(delta),
                    "wo2" => slot.wo2 = Some(delta),
                    _ => {}
                }
            }
            (det_rank, alpha, built_layers)
        };

        let temperature_override = cfg.temperature.map(|arr| {
            [
                clamp_temperature(arr[0]),
                clamp_temperature(arr[1]),
                clamp_temperature(arr[2]),
            ]
        });
        let temperature_by_options_override = cfg.temperature_by_options.map(|m| {
            m.into_iter()
                .map(|(k, v)| (k, clamp_temperature(v)))
                .collect()
        });
        let mut lang_temperatures_override = HashMap::new();
        if let Some(lmap) = cfg.lang_temperatures {
            for (lang_code, entry) in lmap {
                let t_arr = entry.temperature.map(|arr| {
                    [
                        clamp_temperature(arr[0]),
                        clamp_temperature(arr[1]),
                        clamp_temperature(arr[2]),
                    ]
                });
                let by_opt: HashMap<String, f64> = entry
                    .temperature_by_options
                    .into_iter()
                    .map(|(k, v)| (k, clamp_temperature(v)))
                    .collect();
                lang_temperatures_override.insert(
                    lang_code.trim().to_ascii_lowercase(),
                    LangTemperatureEntry {
                        temperature: t_arr,
                        temperature_by_options: by_opt,
                    },
                );
            }
        }

        Ok(Self {
            name: name.into(),
            version,
            rank: detected_rank,
            alpha,
            base_model: cfg.base_model_name_or_path.or(meta_base),
            layers,
            temperature_override,
            temperature_by_options_override,
            lang_temperatures_override,
        })
    }

    /// Build a deterministic synthetic LoRA SafeTensors buffer for testing hot-reload & parity.
    pub fn build_synthetic_safetensors(
        hidden_size: usize,
        num_layers: usize,
        rank: usize,
        alpha: f32,
        seed_scale: f32,
    ) -> Result<Vec<u8>> {
        let mut tensors_owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for layer in 0..num_layers {
            let a_vals: Vec<f32> = (0..rank * hidden_size)
                .map(|idx| (((idx + layer * 17) % 13) as f32 - 6.0) * 0.01 * seed_scale)
                .collect();
            let b_vals: Vec<f32> = (0..(3 * hidden_size) * rank)
                .map(|idx| (((idx + layer * 31) % 11) as f32 - 5.0) * 0.01 * seed_scale)
                .collect();
            tensors_owned.push((
                format!("encoder.layers.{layer}.attn.Wqkv.lora_A.weight"),
                vec![rank, hidden_size],
                bytemuck::cast_slice(&a_vals).to_vec(),
            ));
            tensors_owned.push((
                format!("encoder.layers.{layer}.attn.Wqkv.lora_B.weight"),
                vec![3 * hidden_size, rank],
                bytemuck::cast_slice(&b_vals).to_vec(),
            ));
        }
        let mut meta = HashMap::new();
        meta.insert("lora_alpha".to_string(), alpha.to_string());
        let writes: Vec<RawTensorWrite<'_>> = tensors_owned
            .iter()
            .map(|(name, shape, data)| RawTensorWrite {
                name: name.clone(),
                dtype: TensorDtype::F32,
                shape: shape.clone(),
                data,
            })
            .collect();
        write_safetensors_bytes(&writes, Some(&meta))
    }
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

fn parse_lora_module_path(key: &str) -> Result<(usize, &'static str)> {
    // Accepts both `base_model.model.encoder.layers.3.attn.Wqkv.lora_A.weight` and
    // `encoder.layers.3.mlp.Wo.lora_A.weight`.
    let parts: Vec<&str> = key.split('.').collect();
    let Some(layers_pos) = parts.iter().position(|&p| p == "layers") else {
        return Err(LayaError::Adapter(format!(
            "cannot find '.layers.<idx>.' in LoRA key '{key}'"
        )));
    };
    let layer_idx: usize = parts
        .get(layers_pos + 1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| LayaError::Adapter(format!("invalid layer index in LoRA key '{key}'")))?;

    let rest = &parts[layers_pos + 2..];
    let target = if rest.contains(&"Wqkv") {
        "wqkv"
    } else if rest.contains(&"attn") && rest.contains(&"Wo") {
        "wo"
    } else if rest.contains(&"Wi") {
        "wi"
    } else if rest.contains(&"mlp") && rest.contains(&"Wo") {
        "wo2"
    } else if rest.contains(&"wo2") {
        "wo2"
    } else {
        return Err(LayaError::Adapter(format!(
            "unsupported LoRA target projection in '{key}'"
        )));
    };
    Ok((layer_idx, target))
}

/// Lock-free Multi-LoRA registry supporting zero-downtime `ArcSwap` hot-reload.
pub struct AdapterRegistry {
    inner: ArcSwap<HashMap<String, Arc<LoraAdapter>>>,
    next_version: AtomicU64,
}

impl Default for AdapterRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl AdapterRegistry {
    pub fn new() -> Self {
        Self {
            inner: ArcSwap::from_pointee(HashMap::new()),
            next_version: AtomicU64::new(1),
        }
    }

    pub fn next_version(&self) -> u64 {
        self.next_version.fetch_add(1, Ordering::Relaxed)
    }

    #[inline]
    pub fn get(&self, name: &str) -> Option<Arc<LoraAdapter>> {
        self.inner.load().get(name).cloned()
    }

    pub fn list(&self) -> Vec<(String, u64, usize)> {
        let guard = self.inner.load();
        let mut out: Vec<(String, u64, usize)> = guard
            .iter()
            .map(|(k, v)| (k.clone(), v.version, v.rank))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    pub fn upsert(&self, key: impl Into<String>, adapter: Arc<LoraAdapter>) {
        let key = key.into();
        let mut next = (**self.inner.load()).clone();
        next.insert(key, adapter);
        self.inner.store(Arc::new(next));
    }

    pub fn remove(&self, key: &str) -> bool {
        let cur = self.inner.load();
        if !cur.contains_key(key) {
            return false;
        }
        let mut next = (**cur).clone();
        next.remove(key);
        self.inner.store(Arc::new(next));
        true
    }

    pub fn replace_all(&self, map: HashMap<String, Arc<LoraAdapter>>) {
        self.inner.store(Arc::new(map));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_calibration_only_and_lang_temperature_overrides() {
        let cfg_json = serde_json::to_vec(&json!({
            "base_model_name_or_path": "multilingual",
            "temperature": [1.4, 1.8, 0.7],
            "temperature_by_options": {
                "choice:3-5": 2.1,
                "choice:11+": 0.1
            },
            "lang_temperatures": {
                "vi": {
                    "temperature": [1.15, 1.25, 0.9],
                    "temperature_by_options": {
                        "choice:2": 1.05
                    }
                }
            }
        }))
        .unwrap();

        let cal = LoraAdapter::from_config_bytes("vi-cal", &cfg_json, 1).unwrap();
        assert!(cal.is_empty_weights());
        assert_eq!(cal.rank, 0);
        assert_eq!(cal.memory_bytes(), 0);
        assert_eq!(
            cal.resolve_temperature(QuestionType::Choice, 2, Some("vi-VN")),
            Some(1.05)
        );
        assert_eq!(
            cal.resolve_temperature(QuestionType::Choice, 4, Some("vi")),
            Some(1.15)
        );
        assert_eq!(
            cal.resolve_temperature(QuestionType::Choice, 4, Some("fr")),
            Some(2.1)
        );
        // Clamped from 0.1 -> 0.5
        assert_eq!(
            cal.resolve_temperature(QuestionType::Choice, 12, None),
            Some(0.5)
        );
        assert_eq!(
            cal.resolve_temperature(QuestionType::Score, 4, None),
            Some(1.8)
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_sidecar_adapter_config_json_from_path() {
        let dir = std::env::temp_dir().join(format!(
            "laya_lora_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. LoRA weights + `<name>.adapter_config.json` sidecar
        let st_bytes = LoraAdapter::build_synthetic_safetensors(32, 2, 4, 8.0, 1.0).unwrap();
        let st_path = dir.join("vi-lora.safetensors");
        let sidecar_path = dir.join("vi-lora.adapter_config.json");
        std::fs::write(&st_path, st_bytes).unwrap();
        std::fs::write(
            &sidecar_path,
            serde_json::to_vec(&json!({
                "r": 4,
                "lora_alpha": 16.0,
                "temperature": [1.6, 1.2, 1.0]
            }))
            .unwrap(),
        )
        .unwrap();

        let ad = LoraAdapter::from_path("vi-lora", &st_path, 1).unwrap();
        assert!(!ad.is_empty_weights());
        assert_eq!(ad.alpha, 16.0);
        assert_eq!(
            ad.resolve_temperature(QuestionType::Choice, 2, None),
            Some(1.6)
        );

        // 2. Standalone `<name>.adapter_config.json` calibration-only adapter
        let cal_cfg_path = dir.join("cal-only.adapter_config.json");
        std::fs::write(
            &cal_cfg_path,
            serde_json::to_vec(&json!({
                "temperature": [2.2, 1.1, 1.0]
            }))
            .unwrap(),
        )
        .unwrap();
        let cal_ad = LoraAdapter::from_path("cal-only", &cal_cfg_path, 2).unwrap();
        assert!(cal_ad.is_empty_weights());
        assert_eq!(
            cal_ad.resolve_temperature(QuestionType::Choice, 2, None),
            Some(2.2)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
