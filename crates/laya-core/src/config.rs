//! Dynamic checkpoint configuration parser (`encoder/config.json` + `rl_agent_config.json`).
//!
//! Zero hardcoded dimensions: reads ModernBERT-large (`english`, `typed-decisions`), mmBERT-base
//! (`multilingual`), and custom fine-tunes directly from checkpoint JSON files or byte slices.

use crate::error::{LayaError, Result};
use crate::sequence::QuestionType;
use half::f16;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

pub const TEMP_MIN: f64 = 0.5;
pub const TEMP_MAX: f64 = 5.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionLayerType {
    FullAttention,
    SlidingAttention,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncoderConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub norm_eps: f32,
    pub local_attention: usize,
    pub global_attn_every_n_layers: usize,
    pub global_rope_theta: f32,
    pub local_rope_theta: f32,
    pub max_position_embeddings: usize,
    pub layer_types: Vec<AttentionLayerType>,
    pub pad_token_id: Option<u32>,
    pub cls_token_id: Option<u32>,
    pub sep_token_id: Option<u32>,
    pub mask_token_id: Option<u32>,
}

/// Precomputed rotate-half RoPE cosine/sine tables of shape `[max_seq_len, head_dim / 2]`.
#[derive(Debug, Clone)]
pub struct RopeTables {
    pub max_seq_len: usize,
    pub half_dim: usize,
    pub full_cos: Vec<f32>,
    pub full_sin: Vec<f32>,
    pub sliding_cos: Vec<f32>,
    pub sliding_sin: Vec<f32>,
}

impl RopeTables {
    #[inline]
    pub fn cos_sin_for(&self, layer_type: AttentionLayerType) -> (&[f32], &[f32]) {
        match layer_type {
            AttentionLayerType::FullAttention => (&self.full_cos, &self.full_sin),
            AttentionLayerType::SlidingAttention => (&self.sliding_cos, &self.sliding_sin),
        }
    }
}

impl EncoderConfig {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let v: Value = serde_json::from_slice(bytes)?;
        Self::from_json_value(&v)
    }

    pub fn from_json_value(v: &Value) -> Result<Self> {
        let obj = v
            .as_object()
            .ok_or_else(|| LayaError::Config("encoder config.json must be an object".into()))?;

        let req_usize = |key: &str| -> Result<usize> {
            obj.get(key)
                .and_then(|x| x.as_u64())
                .map(|n| n as usize)
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    LayaError::Config(format!("missing or invalid '{key}' in encoder config.json"))
                })
        };

        let vocab_size = req_usize("vocab_size")?;
        let hidden_size = req_usize("hidden_size")?;
        let num_hidden_layers = req_usize("num_hidden_layers")?;
        let num_attention_heads = req_usize("num_attention_heads")?;
        if hidden_size % num_attention_heads != 0 {
            return Err(LayaError::Config(format!(
                "hidden_size ({hidden_size}) not divisible by num_attention_heads ({num_attention_heads})"
            )));
        }
        let head_dim = hidden_size / num_attention_heads;
        if head_dim % 2 != 0 {
            return Err(LayaError::Config(format!(
                "head_dim ({head_dim}) must be even for RoPE"
            )));
        }
        let intermediate_size = req_usize("intermediate_size")?;

        let norm_eps = obj
            .get("norm_eps")
            .or_else(|| obj.get("layer_norm_eps"))
            .and_then(|x| x.as_f64())
            .unwrap_or(1e-5) as f32;

        let local_attention = obj
            .get("local_attention")
            .and_then(|x| x.as_u64())
            .unwrap_or(128) as usize;

        let global_attn_every_n_layers = obj
            .get("global_attn_every_n_layers")
            .and_then(|x| x.as_u64())
            .unwrap_or(3)
            .max(1) as usize;

        let rope_params = obj.get("rope_parameters").and_then(|x| x.as_object());
        let global_rope_theta = rope_params
            .and_then(|rp| rp.get("full_attention"))
            .and_then(|fa| fa.get("rope_theta"))
            .and_then(|x| x.as_f64())
            .or_else(|| obj.get("global_rope_theta").and_then(|x| x.as_f64()))
            .unwrap_or(160_000.0) as f32;

        let local_rope_theta = rope_params
            .and_then(|rp| rp.get("sliding_attention"))
            .and_then(|sa| sa.get("rope_theta"))
            .and_then(|x| x.as_f64())
            .or_else(|| obj.get("local_rope_theta").and_then(|x| x.as_f64()))
            .unwrap_or(global_rope_theta as f64) as f32;

        let max_position_embeddings = obj
            .get("max_position_embeddings")
            .and_then(|x| x.as_u64())
            .unwrap_or(8192) as usize;

        let layer_types = if let Some(arr) = obj.get("layer_types").and_then(|x| x.as_array())
            && arr.len() == num_hidden_layers
        {
            let mut out = Vec::with_capacity(num_hidden_layers);
            for item in arr {
                match item.as_str() {
                    Some("sliding_attention") => out.push(AttentionLayerType::SlidingAttention),
                    _ => out.push(AttentionLayerType::FullAttention),
                }
            }
            out
        } else {
            (0..num_hidden_layers)
                .map(|i| {
                    if i % global_attn_every_n_layers == 0 {
                        AttentionLayerType::FullAttention
                    } else {
                        AttentionLayerType::SlidingAttention
                    }
                })
                .collect()
        };

        let opt_u32 =
            |key: &str| obj.get(key).and_then(|x| x.as_u64()).map(|n| n as u32);

        Ok(Self {
            model_type: obj
                .get("model_type")
                .and_then(|x| x.as_str())
                .unwrap_or("modernbert")
                .to_string(),
            vocab_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            head_dim,
            intermediate_size,
            norm_eps,
            local_attention,
            global_attn_every_n_layers,
            global_rope_theta,
            local_rope_theta,
            max_position_embeddings,
            layer_types,
            pad_token_id: opt_u32("pad_token_id"),
            cls_token_id: opt_u32("cls_token_id"),
            sep_token_id: opt_u32("sep_token_id"),
            mask_token_id: opt_u32("mask_token_id"),
        })
    }

    /// Sliding-window attention radius (`W = local_attention / 2`, e.g. `64` for `128`).
    #[inline]
    pub fn sliding_window_radius(&self) -> usize {
        self.local_attention / 2
    }

    /// Number of attention heads in the 2-layer Decision Head (`max(1, D / 64)`).
    #[inline]
    pub fn decision_head_num_heads(&self) -> usize {
        (self.hidden_size / 64).max(1)
    }

    /// Per-head dimension in the Decision Head (`D / H_head`, typically `64`).
    #[inline]
    pub fn decision_head_dim(&self) -> usize {
        self.hidden_size / self.decision_head_num_heads()
    }

    /// Precompute rotate-half RoPE `(cos, sin)` tables `[max_seq_len, head_dim / 2]`.
    /// Setting `round_via_fp16 = true` rounds `cos`/`sin` through IEEE-754 FP16 to match
    /// HuggingFace ModernBERT / PyTorch FP16 buffers bit-for-bit.
    pub fn precompute_rope_tables(&self, max_seq_len: usize, round_via_fp16: bool) -> RopeTables {
        let half = self.head_dim / 2;
        let build = |theta: f32| -> (Vec<f32>, Vec<f32>) {
            let inv_freq: Vec<f32> = (0..half)
                .map(|j| 1.0f32 / theta.powf((2 * j) as f32 / (self.head_dim as f32)))
                .collect();
            let mut cos_t = Vec::with_capacity(max_seq_len * half);
            let mut sin_t = Vec::with_capacity(max_seq_len * half);
            for pos in 0..max_seq_len {
                let p = pos as f32;
                for &inv in &inv_freq {
                    let angle = p * inv;
                    let mut c = angle.cos();
                    let mut s = angle.sin();
                    if round_via_fp16 {
                        c = f16::from_f32(c).to_f32();
                        s = f16::from_f32(s).to_f32();
                    }
                    cos_t.push(c);
                    sin_t.push(s);
                }
            }
            (cos_t, sin_t)
        };

        let (full_cos, full_sin) = build(self.global_rope_theta);
        let (sliding_cos, sliding_sin) = if (self.local_rope_theta - self.global_rope_theta).abs()
            < f32::EPSILON
        {
            (full_cos.clone(), full_sin.clone())
        } else {
            build(self.local_rope_theta)
        };

        RopeTables {
            max_seq_len,
            half_dim: half,
            full_cos,
            full_sin,
            sliding_cos,
            sliding_sin,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LangTemperatureEntry {
    pub temperature: Option<[f64; 3]>,
    pub temperature_by_options: HashMap<String, f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentConfig {
    pub encoder: Option<String>,
    pub model_name: String,
    pub head_layers: usize,
    pub max_len: usize,
    pub head_max_len: usize,
    pub temperature: [f64; 3],
    pub temperature_by_options: HashMap<String, f64>,
    pub lang_temperatures: HashMap<String, LangTemperatureEntry>,
    pub option_layout: Option<String>,
}

#[inline]
pub fn clamp_temperature(t: f64) -> f64 {
    if !t.is_finite() {
        1.0
    } else {
        t.clamp(TEMP_MIN, TEMP_MAX)
    }
}

#[inline]
pub fn temp_bucket(qtype: QuestionType, option_count: usize) -> String {
    let size = if option_count <= 2 {
        "2"
    } else if option_count <= 5 {
        "3-5"
    } else if option_count <= 10 {
        "6-10"
    } else {
        "11+"
    };
    format!("{}:{size}", qtype.as_str())
}

impl AgentConfig {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let v: Value = serde_json::from_slice(bytes)?;
        Self::from_json_value(&v)
    }

    pub fn from_json_value(v: &Value) -> Result<Self> {
        let obj = v
            .as_object()
            .ok_or_else(|| LayaError::Config("rl_agent_config.json must be an object".into()))?;

        let encoder = obj
            .get("encoder")
            .and_then(|x| x.as_str())
            .map(str::to_string);
        let model_name = obj
            .get("model_name")
            .and_then(|x| x.as_str())
            .unwrap_or("laya-rl-agent")
            .to_string();
        let head_layers = obj
            .get("head_layers")
            .and_then(|x| x.as_u64())
            .unwrap_or(2) as usize;
        let max_len = obj
            .get("max_len")
            .and_then(|x| x.as_u64())
            .unwrap_or(512)
            .max(16) as usize;
        let head_max_len = obj
            .get("head_max_len")
            .and_then(|x| x.as_u64())
            .unwrap_or(192)
            .max(8) as usize;

        let mut temperature = [1.0f64; 3];
        if let Some(arr) = obj.get("temperature").and_then(|x| x.as_array()) {
            for (idx, item) in arr.iter().take(3).enumerate() {
                let raw = item.as_f64().unwrap_or(1.0);
                temperature[idx] = clamp_temperature(raw);
            }
        }

        let mut temperature_by_options = HashMap::new();
        if let Some(map) = obj.get("temperature_by_options").and_then(|x| x.as_object()) {
            for (k, val) in map {
                if let Some(f) = val.as_f64() {
                    temperature_by_options.insert(k.clone(), clamp_temperature(f));
                }
            }
        }

        let mut lang_temperatures = HashMap::new();
        if let Some(lmap) = obj.get("lang_temperatures").and_then(|x| x.as_object()) {
            for (lang_code, entry_val) in lmap {
                if let Some(eobj) = entry_val.as_object() {
                    let t_arr = eobj
                        .get("temperature")
                        .and_then(|x| x.as_array())
                        .map(|arr| {
                            let mut out = [1.0f64; 3];
                            for (i, v) in arr.iter().take(3).enumerate() {
                                out[i] = clamp_temperature(v.as_f64().unwrap_or(1.0));
                            }
                            out
                        });
                    let mut by_opt = HashMap::new();
                    if let Some(bm) = eobj
                        .get("temperature_by_options")
                        .and_then(|x| x.as_object())
                    {
                        for (bk, bv) in bm {
                            if let Some(f) = bv.as_f64() {
                                by_opt.insert(bk.clone(), clamp_temperature(f));
                            }
                        }
                    }
                    lang_temperatures.insert(
                        lang_code.to_ascii_lowercase(),
                        LangTemperatureEntry {
                            temperature: t_arr,
                            temperature_by_options: by_opt,
                        },
                    );
                }
            }
        }

        let option_layout = obj
            .get("option_layout")
            .and_then(|x| x.as_str())
            .map(str::to_string);

        Ok(Self {
            encoder,
            model_name,
            head_layers,
            max_len,
            head_max_len,
            temperature,
            temperature_by_options,
            lang_temperatures,
            option_layout,
        })
    }

    pub fn resolve_temperature(
        &self,
        qtype: QuestionType,
        option_count: usize,
        lang: Option<&str>,
    ) -> f64 {
        let bucket = temp_bucket(qtype, option_count);
        if let Some(l) = lang {
            let code = l.trim().to_ascii_lowercase();
            let primary = code.split(['-', '_', '.']).next().unwrap_or("");
            for candidate in [code.as_str(), primary] {
                if let Some(lt) = self.lang_temperatures.get(candidate) {
                    if let Some(&t) = lt.temperature_by_options.get(&bucket) {
                        return t;
                    }
                    if let Some(arr) = lt.temperature {
                        return arr[qtype as usize];
                    }
                }
            }
        }
        self.temperature_by_options
            .get(&bucket)
            .copied()
            .unwrap_or_else(|| self.temperature[qtype as usize])
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointConfig {
    pub encoder: EncoderConfig,
    pub agent: AgentConfig,
}

impl CheckpointConfig {
    pub fn from_json_bytes(encoder_json: &[u8], agent_json: &[u8]) -> Result<Self> {
        Ok(Self {
            encoder: EncoderConfig::from_json_bytes(encoder_json)?,
            agent: AgentConfig::from_json_bytes(agent_json)?,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_checkpoint_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let enc_path = if dir.join("encoder/config.json").is_file() {
            dir.join("encoder/config.json")
        } else {
            dir.join("config.json")
        };
        let enc_bytes = std::fs::read(&enc_path).map_err(|e| {
            LayaError::Config(format!("failed reading {}: {e}", enc_path.display()))
        })?;
        let agent_path = dir.join("rl_agent_config.json");
        let agent_bytes = std::fs::read(&agent_path).map_err(|e| {
            LayaError::Config(format!("failed reading {}: {e}", agent_path.display()))
        })?;
        Self::from_json_bytes(&enc_bytes, &agent_bytes)
    }
}
