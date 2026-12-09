//! `laya-wasm`: Browser WebGPU (`wgpu` WGSL) + WASM SIMD128 CPU SDK for Laya.
//!
//! Compiled with `wasm-pack build --target web --release` to produce `laya-webgpu.js` +
//! `laya-webgpu.wasm` for offline/in-browser inference and embedded `/playground` execution.

pub mod wasm_cpu;

use laya_core::{
    AdapterRegistry, AgentConfig, BuiltSequence, CheckpointConfig, ForwardBatch, HfTokenizer,
    LayaBackend, LayaError, LayaModelWeights, LayaTokenizer, LoraAdapter, MinConfidenceSpec,
    PythonJson, QuantFormat, QuestionHeadCache, QuestionSet, QuestionType, SafeTensorsArchive,
    SequenceBuilder, collate_sequences, decode_question_answer, split_model_and_adapter,
};
use laya_wgpu::WgpuBackend;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use wasm_bindgen::prelude::*;
use wasm_cpu::WasmCpuFallbackBackend;

enum BrowserCompute {
    WebGpu(WgpuBackend),
    CpuFallback(WasmCpuFallbackBackend),
}

impl BrowserCompute {
    fn backend_name(&self) -> &str {
        match self {
            Self::WebGpu(w) => w.name(),
            Self::CpuFallback(c) => c.name(),
        }
    }

    fn device_name(&self) -> String {
        match self {
            Self::WebGpu(w) => w.device_info(),
            Self::CpuFallback(c) => c.device_info(),
        }
    }

    fn max_len(&self) -> usize {
        match self {
            Self::WebGpu(w) => w.max_len(),
            Self::CpuFallback(c) => c.max_len(),
        }
    }

    fn memory_bytes(&self) -> u64 {
        match self {
            Self::WebGpu(w) => w.memory_bytes(),
            Self::CpuFallback(c) => c.memory_bytes(),
        }
    }

    async fn forward(&self, batch: &ForwardBatch<'_>) -> laya_core::Result<laya_core::ForwardOutput> {
        match self {
            Self::WebGpu(w) => w.forward_async(batch).await,
            Self::CpuFallback(c) => c.forward(batch),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendInfoDto {
    pub backend: String,
    pub device: String,
    pub quant: String,
    pub max_len: usize,
    pub memory_bytes: u64,
    pub loaded_adapters: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InitOptions {
    #[serde(alias = "model_url")]
    pub model_url: String,
    #[serde(alias = "tokenizer_url")]
    pub tokenizer_url: String,
    #[serde(default, alias = "config_url")]
    pub config_url: Option<String>,
    #[serde(default, alias = "agent_config_url")]
    pub agent_config_url: Option<String>,
    #[serde(default, alias = "lora_url")]
    pub lora_url: Option<String>,
    #[serde(default, alias = "lora_config_url")]
    pub lora_config_url: Option<String>,
    #[serde(default, alias = "lora_name")]
    pub lora_name: Option<String>,
    #[serde(default = "default_true", alias = "prefer_web_gpu")]
    pub prefer_web_gpu: bool,
}

pub type LoadFromUrlsOptions = InitOptions;

fn default_true() -> bool {
    true
}

fn to_js_err(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

/// Auto-infer `CheckpointConfig` directly from `SafeTensorsArchive` tensor shapes when
/// `config.json` or `rl_agent_config.json` is omitted during drag-and-drop file loading!
pub fn resolve_or_infer_config(
    archive: &SafeTensorsArchive,
    config_json: &str,
    agent_config_json: &str,
) -> laya_core::Result<CheckpointConfig> {
    let enc_bytes = if !config_json.trim().is_empty() {
        config_json.as_bytes().to_vec()
    } else {
        let emb_info = archive.info("encoder.embeddings.tok_embeddings.weight")?;
        if emb_info.shape.len() != 2 {
            return Err(LayaError::Config(
                "cannot infer encoder config: tok_embeddings is not 2D".into(),
            ));
        }
        let vocab_size = emb_info.shape[0];
        let hidden_size = emb_info.shape[1];
        let wi_info = archive.info("encoder.layers.0.mlp.Wi.weight")?;
        let intermediate_size = wi_info.shape[0] / 2;
        let mut num_layers = 0usize;
        while archive.contains(&format!("encoder.layers.{num_layers}.attn.Wqkv.weight"))
            || archive.contains(&format!("encoder.layers.{num_layers}.attn.Wqkv.weight.orig_shape"))
        {
            num_layers += 1;
        }
        let num_heads = (hidden_size / 64).max(1);
        // mmBERT-base (vocab >= 200k) uses 160,000 for both global and sliding RoPE theta!
        let local_theta = if vocab_size >= 200_000 { 160_000.0 } else { 10_000.0 };
        serde_json::to_vec(&json!({
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "num_hidden_layers": num_layers.max(1),
            "num_attention_heads": num_heads,
            "intermediate_size": intermediate_size,
            "local_attention": 128,
            "global_attn_every_n_layers": 3,
            "norm_eps": 1e-5,
            "rope_parameters": {
                "full_attention": { "rope_theta": 160000.0 },
                "sliding_attention": { "rope_theta": local_theta }
            }
        }))?
    };

    let agent_bytes = if !agent_config_json.trim().is_empty() {
        agent_config_json.as_bytes().to_vec()
    } else {
        let mut head_layers = 0usize;
        while archive.contains(&format!("head.layers.{head_layers}.norm1.weight")) {
            head_layers += 1;
        }
        let emb_v = archive
            .info("encoder.embeddings.tok_embeddings.weight")
            .map(|i| i.shape[0])
            .unwrap_or(50368);
        let default_max_len = if emb_v >= 200_000 { 1024 } else { 512 };
        let default_head_max = if emb_v >= 200_000 { 256 } else { 192 };
        serde_json::to_vec(&json!({
            "head_layers": head_layers,
            "max_len": default_max_len,
            "head_max_len": default_head_max,
            "model_name": "laya-browser",
            "temperature": [1.0, 1.0, 1.0]
        }))?
    };

    CheckpointConfig::from_json_bytes(&enc_bytes, &agent_bytes)
}

#[cfg(target_arch = "wasm32")]
async fn fetch_bytes(url: &str) -> Result<Vec<u8>, JsValue> {
    use wasm_bindgen::JsCast;
    use wasm_bindgen_futures::JsFuture;

    let resp_val = if let Some(win) = web_sys::window() {
        JsFuture::from(win.fetch_with_str(url)).await?
    } else {
        let global = js_sys::global();
        let worker: web_sys::WorkerGlobalScope = global
            .dyn_into()
            .map_err(|_| JsValue::from_str("no Window or WorkerGlobalScope for fetch()"))?;
        JsFuture::from(worker.fetch_with_str(url)).await?
    };
    let resp: web_sys::Response = resp_val.dyn_into()?;
    if !resp.ok() {
        return Err(JsValue::from_str(&format!(
            "HTTP {} fetching '{}'",
            resp.status(),
            url
        )));
    }
    let ab = JsFuture::from(resp.array_buffer()?).await?;
    Ok(js_sys::Uint8Array::new(&ab).to_vec())
}

#[cfg(target_arch = "wasm32")]
async fn fetch_optional_text(url: Option<&str>) -> String {
    let Some(u) = url.filter(|s| !s.trim().is_empty()) else {
        return String::new();
    };
    match fetch_bytes(u).await {
        Ok(b) => String::from_utf8(b).unwrap_or_default(),
        Err(_) => String::new(),
    }
}

#[cfg(target_arch = "wasm32")]
async fn fetch_utf8(url: &str) -> Result<String, JsValue> {
    let bytes = fetch_bytes(url).await?;
    String::from_utf8(bytes).map_err(|e| to_js_err(format!("'{url}' is not valid UTF-8: {e}")))
}

/// Parse a `LoraAdapter` from SafeTensors bytes + optional `.adapter_config.json`, supporting
/// 0-weight calibration-only adapters (empty `lora_bytes` + valid `config_json`, or standalone
/// `.adapter_config.json` bytes).
pub fn parse_lora_adapter(
    name: &str,
    lora_bytes: Option<Vec<u8>>,
    config_json: Option<&str>,
    version: u64,
) -> laya_core::Result<LoraAdapter> {
    let clean_name = name.trim();
    if clean_name.is_empty() {
        return Err(LayaError::Adapter(
            "LoRA adapter name must not be empty".into(),
        ));
    }
    let cfg_bytes = config_json
        .map(|s| s.trim_start_matches('\u{feff}'))
        .filter(|s| !s.trim().is_empty())
        .map(str::as_bytes);

    match lora_bytes.filter(|b| !b.is_empty()) {
        Some(st_bytes) => match LoraAdapter::from_bytes(clean_name, st_bytes.clone(), cfg_bytes, version) {
            Ok(ad) => Ok(ad),
            Err(st_err) => {
                if cfg_bytes.is_none()
                    && let Ok(txt) = std::str::from_utf8(&st_bytes)
                {
                    let trimmed = txt.trim_start_matches('\u{feff}').trim();
                    if trimmed.starts_with('{')
                        && let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed)
                        && (obj.contains_key("temperature")
                            || obj.contains_key("temperature_by_options")
                            || obj.contains_key("lang_temperatures")
                            || obj.contains_key("r")
                            || obj.contains_key("lora_alpha")
                            || obj.contains_key("base_model_name_or_path"))
                    {
                        return LoraAdapter::from_config_bytes(clean_name, trimmed.as_bytes(), version);
                    }
                }
                Err(st_err)
            }
        },
        None => match cfg_bytes {
            Some(cb) => LoraAdapter::from_config_bytes(clean_name, cb, version),
            None => Err(LayaError::Adapter(format!(
                "LoRA adapter '{clean_name}' requires non-empty safetensors bytes or configJson"
            ))),
        },
    }
}

#[wasm_bindgen]
pub struct LayaBrowserEngine {
    config: Arc<CheckpointConfig>,
    tokenizer: Arc<HfTokenizer>,
    compute: BrowserCompute,
    adapters: AdapterRegistry,
    adapter_seq: AtomicU64,
    head_cache: QuestionHeadCache,
}

#[wasm_bindgen]
impl LayaBrowserEngine {
    /// Load a Laya checkpoint + optional LoRA / calibration adapter from remote/local HTTP URLs in
    /// the browser (`loraUrl` + optional `loraConfigUrl`, or `loraConfigUrl` alone for 0-weight
    /// calibration-only adapters).
    #[wasm_bindgen(js_name = loadFromUrls)]
    pub async fn load_from_urls(options: JsValue) -> Result<LayaBrowserEngine, JsValue> {
        let opts: InitOptions = serde_wasm_bindgen::from_value(options)
            .map_err(|e| to_js_err(format!("invalid loadFromUrls options: {e}")))?;

        #[cfg(target_arch = "wasm32")]
        {
            let weights_bytes = fetch_bytes(&opts.model_url).await?;
            let tok_bytes = fetch_bytes(&opts.tokenizer_url).await?;
            let tok_json = String::from_utf8(tok_bytes)
                .map_err(|e| to_js_err(format!("tokenizer.json is not valid UTF-8: {e}")))?;
            let cfg_json = fetch_optional_text(opts.config_url.as_deref()).await;
            let agent_cfg_json = fetch_optional_text(opts.agent_config_url.as_deref()).await;
            let lora_bytes = match opts.lora_url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Some(lu) => Some(fetch_bytes(lu).await?),
                None => None,
            };
            let lora_cfg_json = match opts
                .lora_config_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(cu) => Some(fetch_utf8(cu).await?),
                None => None,
            };

            let engine = Self::build_inner_with_lora_config(
                weights_bytes,
                &tok_json,
                &cfg_json,
                &agent_cfg_json,
                lora_bytes,
                lora_cfg_json.as_deref(),
                opts.lora_name.as_deref().unwrap_or("default"),
                opts.prefer_web_gpu,
            )
            .await
            .map_err(to_js_err)?;
            Ok(engine)
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = opts;
            Err(to_js_err("loadFromUrls requires wasm32 browser target"))
        }
    }

    /// Load a Laya checkpoint directly from in-memory `Uint8Array` / string buffers (e.g. local
    /// drag-and-drop `File` objects — 100% offline, zero network requests!).
    #[wasm_bindgen(js_name = loadFromBytes)]
    pub async fn load_from_bytes(
        weights_bytes: &[u8],
        tokenizer_json: &str,
        config_json: &str,
        agent_config_json: &str,
        lora_bytes: Option<Vec<u8>>,
        prefer_web_gpu: Option<bool>,
        lora_config_json: Option<String>,
    ) -> Result<LayaBrowserEngine, JsValue> {
        Self::build_inner_with_lora_config(
            weights_bytes.to_vec(),
            tokenizer_json,
            config_json,
            agent_config_json,
            lora_bytes,
            lora_config_json.as_deref(),
            "default",
            prefer_web_gpu.unwrap_or(true),
        )
        .await
        .map_err(to_js_err)
    }

    /// Hot-load a named Multi-LoRA `.safetensors` adapter + optional `.adapter_config.json` (or
    /// empty `loraBytes` + `configJson` for a 0-weight calibration-only adapter) into browser
    /// memory without reloading the base model weights!
    #[wasm_bindgen(js_name = loadLoraFromBytes)]
    pub fn load_lora_from_bytes(
        &self,
        name: &str,
        lora_bytes: Option<Vec<u8>>,
        config_json: Option<String>,
    ) -> Result<(), JsValue> {
        self.load_lora_bytes_inner(name, lora_bytes, config_json.as_deref())
            .map_err(to_js_err)
    }

    /// Hot-load a named Multi-LoRA `.safetensors` adapter and/or `.adapter_config.json` from HTTP
    /// URLs at runtime without reloading the base model weights!
    #[wasm_bindgen(js_name = loadLoraFromUrls)]
    pub async fn load_lora_from_urls(
        &self,
        name: &str,
        lora_url: Option<String>,
        config_url: Option<String>,
    ) -> Result<(), JsValue> {
        #[cfg(target_arch = "wasm32")]
        {
            let clean_lora_url = lora_url.as_deref().map(str::trim).filter(|s| !s.is_empty());
            let clean_cfg_url = config_url.as_deref().map(str::trim).filter(|s| !s.is_empty());
            if clean_lora_url.is_none() && clean_cfg_url.is_none() {
                return Err(to_js_err(
                    "loadLoraFromUrls requires at least one of loraUrl or configUrl",
                ));
            }
            let lora_bytes = match clean_lora_url {
                Some(lu) => Some(fetch_bytes(lu).await?),
                None => None,
            };
            let cfg_json = match clean_cfg_url {
                Some(cu) => Some(fetch_utf8(cu).await?),
                None => None,
            };
            self.load_lora_bytes_inner(name, lora_bytes, cfg_json.as_deref())
                .map_err(to_js_err)
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = (name, lora_url, config_url);
            Err(to_js_err("loadLoraFromUrls requires wasm32 browser target"))
        }
    }

    /// Return backend & adapter diagnostics `{ backend, device, quant, max_len, memory_bytes, loaded_adapters }`.
    #[wasm_bindgen(js_name = backendInfo)]
    pub fn backend_info(&self) -> Result<JsValue, JsValue> {
        let dto = BackendInfoDto {
            backend: self.compute.backend_name().to_string(),
            device: self.compute.device_name(),
            quant: "q8_0".to_string(),
            max_len: self.compute.max_len(),
            memory_bytes: self.compute.memory_bytes(),
            loaded_adapters: self.adapters.list().into_iter().map(|(n, _, _)| n).collect(),
        };
        serde_wasm_bindgen::to_value(&dto).map_err(to_js_err)
    }

    /// Run calibrated System-1 inference on `(stateJson, questionsJson)` with optional Multi-LoRA
    /// `adapterName`, optional `minConfidence` abstention threshold, and optional `lang` code for
    /// per-language temperature calibration (`lang_temperatures`).
    #[wasm_bindgen]
    pub async fn predict(
        &self,
        state_json: &str,
        questions_json: &str,
        adapter_name: Option<String>,
        min_confidence: Option<f64>,
        lang: Option<String>,
    ) -> Result<JsValue, JsValue> {
        let out_val = self
            .predict_value_with_lang(
                state_json,
                questions_json,
                adapter_name.as_deref(),
                min_confidence,
                lang.as_deref(),
            )
            .await
            .map_err(to_js_err)?;
        let serializer = serde_wasm_bindgen::Serializer::json_compatible();
        out_val.serialize(&serializer).map_err(to_js_err)
    }
}

impl LayaBrowserEngine {
    pub async fn build_inner(
        weights_bytes: Vec<u8>,
        tokenizer_json: &str,
        config_json: &str,
        agent_config_json: &str,
        lora_bytes: Option<Vec<u8>>,
        default_lora_name: &str,
        prefer_web_gpu: bool,
    ) -> laya_core::Result<Self> {
        Self::build_inner_with_lora_config(
            weights_bytes,
            tokenizer_json,
            config_json,
            agent_config_json,
            lora_bytes,
            None,
            default_lora_name,
            prefer_web_gpu,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn build_inner_with_lora_config(
        weights_bytes: Vec<u8>,
        tokenizer_json: &str,
        config_json: &str,
        agent_config_json: &str,
        lora_bytes: Option<Vec<u8>>,
        lora_config_json: Option<&str>,
        default_lora_name: &str,
        prefer_web_gpu: bool,
    ) -> laya_core::Result<Self> {
        let tokenizer = Arc::new(HfTokenizer::from_bytes(tokenizer_json.as_bytes(), None)?);
        let archive = SafeTensorsArchive::from_bytes(weights_bytes)?;
        let cfg = Arc::new(resolve_or_infer_config(
            &archive,
            config_json,
            agent_config_json,
        )?);
        let weights =
            LayaModelWeights::from_archive(archive, &cfg.encoder, cfg.agent.head_layers)?;

        let compute = if prefer_web_gpu {
            match WgpuBackend::load_async(&cfg, &weights, QuantFormat::Q8_0).await {
                Ok(wgpu) => BrowserCompute::WebGpu(wgpu),
                Err(_) => BrowserCompute::CpuFallback(WasmCpuFallbackBackend::load(&cfg, &weights)?),
            }
        } else {
            BrowserCompute::CpuFallback(WasmCpuFallbackBackend::load(&cfg, &weights)?)
        };

        let adapters = AdapterRegistry::new();
        let has_lora = lora_bytes.as_ref().is_some_and(|b| !b.is_empty());
        let has_lora_cfg = lora_config_json.is_some_and(|s| !s.trim().is_empty());
        if has_lora || has_lora_cfg {
            let clean_default = {
                let t = default_lora_name.trim();
                if t.is_empty() { "default" } else { t }
            };
            let ad = parse_lora_adapter(clean_default, lora_bytes, lora_config_json, 1)?;
            adapters.upsert(clean_default, Arc::new(ad));
        }

        Ok(Self {
            config: cfg,
            tokenizer,
            compute,
            adapters,
            adapter_seq: AtomicU64::new(2),
            head_cache: QuestionHeadCache::new(512),
        })
    }

    pub fn load_lora_bytes_inner(
        &self,
        name: &str,
        lora_bytes: Option<Vec<u8>>,
        config_json: Option<&str>,
    ) -> laya_core::Result<()> {
        let ver = self.adapter_seq.fetch_add(1, Ordering::Relaxed);
        let ad = parse_lora_adapter(name, lora_bytes, config_json, ver)?;
        self.adapters.upsert(name.trim(), Arc::new(ad));
        Ok(())
    }

    pub async fn predict_value(
        &self,
        state_json: &str,
        questions_json: &str,
        adapter_name: Option<&str>,
        min_confidence: Option<f64>,
    ) -> laya_core::Result<Value> {
        self.predict_value_with_lang(state_json, questions_json, adapter_name, min_confidence, None)
            .await
    }

    pub async fn predict_value_with_lang(
        &self,
        state_json: &str,
        questions_json: &str,
        adapter_name: Option<&str>,
        min_confidence: Option<f64>,
        lang: Option<&str>,
    ) -> laya_core::Result<Value> {
        let state_val: Value = serde_json::from_str(state_json)
            .unwrap_or_else(|_| Value::String(state_json.to_string()));
        let q_val: Value = serde_json::from_str(questions_json)?;
        let qset = QuestionSet::from_json(&q_val)?;

        let adapter_arc = match adapter_name.map(str::trim).filter(|s| !s.is_empty()) {
            None => None,
            Some(name) => {
                let found = self.adapters.get(name).or_else(|| {
                    split_model_and_adapter(name)
                        .1
                        .and_then(|short| self.adapters.get(short))
                });
                Some(found.ok_or_else(|| {
                    LayaError::Adapter(format!("LoRA adapter '{name}' is not loaded in browser"))
                })?)
            }
        };
        let adapter_ref = adapter_arc.as_deref();
        let clean_lang = lang.map(str::trim).filter(|s| !s.is_empty());

        let max_len = self.config.agent.max_len.min(self.compute.max_len());
        let head_max_len = self.config.agent.head_max_len.min(max_len);

        let mut heads = Vec::with_capacity(qset.items.len());
        for (qid, q) in &qset.items {
            let key = format!(
                "{head_max_len}:{qid}:{}",
                serde_json::to_string(&q_val.get(qid)).unwrap_or_default()
            );
            let head = self
                .head_cache
                .get_or_build(&key, || SequenceBuilder::build_head(&*self.tokenizer, q, head_max_len))?;
            heads.push((qid.as_str(), q, head));
        }

        let mask_tok = self.tokenizer.special().mask_token.as_str();
        let state_text = PythonJson::state(&state_val).replace(mask_tok, " ");
        let st_ids = self.tokenizer.encode(&state_text)?;
        let sep_id = self.tokenizer.special().sep_id;
        let pad_id = self.tokenizer.special().pad_id;
        let truncate_left = state_val.is_array();

        let mut sequences: Vec<BuiltSequence> = Vec::with_capacity(heads.len());
        for &(_, q, ref head) in &heads {
            sequences.push(SequenceBuilder::assemble_from_head(
                sep_id,
                head,
                &st_ids,
                q.question_type(),
                max_len,
                truncate_left,
            )?);
        }

        let collated = collate_sequences(&sequences, pad_id);
        let fwd_batch = ForwardBatch {
            input_ids: &collated.input_ids,
            lens: &collated.lens,
            marker_pos: &collated.marker_pos,
            marker_mask: &collated.marker_mask,
            qtype: &collated.qtype,
            batch_size: collated.batch_size,
            seq_len: collated.seq_len,
            num_markers: collated.num_markers,
            adapter: adapter_ref.filter(|a| !a.is_empty_weights()),
        };

        let fwd_out = self.compute.forward(&fwd_batch).await?;
        let num_k = collated.num_markers;
        let min_conf_spec = min_confidence.map(MinConfidenceSpec::Scalar);

        let mut answers_map = Map::with_capacity(heads.len());
        let mut input_tokens = 0u32;
        let mut max_dropped = 0usize;
        let mut state_tokens = 0usize;
        let mut truncated_qids: Vec<String> = Vec::new();
        let mut low_conf_qids: Vec<String> = Vec::new();

        for (q_idx, &(qid, q, _)) in heads.iter().enumerate() {
            let seq = &sequences[q_idx];
            input_tokens += seq.ids.len() as u32;
            state_tokens = seq.state_tokens;
            if seq.state_tokens_dropped > 0 {
                max_dropped = max_dropped.max(seq.state_tokens_dropped);
                truncated_qids.push(qid.to_string());
            }

            let lg_row = &fwd_out.logits[q_idx * num_k..(q_idx + 1) * num_k];
            let act_prob = fwd_out.act_probs[q_idx * 2];
            let temp = effective_temp(
                &self.config.agent,
                adapter_ref,
                q.question_type(),
                q.option_count(),
                clean_lang,
            );
            let ans = decode_question_answer(
                q,
                lg_row,
                act_prob,
                temp,
                min_conf_spec.as_ref(),
                false,
            );
            if ans.get("low_confidence").and_then(Value::as_bool) == Some(true) {
                low_conf_qids.push(qid.to_string());
            }
            answers_map.insert(qid.to_string(), ans);
        }

        let mut root = Map::new();
        root.insert(
            "model".into(),
            Value::String(self.config.agent.model_name.clone()),
        );
        root.insert("answers".into(), Value::Object(answers_map));
        if let Some(mc) = min_confidence {
            root.insert("abstention".into(), json!(!low_conf_qids.is_empty()));
            root.insert("abstention_threshold".into(), json!(mc));
            root.insert("low_confidence".into(), json!(low_conf_qids));
        }
        root.insert(
            "usage".into(),
            json!({
                "input_tokens": input_tokens,
                "output_tokens": 0,
                "state_tokens": state_tokens,
                "state_tokens_dropped": max_dropped,
                "truncated": max_dropped > 0,
                "truncated_questions": truncated_qids,
            }),
        );
        Ok(Value::Object(root))
    }
}

fn effective_temp(
    agent_cfg: &AgentConfig,
    adapter: Option<&LoraAdapter>,
    qtype: QuestionType,
    option_count: usize,
    lang: Option<&str>,
) -> f64 {
    if let Some(ad) = adapter
        && let Some(t) = ad.resolve_temperature(qtype, option_count, lang)
    {
        return t;
    }
    agent_cfg.resolve_temperature(qtype, option_count, lang)
}

#[cfg(test)]
mod tests {
    use super::*;
    use laya_core::{ModelRunner, PredictOptions, RawTensorWrite, TensorDtype, write_safetensors_bytes};
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

    fn block_on_ready<F: Future>(fut: F) -> F::Output {
        fn noop_clone(_: *const ()) -> RawWaker {
            RawWaker::new(std::ptr::null(), &VTABLE)
        }
        fn noop(_: *const ()) {}
        static VTABLE: RawWakerVTable = RawWakerVTable::new(noop_clone, noop, noop, noop);

        let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) };
        let mut cx = Context::from_waker(&waker);
        let mut pinned = Box::pin(fut);
        match Pin::as_mut(&mut pinned).poll(&mut cx) {
            Poll::Ready(val) => val,
            Poll::Pending => panic!("unexpected pending future in synchronous CPU test"),
        }
    }

    fn build_synthetic_checkpoint_bytes() -> (usize, usize, usize, usize, Vec<u8>) {
        let vocab = 128usize;
        let d = 64usize;
        let layers = 3usize;
        let inter = 128usize;
        let head_layers = 2usize;

        let mut named: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut seed = 987654321u64;
        let mut gen_vec = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let u = ((seed >> 33) as f32) / ((1u64 << 31) as f32) - 0.5;
                    u * scale
                })
                .collect()
        };

        named.push((
            "encoder.embeddings.tok_embeddings.weight".into(),
            vec![vocab, d],
            gen_vec(vocab * d, 0.2),
        ));
        named.push(("encoder.embeddings.norm.weight".into(), vec![d], vec![1.0; d]));
        for i in 0..layers {
            if i > 0 {
                named.push((format!("encoder.layers.{i}.attn_norm.weight"), vec![d], vec![1.0; d]));
            }
            named.push((
                format!("encoder.layers.{i}.attn.Wqkv.weight"),
                vec![3 * d, d],
                gen_vec(3 * d * d, 0.12),
            ));
            named.push((
                format!("encoder.layers.{i}.attn.Wo.weight"),
                vec![d, d],
                gen_vec(d * d, 0.12),
            ));
            named.push((format!("encoder.layers.{i}.mlp_norm.weight"), vec![d], vec![1.0; d]));
            named.push((
                format!("encoder.layers.{i}.mlp.Wi.weight"),
                vec![2 * inter, d],
                gen_vec(2 * inter * d, 0.12),
            ));
            named.push((
                format!("encoder.layers.{i}.mlp.Wo.weight"),
                vec![d, inter],
                gen_vec(d * inter, 0.12),
            ));
        }
        named.push(("encoder.final_norm.weight".into(), vec![d], vec![1.0; d]));
        named.push(("type_emb.weight".into(), vec![3, d], gen_vec(3 * d, 0.1)));
        for j in 0..head_layers {
            let p = format!("head.layers.{j}");
            named.push((format!("{p}.norm1.weight"), vec![d], vec![1.0; d]));
            named.push((format!("{p}.norm1.bias"), vec![d], gen_vec(d, 0.02)));
            named.push((format!("{p}.self_attn.in_proj_weight"), vec![3 * d, d], gen_vec(3 * d * d, 0.12)));
            named.push((format!("{p}.self_attn.in_proj_bias"), vec![3 * d], gen_vec(3 * d, 0.02)));
            named.push((format!("{p}.self_attn.out_proj.weight"), vec![d, d], gen_vec(d * d, 0.12)));
            named.push((format!("{p}.self_attn.out_proj.bias"), vec![d], gen_vec(d, 0.02)));
            named.push((format!("{p}.norm2.weight"), vec![d], vec![1.0; d]));
            named.push((format!("{p}.norm2.bias"), vec![d], gen_vec(d, 0.02)));
            named.push((format!("{p}.linear1.weight"), vec![4 * d, d], gen_vec(4 * d * d, 0.12)));
            named.push((format!("{p}.linear1.bias"), vec![4 * d], gen_vec(4 * d, 0.02)));
            named.push((format!("{p}.linear2.weight"), vec![d, 4 * d], gen_vec(d * 4 * d, 0.12)));
            named.push((format!("{p}.linear2.bias"), vec![d], gen_vec(d, 0.02)));
        }
        named.push(("scorer.0.weight".into(), vec![d], vec![1.0; d]));
        named.push(("scorer.0.bias".into(), vec![d], gen_vec(d, 0.02)));
        named.push(("scorer.1.weight".into(), vec![d, d], gen_vec(d * d, 0.15)));
        named.push(("scorer.1.bias".into(), vec![d], gen_vec(d, 0.02)));
        named.push(("scorer.3.weight".into(), vec![1, d], gen_vec(d, 0.25)));
        named.push(("scorer.3.bias".into(), vec![1], vec![0.05]));
        named.push(("act_head.0.weight".into(), vec![32, d + 4], gen_vec(32 * (d + 4), 0.15)));
        named.push(("act_head.0.bias".into(), vec![32], gen_vec(32, 0.02)));
        named.push(("act_head.2.weight".into(), vec![2, 32], gen_vec(64, 0.2)));
        named.push(("act_head.2.bias".into(), vec![2], vec![0.1, -0.1]));

        let writes: Vec<RawTensorWrite<'_>> = named
            .iter()
            .map(|(n, sh, vals)| RawTensorWrite {
                name: n.clone(),
                dtype: TensorDtype::F32,
                shape: sh.clone(),
                data: unsafe {
                    std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4)
                },
            })
            .collect();
        let st_bytes = write_safetensors_bytes(&writes, None).unwrap();
        (vocab, d, layers, head_layers, st_bytes)
    }

    fn build_synthetic_tokenizer_json(vocab_size: usize) -> String {
        let mut vocab = Map::new();
        let specials = ["[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]"];
        for (i, tok) in specials.iter().enumerate() {
            vocab.insert((*tok).to_string(), json!(i));
        }
        let words = [
            "hello", "world", "xin", "chào", "pick", "one", "option", "alpha", "beta", "gamma",
            "delta", "score", "risk", "safe", "warn", "danger", "true", "false", "choice", "noul",
        ];
        for (idx, w) in words.iter().enumerate() {
            vocab.insert((*w).to_string(), json!(5 + idx));
        }
        for id in (5 + words.len())..vocab_size {
            vocab.insert(format!("tok_{id}"), json!(id));
        }
        let added_tokens: Vec<Value> = specials
            .iter()
            .enumerate()
            .map(|(id, content)| {
                json!({
                    "id": id,
                    "content": content,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                })
            })
            .collect();

        serde_json::to_string(&json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": { "type": "Lowercase" },
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "[UNK]"
            }
        }))
        .unwrap()
    }

    fn assert_answers_match_core(wasm_out: &Value, core_out: &Value) {
        let w_ans = wasm_out["answers"].as_object().unwrap();
        let c_ans = core_out["answers"].as_object().unwrap();
        assert_eq!(w_ans.len(), c_ans.len());
        for (qid, w_q) in w_ans {
            let c_q = &c_ans[qid];
            assert_eq!(w_q["type"], c_q["type"], "type mismatch on {qid}");
            if let Some(w_probs) = w_q.get("probabilities").and_then(Value::as_object) {
                let c_probs = c_q["probabilities"].as_object().unwrap();
                for (opt_k, w_p) in w_probs {
                    let diff = (w_p.as_f64().unwrap() - c_probs[opt_k].as_f64().unwrap()).abs();
                    assert!(
                        diff < 1e-5,
                        "probability mismatch on {qid}.{opt_k}: wasm={w_p} vs core={} (diff={diff})",
                        c_probs[opt_k]
                    );
                }
            }
            for scalar_key in ["score", "noul", "confidence", "answer_confidence", "x_jev_confidence"] {
                if let Some(wv) = w_q.get(scalar_key).and_then(Value::as_f64) {
                    let cv = c_q[scalar_key].as_f64().unwrap();
                    let diff = (wv - cv).abs();
                    assert!(
                        diff < 1e-5,
                        "{scalar_key} mismatch on {qid}: wasm={wv} vs core={cv} (diff={diff})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_wgpu_matches_cpu_fallback_and_config_inference() {
        let (vocab, d, layers, head_layers, st_bytes) = build_synthetic_checkpoint_bytes();
        let archive = SafeTensorsArchive::from_bytes(st_bytes).unwrap();

        // Test zero-config inference from SafeTensors shapes
        let cfg = resolve_or_infer_config(&archive, "", "").unwrap();
        assert_eq!(cfg.encoder.vocab_size, vocab);
        assert_eq!(cfg.encoder.hidden_size, d);
        assert_eq!(cfg.encoder.num_hidden_layers, layers);
        assert_eq!(cfg.agent.head_layers, head_layers);

        let weights = LayaModelWeights::from_archive(archive, &cfg.encoder, head_layers).unwrap();
        let cpu = WasmCpuFallbackBackend::load(&cfg, &weights).unwrap();

        let adapters = laya_wgpu::probe_wgpu_adapters();
        if adapters.is_empty() {
            return;
        }
        let allow_sw = adapters.iter().all(|a| a.is_software);
        let wgpu =
            match WgpuBackend::load_with_options(&cfg, &weights, QuantFormat::Q8_0, None, allow_sw) {
                Ok(b) => b,
                Err(LayaError::Backend(msg)) if msg.contains("is unsupported") => {
                    eprintln!("skip: {msg}");
                    return;
                }
                Err(e) => panic!("{e}"),
            };

        let ids: Vec<i32> = (0..(2 * 20)).map(|i| (i % 100) + 1).collect();
        let lens = [20i32, 15];
        let marker_pos = [3i32, 8, 12, 2, 7, 0];
        let marker_mask = [1u8, 1, 1, 1, 1, 0];
        let qtype = [0i32, 2];

        let lora_bytes = LoraAdapter::build_synthetic_safetensors(d, layers, 4, 8.0, 2.0).unwrap();
        let lora = LoraAdapter::from_bytes("parity-lora", lora_bytes, None, 1).unwrap();

        for ad in [None, Some(&lora)] {
            let batch = ForwardBatch {
                input_ids: &ids,
                lens: &lens,
                marker_pos: &marker_pos,
                marker_mask: &marker_mask,
                qtype: &qtype,
                batch_size: 2,
                seq_len: 20,
                num_markers: 3,
                adapter: ad,
            };
            let out_cpu = cpu.forward(&batch).unwrap();
            let out_gpu = wgpu.forward(&batch).unwrap();
            let max_diff = out_cpu
                .logits
                .iter()
                .zip(&out_gpu.logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!(
                "CPU Q8_0 vs WebGPU Q8_0 (lora={}) max |d_logit| = {max_diff:.6}",
                ad.is_some()
            );
            assert!(
                max_diff < 1e-3,
                "WebGPU Q8_0 diverged from CPU Q8_0 reference: {max_diff}"
            );
        }
    }

    #[test]
    fn test_load_lora_from_bytes_with_config_json_matches_laya_core() {
        let (vocab, d, layers, head_layers, st_bytes) = build_synthetic_checkpoint_bytes();
        let tok_json = build_synthetic_tokenizer_json(vocab);

        let eng = block_on_ready(LayaBrowserEngine::build_inner(
            st_bytes.clone(),
            &tok_json,
            "",
            "",
            None,
            "default",
            false,
        ))
        .unwrap();

        let archive = SafeTensorsArchive::from_bytes(st_bytes).unwrap();
        let cfg = Arc::new(resolve_or_infer_config(&archive, "", "").unwrap());
        let weights = LayaModelWeights::from_archive(archive, &cfg.encoder, head_layers).unwrap();
        let cpu_backend = Arc::new(WasmCpuFallbackBackend::load(&cfg, &weights).unwrap());
        let tok = Arc::new(HfTokenizer::from_bytes(tok_json.as_bytes(), None).unwrap());
        let core_runner = ModelRunner::new("test-wasm-parity", cfg, tok, cpu_backend, 64);

        let lora_bytes = LoraAdapter::build_synthetic_safetensors(d, layers, 4, 8.0, 4.0).unwrap();
        let cfg_json = serde_json::to_string(&json!({
            "r": 4,
            "lora_alpha": 16.0,
            "base_model_name_or_path": "multilingual",
            "temperature": [1.85, 1.45, 0.75],
            "temperature_by_options": {
                "choice:3-5": 2.65
            },
            "lang_temperatures": {
                "vi": {
                    "temperature": [0.60, 0.85, 0.55],
                    "temperature_by_options": {
                        "choice:2": 0.50
                    }
                }
            }
        }))
        .unwrap();

        // 2-arg backwards-compatible load (no configJson) + 3-arg load with configJson
        eng.load_lora_from_bytes("raw-lora", Some(lora_bytes.clone()), None)
            .unwrap();
        eng.load_lora_from_bytes("vi-lora", Some(lora_bytes.clone()), Some(cfg_json.clone()))
            .unwrap();

        let core_raw_ad = LoraAdapter::from_bytes("raw-lora", lora_bytes.clone(), None, 1).unwrap();
        let core_vi_ad =
            LoraAdapter::from_bytes("vi-lora", lora_bytes, Some(cfg_json.as_bytes()), 2).unwrap();

        let state = json!("xin chào world alpha risk");
        let state_str = serde_json::to_string(&state).unwrap();
        let questions = json!({
            "c2": {
                "type": "choice",
                "instructions": "Pick one option",
                "criteria": { "alpha": "first", "beta": "second" }
            },
            "c4": {
                "type": "choice",
                "instructions": "Pick among four",
                "criteria": { "alpha": "a", "beta": "b", "gamma": "c", "delta": "d" }
            },
            "sc": {
                "type": "score",
                "instructions": "Score risk",
                "criteria": ["safe", "warn", "danger"]
            },
            "nl": {
                "type": "noul",
                "instructions": "Is risk true"
            }
        });
        let questions_str = serde_json::to_string(&questions).unwrap();

        // 1. Base model parity
        let w_base = block_on_ready(eng.predict_value_with_lang(
            &state_str,
            &questions_str,
            None,
            None,
            None,
        ))
        .unwrap();
        let c_base = core_runner
            .predict_single(&state, &questions, None, &PredictOptions::default())
            .unwrap();
        assert_answers_match_core(&w_base, &c_base);

        // 2. 2-arg raw LoRA vs 3-arg calibrated LoRA (`lang = None`, `lang = "vi-VN"`, `lang = "fr"`)
        let w_raw = block_on_ready(eng.predict_value_with_lang(
            &state_str,
            &questions_str,
            Some("raw-lora"),
            None,
            None,
        ))
        .unwrap();
        let c_raw = core_runner
            .predict_single(
                &state,
                &questions,
                Some(&core_raw_ad),
                &PredictOptions::default(),
            )
            .unwrap();
        assert_answers_match_core(&w_raw, &c_raw);

        for lang_opt in [None, Some("vi"), Some("vi-VN"), Some("fr")] {
            let w_cal = block_on_ready(eng.predict_value_with_lang(
                &state_str,
                &questions_str,
                Some("vi-lora"),
                None,
                lang_opt,
            ))
            .unwrap();
            let c_cal = core_runner
                .predict_single(
                    &state,
                    &questions,
                    Some(&core_vi_ad),
                    &PredictOptions {
                        lang: lang_opt.map(str::to_string),
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_answers_match_core(&w_cal, &c_cal);
        }

        // Verify `multilingual:vi-lora` colon syntax also resolves identically!
        let w_colon = block_on_ready(eng.predict_value_with_lang(
            &state_str,
            &questions_str,
            Some("multilingual:vi-lora"),
            None,
            Some("vi"),
        ))
        .unwrap();
        let w_short = block_on_ready(eng.predict_value_with_lang(
            &state_str,
            &questions_str,
            Some("vi-lora"),
            None,
            Some("vi"),
        ))
        .unwrap();
        assert_answers_match_core(&w_colon, &w_short);

        // Verify `lang="vi"` (`T=0.50` on choice:2) sharpens vs `lang="fr"` (`T=1.85` on choice:2)
        let w_fr = block_on_ready(eng.predict_value_with_lang(
            &state_str,
            &questions_str,
            Some("vi-lora"),
            None,
            Some("fr"),
        ))
        .unwrap();
        let max_vi = w_short["answers"]["c2"]["answer_confidence"]
            .as_f64()
            .unwrap();
        let max_fr = w_fr["answers"]["c2"]["answer_confidence"].as_f64().unwrap();
        assert!(
            max_vi >= max_fr,
            "Vietnamese T=0.50 should be at least as sharp as fallback T=1.85 ({max_vi} vs {max_fr})"
        );
    }

    #[test]
    fn test_calibration_only_adapter_empty_weights_and_init_options() {
        let (vocab, _d, _layers, head_layers, st_bytes) = build_synthetic_checkpoint_bytes();
        let tok_json = build_synthetic_tokenizer_json(vocab);

        let archive = SafeTensorsArchive::from_bytes(st_bytes.clone()).unwrap();
        let cfg = Arc::new(resolve_or_infer_config(&archive, "", "").unwrap());
        let weights = LayaModelWeights::from_archive(archive, &cfg.encoder, head_layers).unwrap();
        let cpu_backend = Arc::new(WasmCpuFallbackBackend::load(&cfg, &weights).unwrap());
        let tok = Arc::new(HfTokenizer::from_bytes(tok_json.as_bytes(), None).unwrap());
        let core_runner = ModelRunner::new("test-cal-only", cfg, tok, cpu_backend, 32);

        let cal_cfg = "\u{feff}{\"base_model_name_or_path\":\"multilingual\",\"temperature\":[4.5,2.5,1.5],\"temperature_by_options\":{\"choice:3-5\":3.5},\"lang_temperatures\":{\"vi\":{\"temperature\":[0.5,0.6,0.5]}}}";
        let core_cal = LoraAdapter::from_config_bytes(
            "cal",
            cal_cfg.trim_start_matches('\u{feff}').as_bytes(),
            1,
        )
        .unwrap();
        assert!(core_cal.is_empty_weights());

        // 1. Test `build_inner_with_lora_config` with `lora_bytes = None` + `lora_config_json = Some(...)`
        //    (matches `InitOptions { loraUrl: None, loraConfigUrl: Some(...) }` & `loadFromBytes`)
        let eng = block_on_ready(LayaBrowserEngine::build_inner_with_lora_config(
            st_bytes,
            &tok_json,
            "",
            "",
            None,
            Some(cal_cfg),
            "default-cal",
            false,
        ))
        .unwrap();

        // 2. Test `loadLoraFromBytes` with empty `Vec::new()` (`new Uint8Array(0)`), `None`, and raw `.json` bytes!
        eng.load_lora_from_bytes("cal-empty", Some(Vec::new()), Some(cal_cfg.to_string()))
            .unwrap();
        eng.load_lora_from_bytes("cal-none", None, Some(cal_cfg.to_string()))
            .unwrap();
        eng.load_lora_from_bytes("cal-raw-json", Some(cal_cfg.as_bytes().to_vec()), None)
            .unwrap();
        assert!(eng.load_lora_bytes_inner("bad-empty", Some(Vec::new()), None).is_err());

        for name in ["default-cal", "cal-empty", "cal-none", "cal-raw-json"] {
            let loaded = eng.adapters.get(name).expect("calibration adapter loaded");
            assert!(loaded.is_empty_weights());
            assert_eq!(loaded.rank, 0);
            assert_eq!(loaded.memory_bytes(), 0);
        }

        let state = json!("hello world pick alpha");
        let state_str = serde_json::to_string(&state).unwrap();
        let questions = json!({
            "q": {
                "type": "choice",
                "instructions": "Pick one",
                "criteria": { "alpha": "option alpha", "beta": "option beta" }
            }
        });
        let questions_str = serde_json::to_string(&questions).unwrap();

        let w_base = block_on_ready(eng.predict_value_with_lang(
            &state_str,
            &questions_str,
            None,
            None,
            None,
        ))
        .unwrap();
        let w_soft = block_on_ready(eng.predict_value_with_lang(
            &state_str,
            &questions_str,
            Some("cal-empty"),
            None,
            None,
        ))
        .unwrap();
        let w_sharp_vi = block_on_ready(eng.predict_value_with_lang(
            &state_str,
            &questions_str,
            Some("cal-empty"),
            None,
            Some("vi"),
        ))
        .unwrap();

        let c_soft = core_runner
            .predict_single(
                &state,
                &questions,
                Some(&core_cal),
                &PredictOptions::default(),
            )
            .unwrap();
        let c_sharp_vi = core_runner
            .predict_single(
                &state,
                &questions,
                Some(&core_cal),
                &PredictOptions {
                    lang: Some("vi".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_answers_match_core(&w_soft, &c_soft);
        assert_answers_match_core(&w_sharp_vi, &c_sharp_vi);

        let conf_base = w_base["answers"]["q"]["answer_confidence"].as_f64().unwrap();
        let conf_soft = w_soft["answers"]["q"]["answer_confidence"].as_f64().unwrap();
        let conf_vi = w_sharp_vi["answers"]["q"]["answer_confidence"]
            .as_f64()
            .unwrap();
        // Verify logits are non-identical so T=4.5 softens and T=0.5 sharpens relative to T=1.0!
        if (conf_base - 0.5).abs() > 1e-3 {
            assert!(
                conf_soft < conf_base,
                "T=4.5 calibration-only adapter must soften top probability ({conf_soft} < {conf_base})"
            );
            assert!(
                conf_vi > conf_base,
                "lang='vi' T=0.5 calibration-only adapter must sharpen top probability ({conf_vi} > {conf_base})"
            );
        }

        // 3. Verify `InitOptions` deserializes both (a) loraUrl + loraConfigUrl and (b) loraConfigUrl alone
        let opts_both: InitOptions = serde_json::from_value(json!({
            "modelUrl": "/sdk/models/multilingual/model.q8_0.layaq",
            "tokenizerUrl": "/sdk/models/multilingual/tokenizer/tokenizer.json",
            "loraUrl": "/sdk/loras/vi.safetensors",
            "loraConfigUrl": "/sdk/loras/vi.adapter_config.json",
            "loraName": "vi"
        }))
        .unwrap();
        assert_eq!(opts_both.lora_url.as_deref(), Some("/sdk/loras/vi.safetensors"));
        assert_eq!(
            opts_both.lora_config_url.as_deref(),
            Some("/sdk/loras/vi.adapter_config.json")
        );
        assert!(opts_both.prefer_web_gpu);

        let opts_cal_only: InitOptions = serde_json::from_value(json!({
            "modelUrl": "/sdk/models/multilingual/model.q8_0.layaq",
            "tokenizerUrl": "/sdk/models/multilingual/tokenizer/tokenizer.json",
            "loraConfigUrl": "/sdk/loras/vi-cal.adapter_config.json"
        }))
        .unwrap();
        assert!(opts_cal_only.lora_url.is_none());
        assert_eq!(
            opts_cal_only.lora_config_url.as_deref(),
            Some("/sdk/loras/vi-cal.adapter_config.json")
        );
    }
}
