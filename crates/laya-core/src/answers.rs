//! Calibrated `choice` / `score` / `noul` answer decoding, `x_jev_confidence`, `min_confidence`
//! abstention gating, `LAYA_JEV_STRICT` wire projection, and high-level `ModelRunner` on top of
//! any `LayaBackend`.

use crate::backend::{ForwardBatch, ForwardOutput, LayaBackend};
use crate::config::{AgentConfig, CheckpointConfig, temp_bucket};
use crate::error::{LayaError, Result};
use crate::lang::RouteDecision;
use crate::lora::LoraAdapter;
use crate::sequence::{
    BuiltSequence, PythonJson, Question, QuestionHeadCache, QuestionSet, QuestionType,
    SequenceBuilder, collate_sequences,
};
use crate::tokenizer::LayaTokenizer;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::sync::Arc;

#[inline]
pub fn round4(x: f64) -> f64 {
    if !x.is_finite() {
        0.0
    } else {
        (x * 10000.0).round_ties_even() / 10000.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MinConfidenceSpec {
    Scalar(f64),
    Buckets(HashMap<String, f64>),
}

impl MinConfidenceSpec {
    pub fn from_json(v: &Value) -> Result<Self> {
        match v {
            Value::Number(n) => {
                let f = n.as_f64().ok_or_else(|| {
                    LayaError::InvalidQuestion("min_confidence must be a finite float in [0.0, 1.0]".into())
                })?;
                if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                    return Err(LayaError::InvalidQuestion(format!(
                        "min_confidence must be a float in [0.0, 1.0], got {f}"
                    )));
                }
                Ok(Self::Scalar(f))
            }
            Value::Object(map) => {
                if map.is_empty() {
                    return Err(LayaError::InvalidQuestion(
                        "a min_confidence map must be a non-empty dict of bucket -> float".into(),
                    ));
                }
                let mut out = HashMap::with_capacity(map.len());
                for (k, val) in map {
                    if !is_valid_bucket_key(k) {
                        return Err(LayaError::InvalidQuestion(format!(
                            "min_confidence map keys must be a bucket like 'choice:3-5' or 'default', got '{k}'"
                        )));
                    }
                    let f = val.as_f64().ok_or_else(|| {
                        LayaError::InvalidQuestion("min_confidence bucket value must be a float".into())
                    })?;
                    if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                        return Err(LayaError::InvalidQuestion(format!(
                            "min_confidence must be a float in [0.0, 1.0], got {f}"
                        )));
                    }
                    out.insert(k.clone(), f);
                }
                Ok(Self::Buckets(out))
            }
            _ => Err(LayaError::InvalidQuestion(
                "min_confidence must be a float in [0.0, 1.0] or a bucket map".into(),
            )),
        }
    }

    pub fn threshold_for(&self, qtype: QuestionType, option_count: usize) -> f64 {
        match self {
            Self::Scalar(t) => *t,
            Self::Buckets(m) => {
                let b = temp_bucket(qtype, option_count);
                m.get(&b)
                    .or_else(|| m.get("default"))
                    .copied()
                    .unwrap_or(0.0)
            }
        }
    }
}

fn is_valid_bucket_key(key: &str) -> bool {
    if key == "default" {
        return true;
    }
    let Some((qt, sz)) = key.split_once(':') else {
        return false;
    };
    matches!(qt, "choice" | "score" | "noul") && matches!(sz, "2" | "3-5" | "6-10" | "11+")
}

/// Tempered softmax over the first `option_count` logits.
pub fn tempered_probabilities(logits: &[f32], option_count: usize, temperature: f64) -> Vec<f64> {
    let k = option_count.min(logits.len());
    if k == 0 {
        return Vec::new();
    }
    let temp = if temperature.is_finite() && temperature > 0.0 {
        temperature
    } else {
        1.0
    };
    let mut scaled: Vec<f64> = logits[..k].iter().map(|&z| (z as f64) / temp).collect();
    let max_z = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0f64;
    for v in &mut scaled {
        *v = (*v - max_z).exp();
        sum += *v;
    }
    if sum > 0.0 && sum.is_finite() {
        for v in &mut scaled {
            *v /= sum;
        }
    } else {
        let u = 1.0 / (k as f64);
        scaled.fill(u);
    }
    scaled
}

/// Normalized Shannon entropy confidence (`1 - H(p)/ln(k)` for `k >= 2`, `1.0` for `k == 1`).
pub fn entropy_confidence(probs: &[f64]) -> f64 {
    let k = probs.len();
    if k <= 1 {
        return 1.0;
    }
    let mut h = 0.0f64;
    for &p in probs {
        if p > 0.0 {
            h -= p * p.ln();
        }
    }
    (1.0 - h / (k as f64).ln()).clamp(0.0, 1.0)
}

/// TypeSafe Jev `x_jev_confidence` formula over rounded probabilities (`laya/confidence.py`).
pub fn jev_confidence(qtype: QuestionType, rounded_probs: &[f64]) -> Option<f64> {
    if qtype == QuestionType::Noul || rounded_probs.is_empty() {
        return None;
    }
    if rounded_probs.iter().any(|&p| !p.is_finite() || p < 0.0) {
        return None;
    }
    let n = rounded_probs.len();
    if n == 1 {
        return Some(1.0);
    }
    let total: f64 = rounded_probs.iter().sum();
    let p: Vec<f64> = if total > 0.0 {
        rounded_probs.iter().map(|&v| v / total).collect()
    } else {
        vec![1.0 / (n as f64); n]
    };
    match qtype {
        QuestionType::Choice => {
            let max_p = p.iter().copied().fold(0.0f64, f64::max);
            let inv_n = 1.0 / (n as f64);
            Some(round4(((max_p - inv_n) / (1.0 - inv_n)).clamp(0.0, 1.0)))
        }
        QuestionType::Score => {
            let mut mode = 0usize;
            for i in 1..n {
                if p[i] > p[mode] {
                    mode = i;
                }
            }
            let spread: f64 = p
                .iter()
                .enumerate()
                .map(|(i, &v)| v * ((i as isize - mode as isize).unsigned_abs() as f64))
                .sum();
            let center = ((n - 1) as f64) / 2.0;
            let uniform_spread: f64 = (0..n).map(|i| ((i as f64) - center).abs()).sum::<f64>()
                / (n as f64);
            if uniform_spread <= 0.0 {
                Some(1.0)
            } else {
                Some(round4((1.0 - spread / uniform_spread).max(0.0)))
            }
        }
        QuestionType::Noul => None,
    }
}

/// Decode one question's `(logits_row, act_prob)` into its wire-ready `/v1/systemone` JSON object.
pub fn decode_question_answer(
    question: &Question,
    logits_row: &[f32],
    act_prob: f32,
    temperature: f64,
    min_conf: Option<&MinConfidenceSpec>,
    jev_strict: bool,
) -> Value {
    let opt_count = question.option_count();
    let probs = tempered_probabilities(logits_row, opt_count, temperature);
    let rounded_probs: Vec<f64> = probs.iter().map(|&p| round4(p)).collect();
    let ans_conf = round4(probs.iter().copied().fold(0.0f64, f64::max).clamp(0.0, 1.0));
    let act_p = round4((act_prob as f64).clamp(0.0, 1.0));

    let mut out = Map::new();
    match question {
        Question::Choice { options, .. } => {
            let mut best_idx = 0usize;
            for i in 1..probs.len() {
                if probs[i] > probs[best_idx] {
                    best_idx = i;
                }
            }
            let conf = round4(entropy_confidence(&probs));
            let mut prob_map = Map::with_capacity(options.len());
            for ((label, _), &rp) in options.iter().zip(&rounded_probs) {
                prob_map.insert(label.clone(), json!(rp));
            }
            out.insert("type".into(), json!("choice"));
            out.insert("choice".into(), json!(options[best_idx].0));
            out.insert("confidence".into(), json!(conf));
            out.insert("probabilities".into(), Value::Object(prob_map));
            if !jev_strict {
                out.insert("answer_confidence".into(), json!(ans_conf));
                out.insert("action".into(), json!({ "act_probability": act_p }));
                if let Some(jc) = jev_confidence(QuestionType::Choice, &rounded_probs) {
                    out.insert("x_jev_confidence".into(), json!(jc));
                }
            }
        }
        Question::Score { levels, .. } => {
            let expected: f64 = probs
                .iter()
                .enumerate()
                .map(|(i, &p)| (i as f64) * p)
                .sum();
            let conf = round4(entropy_confidence(&probs));
            let mut prob_map = Map::with_capacity(levels.len());
            let mut legend_map = Map::with_capacity(levels.len());
            for (i, (lv, &rp)) in levels.iter().zip(&rounded_probs).enumerate() {
                let key = i.to_string();
                prob_map.insert(key.clone(), json!(rp));
                legend_map.insert(key, Value::String(PythonJson::criterion(lv)));
            }
            out.insert("type".into(), json!("score"));
            out.insert("score".into(), json!(round4(expected)));
            out.insert("confidence".into(), json!(conf));
            out.insert("probabilities".into(), Value::Object(prob_map));
            out.insert("legend".into(), Value::Object(legend_map));
            if !jev_strict {
                out.insert("answer_confidence".into(), json!(ans_conf));
                out.insert("action".into(), json!({ "act_probability": act_p }));
                if let Some(jc) = jev_confidence(QuestionType::Score, &rounded_probs) {
                    out.insert("x_jev_confidence".into(), json!(jc));
                }
            }
        }
        Question::Noul { .. } => {
            let p_true = probs.get(1).copied().unwrap_or(0.0);
            let conf = round4(p_true.max(1.0 - p_true));
            out.insert("type".into(), json!("noul"));
            out.insert("noul".into(), json!(round4(p_true)));
            if !jev_strict {
                out.insert("confidence".into(), json!(conf));
                out.insert("answer_confidence".into(), json!(ans_conf));
                out.insert("action".into(), json!({ "act_probability": act_p }));
            }
        }
    }

    if !jev_strict
        && let Some(gate) = min_conf
    {
        let thresh = round4(gate.threshold_for(question.question_type(), opt_count));
        let abstained = ans_conf < thresh;
        out.insert(
            "abstention".into(),
            json!(if abstained { "abstained" } else { "passed" }),
        );
        out.insert("abstention_threshold".into(), json!(thresh));
        if abstained {
            out.insert("low_confidence".into(), json!(true));
        }
    }

    Value::Object(out)
}

#[derive(Debug, Clone, Default)]
pub struct PredictOptions {
    pub max_len: Option<usize>,
    pub head_max_len: Option<usize>,
    pub lang: Option<String>,
    pub min_confidence: Option<MinConfidenceSpec>,
    pub jev_strict: bool,
    pub route: Option<RouteDecision>,
}

/// Complete single-checkpoint runner pairing `CheckpointConfig` + `LayaTokenizer` + `LayaBackend` +
/// bounded `QuestionHeadCache`.
pub struct ModelRunner {
    pub model_key: String,
    pub config: Arc<CheckpointConfig>,
    pub tokenizer: Arc<dyn LayaTokenizer>,
    pub backend: Arc<dyn LayaBackend>,
    pub head_cache: QuestionHeadCache,
}

impl ModelRunner {
    pub fn new(
        model_key: impl Into<String>,
        config: Arc<CheckpointConfig>,
        tokenizer: Arc<dyn LayaTokenizer>,
        backend: Arc<dyn LayaBackend>,
        question_cache_cap: usize,
    ) -> Self {
        Self {
            model_key: model_key.into(),
            config,
            tokenizer,
            backend,
            head_cache: QuestionHeadCache::new(question_cache_cap),
        }
    }

    pub fn predict_single(
        &self,
        state: &Value,
        questions_json: &Value,
        adapter: Option<&LoraAdapter>,
        opts: &PredictOptions,
    ) -> Result<Value> {
        let mut results = self.predict_states(
            std::slice::from_ref(state),
            questions_json,
            adapter,
            opts,
        )?;
        Ok(results.pop().unwrap_or(Value::Null))
    }

    /// Run `N` states sharing one `questions` object in a single batched `LayaBackend::forward`
    /// pass (reusing tokenized question heads across all `N` states!).
    pub fn predict_states(
        &self,
        states: &[Value],
        questions_json: &Value,
        adapter: Option<&LoraAdapter>,
        opts: &PredictOptions,
    ) -> Result<Vec<Value>> {
        if states.is_empty() {
            return Ok(Vec::new());
        }
        let fw = self.forward_states(states, questions_json, adapter, opts)?;
        let sequences = &fw.sequences;
        let heads: Vec<(&str, &Question)> =
            fw.qset.items.iter().map(|(qid, q)| (qid.as_str(), q)).collect();
        let q_count = heads.len();
        let num_k = fw.num_markers;
        let fwd_out = ForwardOutput {
            logits: fw.logits,
            act_probs: fw.act_probs,
        };

        // 4. Decode each state's answers + usage + routing report.
        let mut out_results = Vec::with_capacity(states.len());
        for s_idx in 0..states.len() {
            let mut answers_map = Map::with_capacity(q_count);
            let mut input_tokens = 0u32;
            let mut max_dropped = 0usize;
            let mut state_tokens = 0usize;
            let mut truncated_qids: Vec<String> = Vec::new();

            for (q_idx, &(qid, q)) in heads.iter().enumerate() {
                let row = s_idx * q_count + q_idx;
                let seq = &sequences[row];
                input_tokens += seq.ids.len() as u32;
                state_tokens = seq.state_tokens;
                if seq.state_tokens_dropped > 0 {
                    max_dropped = max_dropped.max(seq.state_tokens_dropped);
                    truncated_qids.push(qid.to_string());
                }

                let lg_row = &fwd_out.logits[row * num_k..(row + 1) * num_k];
                let act_prob = fwd_out.act_probs[row * 2];
                let temp = effective_temperature(
                    &self.config.agent,
                    adapter,
                    q.question_type(),
                    q.option_count(),
                    opts.lang.as_deref(),
                );
                let ans = decode_question_answer(
                    q,
                    lg_row,
                    act_prob,
                    temp,
                    opts.min_confidence.as_ref(),
                    opts.jev_strict,
                );
                answers_map.insert(qid.to_string(), ans);
            }

            let mut root = Map::new();
            root.insert(
                "model".into(),
                Value::String(self.config.agent.model_name.clone()),
            );
            root.insert("answers".into(), Value::Object(answers_map));
            if opts.jev_strict {
                root.insert(
                    "usage".into(),
                    json!({
                        "input_tokens": input_tokens,
                        "output_tokens": 0,
                    }),
                );
            } else {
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
                if let Some(ref rd) = opts.route {
                    let mut rmap = Map::new();
                    rmap.insert("model".into(), json!(rd.model));
                    rmap.insert("repo".into(), json!(rd.repo));
                    rmap.insert("reason".into(), json!(rd.reason));
                    if let Some(ref ad) = rd.adapter {
                        rmap.insert("adapter".into(), json!(ad));
                    }
                    root.insert("routing".into(), Value::Object(rmap));
                }
            }
            out_results.push(Value::Object(root));
        }

        Ok(out_results)
    }
}

impl ModelRunner {
    /// Builds the `states x questions` sequences exactly as [`ModelRunner::predict_states`] does
    /// and runs one forward pass, returning raw option logits before any temperature or decoding.
    ///
    /// Row `s * questions + q` of `sequences` (and of `logits`, `num_markers` wide) belongs to
    /// state `s` and the `q`-th question of `qset`. Calibration reads logits from here so it sees
    /// the same token budgets, truncation and LoRA deltas as serving.
    pub fn forward_states(
        &self,
        states: &[Value],
        questions_json: &Value,
        adapter: Option<&LoraAdapter>,
        opts: &PredictOptions,
    ) -> Result<StatesForward> {
        let qset = QuestionSet::from_json(questions_json)?;
        let max_len = opts
            .max_len
            .unwrap_or(self.config.agent.max_len)
            .min(self.backend.max_len());
        let head_max_len = opts
            .head_max_len
            .unwrap_or(self.config.agent.head_max_len)
            .min(max_len);

        // 1. Build or fetch cached question heads ONCE for the entire batch of states!
        let mut heads = Vec::with_capacity(qset.items.len());
        for (qid, q) in &qset.items {
            let cache_key = format!(
                "{}:{head_max_len}:{qid}:{}",
                self.model_key,
                serde_json::to_string(&questions_json.get(qid)).unwrap_or_default()
            );
            let head = self
                .head_cache
                .get_or_build(&cache_key, || SequenceBuilder::build_head(&*self.tokenizer, q, head_max_len))?;
            heads.push((q, head));
        }

        // 2. Batch-encode all state strings in parallel via `encode_batch`.
        let mask_tok = self.tokenizer.special().mask_token.as_str();
        let state_texts: Vec<String> = states
            .iter()
            .map(|st| PythonJson::state(st).replace(mask_tok, " "))
            .collect();
        let state_refs: Vec<&str> = state_texts.iter().map(String::as_str).collect();
        let encoded_states = self.tokenizer.encode_batch(&state_refs)?;

        // 3. Assemble `states.len() * qset.len()` sequences and collate into one `ForwardBatch`.
        let sep_id = self.tokenizer.special().sep_id;
        let pad_id = self.tokenizer.special().pad_id;
        let mut sequences: Vec<BuiltSequence> = Vec::with_capacity(states.len() * heads.len());
        for (st_val, st_ids) in states.iter().zip(&encoded_states) {
            let truncate_left = st_val.is_array();
            for (q, head) in &heads {
                sequences.push(SequenceBuilder::assemble_from_head(
                    sep_id,
                    head,
                    st_ids,
                    q.question_type(),
                    max_len,
                    truncate_left,
                )?);
            }
        }
        drop(heads);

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
            adapter: adapter.filter(|a| !a.is_empty_weights()),
        };
        let out = self.backend.forward(&fwd_batch)?;
        Ok(StatesForward {
            qset,
            sequences,
            logits: out.logits,
            act_probs: out.act_probs,
            num_markers: collated.num_markers,
        })
    }
}

/// Raw output of [`ModelRunner::forward_states`].
pub struct StatesForward {
    pub qset: QuestionSet,
    pub sequences: Vec<BuiltSequence>,
    /// `[sequences.len() * num_markers]` option logits; padded slots carry `-10000.0`.
    pub logits: Vec<f32>,
    /// `[sequences.len() * 2]` action probabilities.
    pub act_probs: Vec<f32>,
    pub num_markers: usize,
}

/// Temperature serving applies: the adapter's override (language, bucket, type) when it has one,
/// else the checkpoint config.
pub fn effective_temperature(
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
    use crate::backend::ForwardOutput;
    use crate::tokenizer::SpecialTokens;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct SpyBackend {
        saw_adapter: AtomicBool,
    }

    impl LayaBackend for SpyBackend {
        fn name(&self) -> &'static str {
            "spy"
        }
        fn device_info(&self) -> String {
            "spy".into()
        }
        fn max_len(&self) -> usize {
            128
        }
        fn memory_bytes(&self) -> u64 {
            0
        }
        fn forward(&self, batch: &ForwardBatch<'_>) -> Result<ForwardOutput> {
            self.saw_adapter
                .store(batch.adapter.is_some(), Ordering::SeqCst);
            let mut logits = vec![0.0f32; batch.batch_size * batch.num_markers];
            for r in 0..batch.batch_size {
                logits[r * batch.num_markers] = 2.0;
                if batch.num_markers > 1 {
                    logits[r * batch.num_markers + 1] = 0.0;
                }
            }
            let act_probs = vec![0.8f32; batch.batch_size * 2];
            Ok(ForwardOutput { logits, act_probs })
        }
    }

    struct DummyTok(SpecialTokens);
    impl LayaTokenizer for DummyTok {
        fn encode(&self, text: &str) -> Result<Vec<u32>> {
            Ok(text.bytes().take(16).map(|b| 5 + (b as u32 % 50)).collect())
        }
        fn special(&self) -> &SpecialTokens {
            &self.0
        }
    }

    #[test]
    fn test_calibration_only_adapter_skips_backend_delta_but_applies_temp() {
        let cfg = CheckpointConfig::from_json_bytes(
            br#"{"vocab_size":128,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":2,"intermediate_size":128}"#,
            br#"{"temperature":[1.0,1.0,1.0]}"#,
        )
        .unwrap();
        let spy = Arc::new(SpyBackend {
            saw_adapter: AtomicBool::new(true),
        });
        let tok = Arc::new(DummyTok(SpecialTokens {
            pad_id: 0,
            cls_id: 1,
            sep_id: 2,
            mask_id: 3,
            unk_id: 4,
            mask_token: "[MASK]".into(),
        }));
        let runner = ModelRunner::new("test", Arc::new(cfg), tok, spy.clone(), 16);

        let q = json!({
            "q": {
                "type": "choice",
                "instructions": "Pick one",
                "criteria": {"a": "opt a", "b": "opt b"}
            }
        });
        let base_res = runner
            .predict_single(&json!("hello"), &q, None, &PredictOptions::default())
            .unwrap();

        let cal_ad = LoraAdapter::from_config_bytes(
            "cal",
            br#"{"temperature":[4.0,1.0,1.0],"lang_temperatures":{"vi":{"temperature":[0.5,1.0,1.0]}}}"#,
            1,
        )
        .unwrap();
        assert!(cal_ad.is_empty_weights());

        let cal_res = runner
            .predict_single(
                &json!("hello"),
                &q,
                Some(&cal_ad),
                &PredictOptions::default(),
            )
            .unwrap();
        // Backend must NOT receive any LoRA delta (`saw_adapter == false` -> 0.00ms overhead!)
        assert!(!spy.saw_adapter.load(Ordering::SeqCst));

        let p_base = base_res["answers"]["q"]["probabilities"]["a"]
            .as_f64()
            .unwrap();
        let p_cal = cal_res["answers"]["q"]["probabilities"]["a"]
            .as_f64()
            .unwrap();
        assert!(
            p_cal < p_base,
            "higher T=4.0 must soften probability ({p_cal} < {p_base})"
        );

        let vi_opts = PredictOptions {
            lang: Some("vi".into()),
            ..Default::default()
        };
        let vi_res = runner
            .predict_single(&json!("xin chào"), &q, Some(&cal_ad), &vi_opts)
            .unwrap();
        let p_vi = vi_res["answers"]["q"]["probabilities"]["a"]
            .as_f64()
            .unwrap();
        assert!(
            p_vi > p_base,
            "Vietnamese T=0.5 must sharpen probability ({p_vi} > {p_base})"
        );
    }
}
