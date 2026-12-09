//! `laya-core`: Shared cross-platform foundation for `laya-native` (`x86_64`, `aarch64`, `wasm32`).
//!
//! Provides dynamic checkpoint configuration, zero-copy SafeTensors & `.layaq` (`Q8_0`, `Q4_0`,
//! `W8A16`) quantization, Multi-LoRA hot-reloadable registry (`ArcSwap`), pure-Rust `fancy-regex`
//! HuggingFace tokenization, Python-identical sequence building & collation, language routing,
//! calibrated answer decoding, hardware/SIMD discovery, and the locked `LayaBackend` trait.

pub mod answers;
pub mod backend;
pub mod calibration;
pub mod config;
pub mod error;
pub mod hardware;
pub mod lang;
pub mod lora;
pub mod sequence;
pub mod tokenizer;
pub mod weights;

pub use answers::{
    MinConfidenceSpec, ModelRunner, PredictOptions, StatesForward, decode_question_answer,
    effective_temperature, entropy_confidence, jev_confidence, round4, tempered_probabilities,
};
pub use backend::{ForwardBatch, ForwardOutput, LayaBackend, erf_f32, eval_post_head_f32, gelu_erf_f32};
pub use config::{
    AgentConfig, AttentionLayerType, CheckpointConfig, EncoderConfig, RopeTables, clamp_temperature,
    temp_bucket,
};
pub use error::{LayaError, Result};
pub use hardware::{
    CudaDeviceSummary, HardwareReport, SimdTier, detect_simd_tier, pin_current_thread_to_cpus,
    probe_hardware,
};
pub use lang::{LanguageDetection, RouteDecision, normalise_builtin_model, route_request};
pub use lora::{
    AdapterRegistry, LoraAdapter, LoraLayerDeltas, LoraLinearDelta, split_model_and_adapter,
};
pub use sequence::{
    BuiltSequence, CachedQuestionHead, CollatedBatch, PythonJson, Question, QuestionHeadCache,
    QuestionSet, QuestionType, SequenceBuilder, collate_sequences,
};
pub use tokenizer::{HfTokenizer, LayaTokenizer, SpecialTokens};
pub use weights::{
    ActHeadWeights, DecisionHeadLayerWeights, EmbeddingStore, EncoderLayerWeights,
    LayaModelWeights, LinearWeight, QuantFormat, QuantQ4_0, QuantQ8_0, QuantW8A16, RawTensorWrite,
    SafeTensorsArchive, ScorerWeights, TensorDtype, TensorInfo, export_layaq_bytes, quantize_q4_0,
    quantize_q8_0, quantize_w8a16, write_safetensors_bytes,
};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;
    use std::sync::Arc;

    #[test]
    fn test_quant_q8_q4_w8_and_layaq_roundtrip() {
        // Non-multiple-of-32 cols (like act_head.0.weight = 772 or 1028!)
        let rows = 8;
        let cols = 70;
        let orig: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.137).sin()) * 2.5)
            .collect();

        let q8 = quantize_q8_0(&orig, rows, cols);
        assert_eq!(q8.cols_padded, 96);
        assert_eq!(q8.qs_as_u32_le().len(), (rows * 96) / 4);
        let deq8 = q8.dequantize_f32();
        let max_err8 = orig
            .iter()
            .zip(&deq8)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err8 < 0.025, "Q8_0 max error too high: {max_err8}");

        let q4 = quantize_q4_0(&orig, rows, cols);
        let deq4 = q4.dequantize_f32();
        assert_eq!(deq4.len(), orig.len());

        let w8 = quantize_w8a16(&orig, rows, cols);
        let deqw8 = w8.dequantize_f32();
        let max_err_w8 = orig
            .iter()
            .zip(&deqw8)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_w8 < 0.025, "W8A16 max error too high: {max_err_w8}");

        // SafeTensors + `.layaq` pack export/reload roundtrip
        let bytes = write_safetensors_bytes(
            &[RawTensorWrite {
                name: "encoder.layers.0.attn.Wo.weight".into(),
                dtype: TensorDtype::F32,
                shape: vec![rows, cols],
                data: bytemuck::cast_slice(&orig),
            }],
            None,
        )
        .unwrap();
        let archive = SafeTensorsArchive::from_bytes(bytes).unwrap();
        let layaq_bytes = export_layaq_bytes(&archive, QuantFormat::Q8_0).unwrap();
        let layaq_arch = SafeTensorsArchive::from_bytes(layaq_bytes).unwrap();
        assert_eq!(layaq_arch.metadata().get("quant").map(String::as_str), Some("q8_0"));
        let lw = LinearWeight::from_archive(&layaq_arch, "encoder.layers.0.attn.Wo.weight").unwrap();
        assert_eq!(lw.shape(), (rows, cols));
        assert_eq!(lw.to_q8_0().unwrap().qs, q8.qs);
    }

    #[test]
    fn test_lora_adapter_and_arcswap_registry() {
        let st_bytes = LoraAdapter::build_synthetic_safetensors(64, 2, 4, 8.0, 1.0).unwrap();
        let adapter = Arc::new(LoraAdapter::from_bytes("vi-support", st_bytes, None, 1).unwrap());
        assert_eq!(adapter.rank, 4);
        assert_eq!(adapter.layers.len(), 2);

        let x = vec![0.5f32; 2 * 64];
        let mut y = vec![1.0f32; 2 * 192];
        let y_orig = y.clone();
        adapter.layers[0].wqkv.as_ref().unwrap().apply_f32(&x, &mut y, 2);
        assert_ne!(y, y_orig);

        let reg = AdapterRegistry::new();
        reg.upsert("multilingual:vi-support", Arc::clone(&adapter));
        assert!(reg.get("multilingual:vi-support").is_some());
        assert_eq!(
            split_model_and_adapter("multilingual:vi-support"),
            (Some("multilingual"), Some("vi-support"))
        );
    }

    #[test]
    fn test_config_routing_calibration_and_hardware() {
        let enc_json = json!({
            "vocab_size": 50368,
            "hidden_size": 1024,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "intermediate_size": 2624,
            "local_attention": 128,
            "rope_parameters": {
                "full_attention": {"rope_theta": 160000.0},
                "sliding_attention": {"rope_theta": 10000.0}
            }
        });
        let agent_json = json!({
            "head_layers": 2,
            "max_len": 512,
            "head_max_len": 192,
            "temperature": [1.5, 1.2, 2.0],
            "temperature_by_options": {"choice:11+": 0.10}
        });
        let cfg = CheckpointConfig::from_json_bytes(
            &serde_json::to_vec(&enc_json).unwrap(),
            &serde_json::to_vec(&agent_json).unwrap(),
        )
        .unwrap();
        assert_eq!(cfg.encoder.head_dim, 64);
        assert_eq!(cfg.encoder.sliding_window_radius(), 64);
        // Clamped from 0.10 -> 0.50!
        assert_eq!(
            cfg.agent.resolve_temperature(QuestionType::Choice, 12, None),
            0.5
        );
        let rope = cfg.encoder.precompute_rope_tables(64, true);
        assert_eq!(rope.full_cos.len(), 64 * 32);

        let rd_en = route_request(
            &json!("Please refund the duplicate charge on my invoice"),
            &["dept"],
            None,
            None,
            None,
            None,
            false,
            "multilingual",
        );
        assert_eq!(rd_en.model, "english");

        let rd_lora = route_request(
            &json!("Cảm ơn bạn nhiều nhé"),
            &["dept"],
            Some("multilingual:vi-support"),
            None,
            None,
            None,
            false,
            "multilingual",
        );
        assert_eq!(rd_lora.model, "multilingual");
        assert_eq!(rd_lora.adapter.as_deref(), Some("vi-support"));

        let q = Question::from_json(
            "dept",
            &json!({
                "type": "choice",
                "instructions": "Which team?",
                "criteria": {"billing": null, "tech": null}
            }),
        )
        .unwrap();
        let ans = decode_question_answer(
            &q,
            &[3.0, 0.2],
            0.91,
            1.0,
            Some(&MinConfidenceSpec::Scalar(0.80)),
            false,
        );
        assert_eq!(ans["choice"], "billing");
        assert_eq!(ans["abstention"], "passed");
        assert!(ans.get("x_jev_confidence").is_some());

        let hw = probe_hardware();
        assert!(hw.logical_cores >= 1);
        assert!(hw.physical_cores >= 1);
        let _ = HashMap::<String, f64>::new();
    }
}
