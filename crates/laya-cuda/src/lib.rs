//! `laya-cuda`: Zero-Python, zero-PyTorch, zero-Triton-runtime native CUDA backend for Laya.
//!
//! Dynamically loads `libcuda` + `libcublas` at runtime (running safely with zero errors on
//! AMD/Intel/CPU-only hosts without NVIDIA drivers) and executes ModernBERT / mmBERT + Decision
//! Head + Scorer + Action Head inside static `CUgraphExec` graphs using AOT-compiled `sm_75` +
//! `compute_75` CUDA kernels (zero-copy WMMA FlashAttention, FP32 residual stream, Split-K W8A16,
//! and Multi-LoRA adapters).

pub mod engine;
pub mod ffi;

pub use engine::{CudaBackend, CudaBackendOptions, CudaQuantMode};
pub use ffi::{CudaDeviceInfo, probe_cuda_devices};

/// Returns `true` if at least one NVIDIA CUDA GPU and `libcublas` are available at runtime.
pub fn cuda_available() -> bool {
    !probe_cuda_devices().is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use laya_core::backend::{ForwardBatch, LayaBackend};
    use laya_core::config::CheckpointConfig;
    use laya_core::lora::LoraAdapter;
    use laya_core::weights::{
        LayaModelWeights, QuantFormat, RawTensorWrite, TensorDtype, write_safetensors_bytes,
    };
    use serde_json::json;

    fn make_synthetic_checkpoint(d: usize, f_dim: usize, n_layers: usize) -> (CheckpointConfig, LayaModelWeights) {
        let enc_json = json!({
            "vocab_size": 256,
            "hidden_size": d,
            "num_hidden_layers": n_layers,
            "num_attention_heads": d / 64,
            "intermediate_size": f_dim,
            "local_attention": 128,
            "norm_eps": 1e-5,
            "rope_parameters": {
                "full_attention": {"rope_theta": 160000.0},
                "sliding_attention": {"rope_theta": 10000.0}
            }
        });
        let agent_json = json!({
            "head_layers": 2,
            "max_len": 256,
            "head_max_len": 96,
            "temperature": [1.0, 1.0, 1.0]
        });
        let cfg = CheckpointConfig::from_json_bytes(
            &serde_json::to_vec(&enc_json).unwrap(),
            &serde_json::to_vec(&agent_json).unwrap(),
        )
        .unwrap();

        let mut raw_blobs: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push_f32 = |name: &str, shape: Vec<usize>, scale: f32, bias: f32| {
            let n: usize = shape.iter().product();
            let mut vals = Vec::with_capacity(n * 4);
            for i in 0..n {
                let v = (((i as f32) * 0.0713 + 0.31).sin()) * scale + bias;
                vals.extend_from_slice(&v.to_le_bytes());
            }
            raw_blobs.push((name.to_string(), shape, vals));
        };

        push_f32("encoder.embeddings.tok_embeddings.weight", vec![256, d], 0.05, 0.0);
        push_f32("encoder.embeddings.norm.weight", vec![d], 0.05, 1.0);
        for i in 0..n_layers {
            if i > 0 {
                push_f32(&format!("encoder.layers.{i}.attn_norm.weight"), vec![d], 0.05, 1.0);
            }
            push_f32(&format!("encoder.layers.{i}.attn.Wqkv.weight"), vec![3 * d, d], 0.04, 0.0);
            push_f32(&format!("encoder.layers.{i}.attn.Wo.weight"), vec![d, d], 0.04, 0.0);
            push_f32(&format!("encoder.layers.{i}.mlp_norm.weight"), vec![d], 0.05, 1.0);
            push_f32(&format!("encoder.layers.{i}.mlp.Wi.weight"), vec![2 * f_dim, d], 0.04, 0.0);
            push_f32(&format!("encoder.layers.{i}.mlp.Wo.weight"), vec![d, f_dim], 0.04, 0.0);
        }
        push_f32("encoder.final_norm.weight", vec![d], 0.05, 1.0);
        push_f32("type_emb.weight", vec![3, d], 0.02, 0.0);

        for j in 0..2 {
            let p = format!("head.layers.{j}");
            push_f32(&format!("{p}.norm1.weight"), vec![d], 0.05, 1.0);
            push_f32(&format!("{p}.norm1.bias"), vec![d], 0.01, 0.0);
            push_f32(&format!("{p}.self_attn.in_proj_weight"), vec![3 * d, d], 0.04, 0.0);
            push_f32(&format!("{p}.self_attn.in_proj_bias"), vec![3 * d], 0.01, 0.0);
            push_f32(&format!("{p}.self_attn.out_proj.weight"), vec![d, d], 0.04, 0.0);
            push_f32(&format!("{p}.self_attn.out_proj.bias"), vec![d], 0.01, 0.0);
            push_f32(&format!("{p}.norm2.weight"), vec![d], 0.05, 1.0);
            push_f32(&format!("{p}.norm2.bias"), vec![d], 0.01, 0.0);
            push_f32(&format!("{p}.linear1.weight"), vec![4 * d, d], 0.04, 0.0);
            push_f32(&format!("{p}.linear1.bias"), vec![4 * d], 0.01, 0.0);
            push_f32(&format!("{p}.linear2.weight"), vec![d, 4 * d], 0.04, 0.0);
            push_f32(&format!("{p}.linear2.bias"), vec![d], 0.01, 0.0);
        }

        push_f32("scorer.0.weight", vec![d], 0.05, 1.0);
        push_f32("scorer.0.bias", vec![d], 0.01, 0.0);
        push_f32("scorer.1.weight", vec![d, d], 0.04, 0.0);
        push_f32("scorer.1.bias", vec![d], 0.01, 0.0);
        push_f32("scorer.3.weight", vec![1, d], 0.04, 0.0);
        push_f32("scorer.3.bias", vec![1], 0.0, 0.1);

        push_f32("act_head.0.weight", vec![256, d + 4], 0.04, 0.0);
        push_f32("act_head.0.bias", vec![256], 0.01, 0.0);
        push_f32("act_head.2.weight", vec![2, 256], 0.04, 0.0);
        push_f32("act_head.2.bias", vec![2], 0.01, 0.0);

        let writes: Vec<RawTensorWrite<'_>> = raw_blobs
            .iter()
            .map(|(n, s, b)| RawTensorWrite {
                name: n.clone(),
                dtype: TensorDtype::F32,
                shape: s.clone(),
                data: b.as_slice(),
            })
            .collect();
        let st_bytes = write_safetensors_bytes(&writes, None).unwrap();
        let weights =
            LayaModelWeights::from_safetensors_bytes(st_bytes, &cfg.encoder, cfg.agent.head_layers)
                .unwrap();
        (cfg, weights)
    }

    #[test]
    fn test_probe_and_graceful_fallback_without_hard_link() {
        let devs = probe_cuda_devices();
        if devs.is_empty() {
            let (cfg, weights) = make_synthetic_checkpoint(128, 256, 2);
            let err = CudaBackend::load(&cfg, &weights, 0, QuantFormat::Fp16).err();
            assert!(err.is_some(), "expected clean error when no CUDA device exists");
        } else {
            assert!(!devs[0].name.is_empty());
            assert!(devs[0].total_vram_bytes > 0);
        }
    }

    #[test]
    fn test_cuda_forward_graphs_w8a16_and_lora_when_gpu_present() {
        if !cuda_available() {
            return;
        }
        let (cfg, weights) = make_synthetic_checkpoint(128, 256, 3);
        let be_fp16 = CudaBackend::load(&cfg, &weights, 0, QuantFormat::Fp16).unwrap();
        be_fp16.warmup().unwrap();

        let ids: Vec<i32> = (0..2 * 24).map(|i| (i % 200) + 1).collect();
        let lens = vec![24, 18];
        let mpos = vec![3, 7, 11, 15, 2, 6, 0, 0];
        let mmask = vec![1u8, 1, 1, 1, 1, 1, 0, 0];
        let qtype = vec![0, 2];

        let batch = ForwardBatch {
            input_ids: &ids,
            lens: &lens,
            marker_pos: &mpos,
            marker_mask: &mmask,
            qtype: &qtype,
            batch_size: 2,
            seq_len: 24,
            num_markers: 4,
            adapter: None,
        };

        let out1 = be_fp16.forward(&batch).unwrap();
        let out2 = be_fp16.forward(&batch).unwrap();
        assert_eq!(out1.logits, out2.logits, "CUDA graph replay must be deterministic");
        assert_eq!(out1.act_probs, out2.act_probs);
        assert!(out1.logits.iter().all(|x| x.is_finite()));
        assert!(out1.act_probs.iter().all(|x| x.is_finite()));
        assert_eq!(out1.logits[6], -10000.0);
        assert_eq!(out1.logits[7], -10000.0);
        assert!((out1.act_probs[0] + out1.act_probs[1] - 1.0).abs() < 1e-4);

        // W8A16 parity vs FP16
        let be_w8 = CudaBackend::load(&cfg, &weights, 0, QuantFormat::W8A16).unwrap();
        let out_w8 = be_w8.forward(&batch).unwrap();
        for (a, b) in out1.logits.iter().zip(&out_w8.logits) {
            assert!((a - b).abs() < 0.05, "W8A16 vs FP16 logit diff: {a} vs {b}");
        }

        // Multi-LoRA delta shifts logits deterministically without mutating base graph
        let lora_bytes = LoraAdapter::build_synthetic_safetensors(128, 3, 4, 8.0, 0.25).unwrap();
        let lora = LoraAdapter::from_bytes("test-lora", lora_bytes, None, 1).unwrap();
        let batch_lora = ForwardBatch {
            adapter: Some(&lora),
            ..batch
        };
        let out_lora = be_fp16.forward(&batch_lora).unwrap();
        assert!(out_lora.logits.iter().all(|x| x.is_finite()));
        assert_ne!(out_lora.logits[0], out1.logits[0]);

        let out_after = be_fp16.forward(&batch).unwrap();
        assert_eq!(out_after.logits, out1.logits, "base graph must stay untouched after LoRA");
    }
}
