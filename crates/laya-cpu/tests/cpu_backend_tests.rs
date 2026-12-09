use laya_core::{
    CheckpointConfig, ForwardBatch, HfTokenizer, LayaBackend, LayaModelWeights, LayaTokenizer,
    LoraAdapter, ModelRunner, PredictOptions, QuantFormat, RawTensorWrite, SafeTensorsArchive,
    SimdTier, TensorDtype, quantize_q4_0, quantize_q8_0, write_safetensors_bytes,
};
use laya_cpu::CpuBackend;
use laya_cpu::simd::{
    Q8ActBuffer, axpy_f32, dot_f32, gemm_f32_range, gemm_q4_0_range, gemm_q8_0_range,
    is_tier_supported_on_host, layernorm_row_f32, quantize_act_q8,
};
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;

fn supported_test_tiers() -> Vec<SimdTier> {
    let candidates = [
        SimdTier::AvxVnni,
        SimdTier::Avx2Fma,
        SimdTier::Sse42,
        SimdTier::Arm64DotProd,
        SimdTier::Arm64Neon,
        SimdTier::WasmSimd128,
        SimdTier::Scalar,
    ];
    candidates
        .into_iter()
        .filter(|&t| is_tier_supported_on_host(t))
        .collect()
}

/// Build a deterministic synthetic ModernBERT + 2-layer DecisionHead checkpoint in memory.
fn build_synthetic_checkpoint(
    vocab_size: usize,
    d: usize,
    num_layers: usize,
    num_heads: usize,
    f_dim: usize,
    head_layers: usize,
) -> (CheckpointConfig, LayaModelWeights) {
    let enc_json = json!({
        "vocab_size": vocab_size,
        "hidden_size": d,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "intermediate_size": f_dim,
        "local_attention": 8,
        "global_attn_every_n_layers": 2,
        "norm_eps": 1e-5,
        "rope_parameters": {
            "full_attention": {"rope_theta": 160000.0},
            "sliding_attention": {"rope_theta": 10000.0}
        }
    });
    let agent_json = json!({
        "head_layers": head_layers,
        "max_len": 128,
        "head_max_len": 64,
        "temperature": [1.0, 1.0, 1.0]
    });
    let cfg = CheckpointConfig::from_json_bytes(
        &serde_json::to_vec(&enc_json).unwrap(),
        &serde_json::to_vec(&agent_json).unwrap(),
    )
    .unwrap();

    struct NamedF32 {
        name: String,
        shape: Vec<usize>,
        vals: Vec<f32>,
    }

    let mk_vals = |seed: usize, len: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|i| {
                (((i.wrapping_mul(37).wrapping_add(seed * 131)) % 257) as f32 / 128.0 - 1.0)
                    * scale
            })
            .collect()
    };
    let ones_near = |seed: usize, len: usize| -> Vec<f32> {
        (0..len)
            .map(|i| 0.85 + (((i + seed) % 17) as f32) * 0.02)
            .collect()
    };

    let mut entries = vec![
        NamedF32 {
            name: "encoder.embeddings.tok_embeddings.weight".into(),
            shape: vec![vocab_size, d],
            vals: mk_vals(1, vocab_size * d, 0.25),
        },
        NamedF32 {
            name: "encoder.embeddings.norm.weight".into(),
            shape: vec![d],
            vals: ones_near(2, d),
        },
        NamedF32 {
            name: "encoder.final_norm.weight".into(),
            shape: vec![d],
            vals: ones_near(3, d),
        },
        NamedF32 {
            name: "type_emb.weight".into(),
            shape: vec![3, d],
            vals: mk_vals(4, 3 * d, 0.05),
        },
    ];

    for i in 0..num_layers {
        if i > 0 {
            entries.push(NamedF32 {
                name: format!("encoder.layers.{i}.attn_norm.weight"),
                shape: vec![d],
                vals: ones_near(10 + i, d),
            });
        }
        entries.push(NamedF32 {
            name: format!("encoder.layers.{i}.attn.Wqkv.weight"),
            shape: vec![3 * d, d],
            vals: mk_vals(20 + i, 3 * d * d, 0.08),
        });
        entries.push(NamedF32 {
            name: format!("encoder.layers.{i}.attn.Wo.weight"),
            shape: vec![d, d],
            vals: mk_vals(30 + i, d * d, 0.08),
        });
        entries.push(NamedF32 {
            name: format!("encoder.layers.{i}.mlp_norm.weight"),
            shape: vec![d],
            vals: ones_near(40 + i, d),
        });
        entries.push(NamedF32 {
            name: format!("encoder.layers.{i}.mlp.Wi.weight"),
            shape: vec![2 * f_dim, d],
            vals: mk_vals(50 + i, 2 * f_dim * d, 0.08),
        });
        entries.push(NamedF32 {
            name: format!("encoder.layers.{i}.mlp.Wo.weight"),
            shape: vec![d, f_dim],
            vals: mk_vals(60 + i, d * f_dim, 0.08),
        });
    }

    for j in 0..head_layers {
        let p = format!("head.layers.{j}");
        entries.push(NamedF32 {
            name: format!("{p}.norm1.weight"),
            shape: vec![d],
            vals: ones_near(70 + j, d),
        });
        entries.push(NamedF32 {
            name: format!("{p}.norm1.bias"),
            shape: vec![d],
            vals: mk_vals(75 + j, d, 0.01),
        });
        entries.push(NamedF32 {
            name: format!("{p}.self_attn.in_proj_weight"),
            shape: vec![3 * d, d],
            vals: mk_vals(80 + j, 3 * d * d, 0.08),
        });
        entries.push(NamedF32 {
            name: format!("{p}.self_attn.in_proj_bias"),
            shape: vec![3 * d],
            vals: mk_vals(85 + j, 3 * d, 0.01),
        });
        entries.push(NamedF32 {
            name: format!("{p}.self_attn.out_proj.weight"),
            shape: vec![d, d],
            vals: mk_vals(90 + j, d * d, 0.08),
        });
        entries.push(NamedF32 {
            name: format!("{p}.self_attn.out_proj.bias"),
            shape: vec![d],
            vals: mk_vals(95 + j, d, 0.01),
        });
        entries.push(NamedF32 {
            name: format!("{p}.norm2.weight"),
            shape: vec![d],
            vals: ones_near(100 + j, d),
        });
        entries.push(NamedF32 {
            name: format!("{p}.norm2.bias"),
            shape: vec![d],
            vals: mk_vals(105 + j, d, 0.01),
        });
        entries.push(NamedF32 {
            name: format!("{p}.linear1.weight"),
            shape: vec![4 * d, d],
            vals: mk_vals(110 + j, 4 * d * d, 0.08),
        });
        entries.push(NamedF32 {
            name: format!("{p}.linear1.bias"),
            shape: vec![4 * d],
            vals: mk_vals(115 + j, 4 * d, 0.01),
        });
        entries.push(NamedF32 {
            name: format!("{p}.linear2.weight"),
            shape: vec![d, 4 * d],
            vals: mk_vals(120 + j, 4 * d * d, 0.08),
        });
        entries.push(NamedF32 {
            name: format!("{p}.linear2.bias"),
            shape: vec![d],
            vals: mk_vals(125 + j, d, 0.01),
        });
    }

    entries.push(NamedF32 {
        name: "scorer.0.weight".into(),
        shape: vec![d],
        vals: ones_near(130, d),
    });
    entries.push(NamedF32 {
        name: "scorer.0.bias".into(),
        shape: vec![d],
        vals: mk_vals(131, d, 0.01),
    });
    entries.push(NamedF32 {
        name: "scorer.1.weight".into(),
        shape: vec![d, d],
        vals: mk_vals(132, d * d, 0.10),
    });
    entries.push(NamedF32 {
        name: "scorer.1.bias".into(),
        shape: vec![d],
        vals: mk_vals(133, d, 0.01),
    });
    entries.push(NamedF32 {
        name: "scorer.3.weight".into(),
        shape: vec![1, d],
        vals: mk_vals(134, d, 0.15),
    });
    entries.push(NamedF32 {
        name: "scorer.3.bias".into(),
        shape: vec![1],
        vals: vec![0.05],
    });
    entries.push(NamedF32 {
        name: "act_head.0.weight".into(),
        shape: vec![32, d + 4],
        vals: mk_vals(140, 32 * (d + 4), 0.10),
    });
    entries.push(NamedF32 {
        name: "act_head.0.bias".into(),
        shape: vec![32],
        vals: mk_vals(141, 32, 0.01),
    });
    entries.push(NamedF32 {
        name: "act_head.2.weight".into(),
        shape: vec![2, 32],
        vals: mk_vals(142, 64, 0.15),
    });
    entries.push(NamedF32 {
        name: "act_head.2.bias".into(),
        shape: vec![2],
        vals: vec![0.2, -0.1],
    });

    let raw_bytes: Vec<(String, Vec<usize>, Vec<u8>)> = entries
        .into_iter()
        .map(|e| {
            let b: Vec<u8> = e.vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            (e.name, e.shape, b)
        })
        .collect();
    let writes: Vec<RawTensorWrite<'_>> = raw_bytes
        .iter()
        .map(|(n, s, b)| RawTensorWrite {
            name: n.clone(),
            dtype: TensorDtype::F32,
            shape: s.clone(),
            data: b.as_slice(),
        })
        .collect();
    let st = write_safetensors_bytes(&writes, None).unwrap();
    let archive = SafeTensorsArchive::from_bytes(st).unwrap();
    let weights = LayaModelWeights::from_archive(archive, &cfg.encoder, head_layers).unwrap();
    (cfg, weights)
}

#[test]
fn test_all_simd_microkernels_bit_near_identical() {
    let tiers = supported_test_tiers();
    assert!(
        tiers.contains(&SimdTier::Scalar),
        "Scalar fallback must always be supported"
    );

    // Non-multiple-of-32 K & odd M/N to exercise every MRxNR main loop AND tail path!
    let m = 19;
    let k = 100;
    let n = 23;
    let x: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32 * 0.173).sin()) * 3.2)
        .collect();
    let w_f32: Vec<f32> = (0..n * k)
        .map(|i| ((i as f32 * 0.291).cos()) * 0.7)
        .collect();
    let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 10.0) * 0.03).collect();

    let q8 = quantize_q8_0(&w_f32, n, k);
    let q4 = quantize_q4_0(&w_f32, n, k);

    let mut act_scalar = Q8ActBuffer::default();
    quantize_act_q8(&x, m, k, &mut act_scalar, SimdTier::Scalar);

    let mut ref_q8 = vec![0.0f32; m * n];
    let mut ref_q4 = vec![0.0f32; m * n];
    let mut ref_f32 = vec![0.0f32; m * n];
    gemm_q8_0_range(
        &act_scalar, 0, m, &q8.qs, &q8.scales, q8.blocks_per_row, Some(&bias), false,
        0, n, &mut ref_q8, n, 0, SimdTier::Scalar,
    );
    gemm_q4_0_range(
        &act_scalar, 0, m, &q4.qs_packed, &q4.scales, q4.blocks_per_row, Some(&bias), true,
        0, n, &mut ref_q4, n, 0, SimdTier::Scalar,
    );
    gemm_f32_range(
        &x, 0, m, k, &w_f32, Some(&bias), false,
        0, n, &mut ref_f32, n, 0, SimdTier::Scalar,
    );

    let ln_w: Vec<f32> = (0..k).map(|i| 0.9 + (i as f32) * 0.002).collect();
    let ln_b: Vec<f32> = (0..k).map(|i| -0.05 + (i as f32) * 0.001).collect();
    let mut ref_ln = vec![0.0f32; k];
    layernorm_row_f32(&x[0..k], &ln_w, Some(&ln_b), 1e-5, &mut ref_ln, SimdTier::Scalar);
    let ref_dot = dot_f32(&x[0..k], &w_f32[0..k], SimdTier::Scalar);
    let mut ref_axpy = x[0..k].to_vec();
    axpy_f32(&mut ref_axpy, &w_f32[0..k], 0.37, SimdTier::Scalar);

    for &tier in &tiers {
        let mut act = Q8ActBuffer::default();
        quantize_act_q8(&x, m, k, &mut act, tier);
        assert_eq!(
            act.qs, act_scalar.qs,
            "quantize_act_q8 qs mismatch on {:?}",
            tier
        );
        assert_eq!(
            act.sums, act_scalar.sums,
            "quantize_act_q8 sums mismatch on {:?}",
            tier
        );

        let mut out_q8 = vec![0.0f32; m * n];
        let mut out_q4 = vec![0.0f32; m * n];
        let mut out_f32 = vec![0.0f32; m * n];
        gemm_q8_0_range(
            &act, 0, m, &q8.qs, &q8.scales, q8.blocks_per_row, Some(&bias), false,
            0, n, &mut out_q8, n, 0, tier,
        );
        gemm_q4_0_range(
            &act, 0, m, &q4.qs_packed, &q4.scales, q4.blocks_per_row, Some(&bias), true,
            0, n, &mut out_q4, n, 0, tier,
        );
        gemm_f32_range(
            &x, 0, m, k, &w_f32, Some(&bias), false,
            0, n, &mut out_f32, n, 0, tier,
        );

        let diff_q8 = out_q8.iter().zip(&ref_q8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let diff_q4 = out_q4.iter().zip(&ref_q4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let diff_f32 = out_f32.iter().zip(&ref_f32).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff_q8 < 1e-4, "Q8_0 GEMM tier {:?} diff {diff_q8}", tier);
        assert!(diff_q4 < 1e-4, "Q4_0 GEMM tier {:?} diff {diff_q4}", tier);
        assert!(diff_f32 < 1e-4, "FP32 GEMM tier {:?} diff {diff_f32}", tier);

        let mut out_ln = vec![0.0f32; k];
        layernorm_row_f32(&x[0..k], &ln_w, Some(&ln_b), 1e-5, &mut out_ln, tier);
        let diff_ln = out_ln.iter().zip(&ref_ln).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff_ln < 1e-5, "LayerNorm tier {:?} diff {diff_ln}", tier);

        let d_val = dot_f32(&x[0..k], &w_f32[0..k], tier);
        assert!((d_val - ref_dot).abs() < 1e-4, "dot_f32 tier {:?} diff", tier);

        let mut out_axpy = x[0..k].to_vec();
        axpy_f32(&mut out_axpy, &w_f32[0..k], 0.37, tier);
        let diff_axpy = out_axpy.iter().zip(&ref_axpy).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff_axpy < 1e-6, "axpy_f32 tier {:?} diff {diff_axpy}", tier);
    }
}

#[test]
fn test_end_to_end_simd_tiers_selective_head_q8_accuracy_and_lora() {
    let (cfg, weights) = build_synthetic_checkpoint(256, 128, 4, 2, 192, 2);

    let input_ids: Vec<i32> = (0..3 * 24).map(|i| ((i * 7 + 3) % 250) as i32).collect();
    let lens = [24i32, 19, 14];
    let marker_pos = [3i32, 7, 11, 2, 5, 0, 4, 9, 12];
    let marker_mask = [1u8, 1, 1, 1, 1, 0, 1, 1, 1];
    let qtype = [0i32, 2, 1];

    let batch = ForwardBatch {
        input_ids: &input_ids,
        lens: &lens,
        marker_pos: &marker_pos,
        marker_mask: &marker_mask,
        qtype: &qtype,
        batch_size: 3,
        seq_len: 24,
        num_markers: 3,
        adapter: None,
    };

    // 1. Selective Final Decision Head vs Full Decision Head exactness in FP32
    let cpu_fp32_sel = CpuBackend::load_with_options(
        &cfg,
        &weights,
        QuantFormat::Fp32,
        Some(2),
        Some(SimdTier::Scalar),
        false,
    )
    .unwrap();
    let cpu_fp32_full = CpuBackend::load_with_options(
        &cfg,
        &weights,
        QuantFormat::Fp32,
        Some(2),
        Some(SimdTier::Scalar),
        true,
    )
    .unwrap();
    let out_sel = cpu_fp32_sel.forward(&batch).unwrap();
    let out_full = cpu_fp32_full.forward(&batch).unwrap();

    assert!(out_sel.logits.iter().all(|v| v.is_finite()));
    assert!(out_sel.act_probs.iter().all(|v| v.is_finite()));
    assert_eq!(out_sel.logits[5], -10_000.0, "masked marker must be -10000.0");

    let sel_diff = out_sel
        .logits
        .iter()
        .zip(&out_full.logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        sel_diff < 1e-5,
        "Selective final Decision Head must match full head in FP32, got max diff {sel_diff}"
    );

    // 2. Q8_0 vs FP32 accuracy & every supported SIMD tier bit-near-identical on full forward!
    let q8_scalar = CpuBackend::load_with_options(
        &cfg,
        &weights,
        QuantFormat::Q8_0,
        Some(1),
        Some(SimdTier::Scalar),
        false,
    )
    .unwrap();
    let out_q8_scalar = q8_scalar.forward(&batch).unwrap();

    for b in 0..3 {
        let mut s_f32 = 0.0f32;
        let mut s_q8 = 0.0f32;
        let m_f32 = out_sel.logits[b * 3..(b + 1) * 3]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let m_q8 = out_q8_scalar.logits[b * 3..(b + 1) * 3]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        for k in 0..3 {
            s_f32 += (out_sel.logits[b * 3 + k] - m_f32).exp();
            s_q8 += (out_q8_scalar.logits[b * 3 + k] - m_q8).exp();
        }
        for k in 0..3 {
            let pf = (out_sel.logits[b * 3 + k] - m_f32).exp() / s_f32;
            let pq = (out_q8_scalar.logits[b * 3 + k] - m_q8).exp() / s_q8;
            assert!(
                (pf - pq).abs() < 0.015,
                "Q8_0 probability drift vs FP32 too high: {pf} vs {pq}"
            );
        }
    }

    for tier in supported_test_tiers() {
        let eng = CpuBackend::load_with_options(
            &cfg,
            &weights,
            QuantFormat::Q8_0,
            None,
            Some(tier),
            false,
        )
        .unwrap();
        eng.warmup().unwrap();
        let out_t = eng.forward(&batch).unwrap();
        let tier_diff = out_t
            .logits
            .iter()
            .zip(&out_q8_scalar.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("Q8_0 tier {:?} vs Scalar max_diff = {:.6e}", tier, tier_diff);
        let fp32_t = CpuBackend::load_with_options(&cfg, &weights, QuantFormat::Fp32, None, Some(tier), false).unwrap();
        let out_fp32_t = fp32_t.forward(&batch).unwrap();
        let fp32_diff = out_fp32_t.logits.iter().zip(&out_sel.logits).map(|(a,b)|(a-b).abs()).fold(0.0f32, f32::max);
        println!("FP32 tier {:?} vs Scalar max_diff = {:.6e}", tier, fp32_diff);
        assert!(fp32_diff < 1e-4, "FP32 tier {:?} diff {}", tier, fp32_diff);
        assert!(
            tier_diff < 5e-2,
            "Full forward SIMD tier {:?} diverged from Scalar by {tier_diff}",
            tier
        );
    }

    // 3. Multi-LoRA delta exactness (`adapter: Some` shifts logits deterministically; `None` is untouched)
    let lora_st = LoraAdapter::build_synthetic_safetensors(128, 4, 8, 16.0, 0.25).unwrap();
    let lora = LoraAdapter::from_bytes("test-lora", lora_st, None, 1).unwrap();

    let mut batch_lora = batch;
    batch_lora.adapter = Some(&lora);

    // Exact FP32 LoRA delta check: multi-threaded SIMD FP32 vs single-threaded Scalar FP32 (< 1e-5!)
    let fp32_auto = CpuBackend::load(&cfg, &weights, QuantFormat::Fp32, None).unwrap();
    let out_fp32_lora_scalar = cpu_fp32_sel.forward(&batch_lora).unwrap();
    let out_fp32_lora_simd = fp32_auto.forward(&batch_lora).unwrap();
    let fp32_lora_diff = out_fp32_lora_simd
        .logits
        .iter()
        .zip(&out_fp32_lora_scalar.logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        fp32_lora_diff < 1e-5,
        "FP32 SIMD Multi-LoRA must match Scalar FP32 to < 1e-5, got {fp32_lora_diff}"
    );

    let out_lora_scalar = q8_scalar.forward(&batch_lora).unwrap();
    let max_lora_delta = out_lora_scalar
        .logits
        .iter()
        .zip(&out_q8_scalar.logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_lora_delta > 1e-3,
        "LoRA adapter must move logits noticeably, got {max_lora_delta}"
    );

    let eng_auto = CpuBackend::load(&cfg, &weights, QuantFormat::Auto, None).unwrap();
    let out_base_before = eng_auto.forward(&batch).unwrap();
    let out_lora_auto = eng_auto.forward(&batch_lora).unwrap();
    let diff_lora_simd = out_lora_auto
        .logits
        .iter()
        .zip(&out_lora_scalar.logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff_lora_simd < 5e-2,
        "Q8_0 SIMD Multi-LoRA forward diverged from Scalar LoRA forward, got {diff_lora_simd}"
    );

    // Base forward after LoRA call must remain bit-for-bit identical to base output before LoRA call!
    let out_base_after = eng_auto.forward(&batch).unwrap();
    assert_eq!(
        out_base_after.logits, out_base_before.logits,
        "Base weights/state mutated after LoRA call"
    );

    // 4. Q4_0 and FP16 smoke & finiteness check
    let eng_q4 = CpuBackend::load(&cfg, &weights, QuantFormat::Q4_0, Some(2)).unwrap();
    let out_q4 = eng_q4.forward(&batch).unwrap();
    assert!(out_q4.logits.iter().all(|v| v.is_finite()));
    assert!(eng_q4.memory_bytes() < eng_auto.memory_bytes());

    let eng_f16 = CpuBackend::load(&cfg, &weights, QuantFormat::Fp16, Some(2)).unwrap();
    let out_f16 = eng_f16.forward(&batch).unwrap();
    assert!(out_f16.logits.iter().all(|v| v.is_finite()));
}

#[test]
fn test_real_checkpoint_golden_parity_if_present() {
    let en_dir = Path::new("/home/pc/laya_models/english");
    let golden_path =
        Path::new("/home/pc/Code/laya/laya-rust/tests/golden/english/case_batch_single_question.json");
    if !en_dir.is_dir() || !golden_path.is_file() {
        return;
    }

    let cfg = Arc::new(CheckpointConfig::from_checkpoint_dir(en_dir).unwrap());
    let weights =
        LayaModelWeights::open_checkpoint_dir(en_dir, &cfg.encoder, cfg.agent.head_layers).unwrap();
    let tok: Arc<dyn LayaTokenizer> = Arc::new(HfTokenizer::from_checkpoint_dir(en_dir).unwrap());
    let backend: Arc<dyn LayaBackend> =
        Arc::new(CpuBackend::load(&cfg, &weights, QuantFormat::Q8_0, None).unwrap());
    let runner = ModelRunner::new("english", cfg, tok, backend, 256);

    let golden: Value = serde_json::from_slice(&std::fs::read(golden_path).unwrap()).unwrap();
    let states = golden["states"].as_array().unwrap();
    let expected = golden["results"].as_array().unwrap();

    let actual = runner
        .predict_states(states, &golden["questions"], None, &PredictOptions::default())
        .unwrap();
    assert_eq!(actual.len(), expected.len());
    for (i, (act, exp)) in actual.iter().zip(expected.iter()).enumerate() {
        let act_noul = act["answers"]["cancel"]["noul"].as_f64().unwrap();
        let exp_noul = exp["answers"]["cancel"]["noul"].as_f64().unwrap();
        let dp = (act_noul - exp_noul).abs();
        println!("Golden state {i}: Q8_0 CPU noul = {act_noul:.4} vs ONNX golden = {exp_noul:.4} (|dp|={dp:.4})");
        assert!(
            dp < 0.02,
            "state {i} Q8_0 noul prob {act_noul} diverged from golden {exp_noul} (dp={dp})"
        );
    }
}
