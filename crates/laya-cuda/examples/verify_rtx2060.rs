//! Standalone RTX 2060 verification, benchmark, Multi-LoRA, and Python-Triton parity harness
//! for `laya-cuda`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use laya_core::{
    CheckpointConfig, ForwardBatch, HfTokenizer, LayaBackend, LayaModelWeights, LayaTokenizer,
    LoraAdapter, ModelRunner, PredictOptions, PythonJson, QuantFormat, QuestionSet,
    SequenceBuilder, collate_sequences,
};
use laya_cuda::{CudaBackend, probe_cuda_devices};
use serde_json::{Value, json};

fn bench_stats_ms<F: FnMut()>(mut f: F, warmup: usize, iters: usize) -> (f64, f64) {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p05 = samples[(samples.len() / 20).min(samples.len() - 1)];
    let p50 = samples[samples.len() / 2];
    (p05, p50)
}

fn build_collated(
    tok: &dyn LayaTokenizer,
    cfg: &CheckpointConfig,
    states: &[Value],
    questions_json: &Value,
) -> laya_core::CollatedBatch {
    let qset = QuestionSet::from_json(questions_json).unwrap();
    let max_len = cfg.agent.max_len;
    let head_max_len = cfg.agent.head_max_len;
    let heads: Vec<_> = qset
        .items
        .iter()
        .map(|(_, q)| (q, SequenceBuilder::build_head(tok, q, head_max_len).unwrap()))
        .collect();
    let mask_tok = tok.special().mask_token.as_str();
    let st_texts: Vec<String> = states
        .iter()
        .map(|s| PythonJson::state(s).replace(mask_tok, " "))
        .collect();
    let st_refs: Vec<&str> = st_texts.iter().map(String::as_str).collect();
    let enc = tok.encode_batch(&st_refs).unwrap();
    let sep_id = tok.special().sep_id;
    let pad_id = tok.special().pad_id;
    let mut seqs = Vec::with_capacity(states.len() * heads.len());
    for (sv, sids) in states.iter().zip(&enc) {
        let trunc_left = sv.is_array();
        for (q, h) in &heads {
            seqs.push(
                SequenceBuilder::assemble_from_head(
                    sep_id,
                    h,
                    sids,
                    q.question_type(),
                    max_len,
                    trunc_left,
                )
                .unwrap(),
            );
        }
    }
    collate_sequences(&seqs, pad_id)
}

fn main() {
    let ckpt_root = PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "/mnt/nvme/laya/checkpoints/laya".to_string()),
    );
    let out_json = std::env::args().nth(2);

    let devs = probe_cuda_devices();
    println!("Detected CUDA devices ({}):", devs.len());
    for d in &devs {
        println!(
            "  cuda:{} {} (sm_{}{}, {} SMs, {:.1}/{:.1} MiB free/total)",
            d.index,
            d.name,
            d.compute_major,
            d.compute_minor,
            d.sm_count,
            d.free_vram_bytes as f64 / (1024.0 * 1024.0),
            d.total_vram_bytes as f64 / (1024.0 * 1024.0),
        );
    }
    if devs.is_empty() {
        println!("No CUDA devices detected; exiting cleanly.");
        return;
    }

    let q3 = json!({
        "department": {
            "type": "choice",
            "instructions": "Which team should handle this?",
            "criteria": {
                "billing": "invoices, refunds",
                "technical": "bugs, outages",
                "sales": "pricing",
                "shipping": "delivery"
            }
        },
        "urgency": {
            "type": "score",
            "instructions": "How urgent is this?",
            "criteria": ["not urgent", "soon", "blocking"]
        },
        "churn": {
            "type": "noul",
            "instructions": "Does the user threaten to cancel?"
        }
    });
    let q1 = json!({ "department": q3["department"].clone() });

    let mut q30_map = serde_json::Map::new();
    for i in 0..10 {
        for (k, v) in q3.as_object().unwrap() {
            q30_map.insert(format!("{k}{i}"), v.clone());
        }
    }
    let q30 = Value::Object(q30_map);

    let short_state = json!({
        "subject": "Duplicate charge on invoice 4411",
        "body": "We were billed twice for March. Please refund the duplicate or we're moving to a competitor."
    });
    let long_body = "Since yesterday our whole team cannot log in, the dashboard returns 502 errors and our release is blocked. ".repeat(40);
    let long_state = json!({
        "subject": "Outage report",
        "body": long_body
    });
    let batch16_states: Vec<Value> = (0..16).map(|_| short_state.clone()).collect();

    let mut parity_dump = serde_json::Map::new();

    for (model_name, sub) in [
        ("english", ""),
        ("multilingual", "multilingual"),
        ("typed-decisions", "typed-decisions"),
    ] {
        let dir = if sub.is_empty() {
            ckpt_root.clone()
        } else {
            ckpt_root.join(sub)
        };
        if !dir.is_dir() {
            continue;
        }
        let cfg = Arc::new(CheckpointConfig::from_checkpoint_dir(&dir).unwrap());
        let tok: Arc<dyn LayaTokenizer> = Arc::new(HfTokenizer::from_checkpoint_dir(&dir).unwrap());
        let weights =
            LayaModelWeights::open_checkpoint_dir(&dir, &cfg.encoder, cfg.agent.head_layers)
                .unwrap();

        let c_x1 = build_collated(&*tok, &cfg, std::slice::from_ref(&short_state), &q1);
        let c_x3 = build_collated(&*tok, &cfg, std::slice::from_ref(&short_state), &q3);
        let c_x30 = build_collated(&*tok, &cfg, std::slice::from_ref(&short_state), &q30);
        let c_l3 = build_collated(&*tok, &cfg, std::slice::from_ref(&long_state), &q3);
        let c_b16 = build_collated(&*tok, &cfg, &batch16_states, &q3);

        for quant in [QuantFormat::Fp16, QuantFormat::W8A16] {
            if quant == QuantFormat::W8A16 && model_name == "typed-decisions" {
                continue;
            }
            let t_load = Instant::now();
            let be = Arc::new(CudaBackend::load(&cfg, &weights, 0, quant).unwrap());
            be.warmup().unwrap();
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
            let mem_mb = be.memory_bytes() as f64 / (1024.0 * 1024.0);

            let runner = ModelRunner::new(
                model_name,
                Arc::clone(&cfg),
                Arc::clone(&tok),
                Arc::clone(&be) as Arc<dyn LayaBackend>,
                4096,
            );
            let opts = PredictOptions::default();

            let run_col = |c: &laya_core::CollatedBatch| {
                be.forward(&ForwardBatch {
                    input_ids: &c.input_ids,
                    lens: &c.lens,
                    marker_pos: &c.marker_pos,
                    marker_mask: &c.marker_mask,
                    qtype: &c.qtype,
                    batch_size: c.batch_size,
                    seq_len: c.seq_len,
                    num_markers: c.num_markers,
                    adapter: None,
                })
                .unwrap()
            };

            // Wake GPU from P8 (300/405 MHz) -> P2 boost clocks (~450 ms continuous replay)
            let t_wake = Instant::now();
            while t_wake.elapsed().as_millis() < 450 {
                let _ = run_col(&c_b16);
            }

            let (x1_p05, x1_p50) = bench_stats_ms(|| { let _ = run_col(&c_x1); }, 30, 80);
            let (x1e_p05, x1e_p50) = bench_stats_ms(|| { let _ = runner.predict_single(&short_state, &q1, None, &opts).unwrap(); }, 20, 80);
            let (x3_p05, x3_p50) = bench_stats_ms(|| { let _ = run_col(&c_x3); }, 25, 80);
            let (x3e_p05, x3e_p50) = bench_stats_ms(|| { let _ = runner.predict_single(&short_state, &q3, None, &opts).unwrap(); }, 20, 80);
            let (x30_p05, x30_p50) = bench_stats_ms(|| { let _ = run_col(&c_x30); }, 10, 30);
            let (l3_p05, l3_p50) = bench_stats_ms(|| { let _ = run_col(&c_l3); }, 10, 30);
            let (b16_p05, b16_p50) = bench_stats_ms(|| { let _ = run_col(&c_b16); }, 8, 25);
            let (b16e_p05, b16e_p50) = bench_stats_ms(|| { let _ = runner.predict_states(&batch16_states, &q3, None, &opts).unwrap(); }, 6, 25);

            println!(
                "\n=== {model_name} | quant={} | resident={mem_mb:.1} MiB | init+warmup={load_ms:.0} ms ===",
                quant.as_str()
            );
            println!(
                "  short_x1  (N=1,  L={:3}): fwd p05={x1_p05:5.2} ms (p50={x1_p50:5.2} ms) | e2e p05={x1e_p05:5.2} ms (p50={x1e_p50:5.2} ms, {:6.1} q/s)",
                c_x1.seq_len,
                1000.0 / x1e_p05
            );
            println!(
                "  short_x3  (N=3,  L={:3}): fwd p05={x3_p05:5.2} ms (p50={x3_p50:5.2} ms) | e2e p05={x3e_p05:5.2} ms (p50={x3e_p50:5.2} ms, {:6.1} q/s)",
                c_x3.seq_len,
                3000.0 / x3e_p05
            );
            println!(
                "  short_x30 (N=30, L={:3}): fwd p05={x30_p05:5.2} ms (p50={x30_p50:5.2} ms, {:7.1} q/s)",
                c_x30.seq_len,
                30000.0 / x30_p05
            );
            println!(
                "  long_x3   (N=3,  L={:3}): fwd p05={l3_p05:5.2} ms (p50={l3_p50:5.2} ms)",
                c_l3.seq_len
            );
            println!(
                "  batch16x3 (N=48, L={:3}): fwd p05={b16_p05:6.2} ms (p50={b16_p50:6.2} ms, {:7.1} q/s) | e2e p05={b16e_p05:6.2} ms (p50={b16e_p50:6.2} ms, {:7.1} q/s)",
                c_b16.seq_len,
                48000.0 / b16_p05,
                48000.0 / b16e_p05
            );

            // Capture answers + raw logits for parity check against Python Phase 1 Triton
            let ans_short = runner.predict_single(&short_state, &q3, None, &opts).unwrap();
            let ans_long = runner.predict_single(&long_state, &q3, None, &opts).unwrap();
            let raw_x3 = run_col(&c_x3);
            let raw_l3 = run_col(&c_l3);

            // Multi-LoRA test on FP16
            if quant == QuantFormat::Fp16 {
                let lora_bytes = LoraAdapter::build_synthetic_safetensors(
                    cfg.encoder.hidden_size,
                    cfg.encoder.num_hidden_layers,
                    8,
                    16.0,
                    0.02,
                )
                .unwrap();
                let lora = LoraAdapter::from_bytes("test-r8", lora_bytes, None, 1).unwrap();
                let out_lora = be
                    .forward(&ForwardBatch {
                        input_ids: &c_x3.input_ids,
                        lens: &c_x3.lens,
                        marker_pos: &c_x3.marker_pos,
                        marker_mask: &c_x3.marker_mask,
                        qtype: &c_x3.qtype,
                        batch_size: c_x3.batch_size,
                        seq_len: c_x3.seq_len,
                        num_markers: c_x3.num_markers,
                        adapter: Some(&lora),
                    })
                    .unwrap();
                assert!(out_lora.logits.iter().all(|v| v.is_finite()));
                assert_ne!(out_lora.logits[0], raw_x3.logits[0]);
                let (lora_p05, lora_p50) = bench_stats_ms(
                    || {
                        let _ = be
                            .forward(&ForwardBatch {
                                input_ids: &c_x3.input_ids,
                                lens: &c_x3.lens,
                                marker_pos: &c_x3.marker_pos,
                                marker_mask: &c_x3.marker_mask,
                                qtype: &c_x3.qtype,
                                batch_size: c_x3.batch_size,
                                seq_len: c_x3.seq_len,
                                num_markers: c_x3.num_markers,
                                adapter: Some(&lora),
                            })
                            .unwrap();
                    },
                    5,
                    25,
                );
                let after_base = run_col(&c_x3);
                assert_eq!(after_base.logits, raw_x3.logits, "base graph untouched after LoRA");
                println!("  lora_r8   (N=3,  L={:3}): fwd p05={lora_p05:5.2} ms (p50={lora_p50:5.2} ms, base restored bit-exact)", c_x3.seq_len);
            }

            parity_dump.insert(
                format!("{model_name}|{}", quant.as_str()),
                json!({
                    "short_ans": ans_short,
                    "long_ans": ans_long,
                    "x3_logits": raw_x3.logits,
                    "x3_act_probs": raw_x3.act_probs,
                    "l3_logits": raw_l3.logits,
                    "l3_act_probs": raw_l3.act_probs,
                }),
            );

            // Drop runner + backend and verify VRAM release
            drop(runner);
            drop(be);
            let free_after = probe_cuda_devices()[0].free_vram_bytes as f64 / (1024.0 * 1024.0);
            println!("  [unload]  free_vram_after_drop={free_after:.1} MiB");
        }
    }

    if let Some(path) = out_json {
        std::fs::write(&path, serde_json::to_vec_pretty(&Value::Object(parity_dump)).unwrap())
            .unwrap();
        println!("\nSaved parity dump to {path}");
    }
}
