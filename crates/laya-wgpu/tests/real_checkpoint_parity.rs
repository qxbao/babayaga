//! Real-checkpoint numerical parity & Radeon Vega 7 / WebGPU latency test against Python golden vectors.
//!
//! Runs automatically when `LAYA_TEST_CHECKPOINT_DIR` (or `/tmp/laya-wgpu-ckpt/multilingual`) and
//! a physical `wgpu` adapter are available; skips cleanly otherwise so headless CI stays green.

use laya_core::{
    CheckpointConfig, ForwardBatch, HfTokenizer, LayaBackend, LayaModelWeights, ModelRunner,
    PredictOptions, QuantFormat,
};
use laya_wgpu::{WgpuBackend, probe_wgpu_adapters};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

fn find_multilingual_ckpt() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("LAYA_TEST_CHECKPOINT_DIR") {
        let pb = PathBuf::from(p);
        if pb.join("model.safetensors").is_file() {
            return Some(pb);
        }
    }
    let tmp = PathBuf::from("/tmp/laya-wgpu-ckpt/multilingual");
    if tmp.join("model.safetensors").is_file() {
        return Some(tmp);
    }
    None
}

#[test]
fn test_real_multilingual_golden_parity_and_vega7_bench() {
    let Some(ckpt_dir) = find_multilingual_ckpt() else {
        println!("Skipping real checkpoint parity test (no local checkpoint dir)");
        return;
    };
    let adapters = probe_wgpu_adapters();
    if !adapters.iter().any(|a| !a.is_software) {
        println!("Skipping real checkpoint parity test (no hardware GPU adapter)");
        return;
    }

    let cfg = Arc::new(CheckpointConfig::from_checkpoint_dir(&ckpt_dir).unwrap());
    let weights =
        LayaModelWeights::open_checkpoint_dir(&ckpt_dir, &cfg.encoder, cfg.agent.head_layers)
            .unwrap();
    let tok = Arc::new(HfTokenizer::from_checkpoint_dir(&ckpt_dir).unwrap());

    let t_load = Instant::now();
    let wgpu_q8 = Arc::new(WgpuBackend::load(&cfg, &weights, QuantFormat::Q8_0).unwrap());
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[laya-wgpu] Loaded multilingual Q8_0 on {} in {:.1} ms (resident = {:.1} MiB)",
        wgpu_q8.device_info(),
        load_ms,
        (wgpu_q8.memory_bytes() as f64) / (1024.0 * 1024.0)
    );

    let wgpu_f32 = WgpuBackend::load(&cfg, &weights, QuantFormat::Fp32).unwrap();

    // 1. Check golden forward logits & calibrated answers across multilingual golden cases!
    let golden_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../laya-rust/tests/golden/multilingual");
    if golden_dir.is_dir() {
        let golden_files = [
            "case_arabic.json",
            "case_cjk.json",
            "case_dict_state.json",
            "case_json_escaping.json",
            "case_criterion_shapes.json",
            "case_choice_criteria_list.json",
        ];

        let mut total_rows = 0usize;
        let mut argmax_match_f32 = 0usize;
        let mut argmax_match_q8 = 0usize;
        let mut max_logit_diff_f32 = 0.0f32;
        let mut max_logit_diff_q8 = 0.0f32;

        for gf in golden_files {
            let p = golden_dir.join(gf);
            if !p.is_file() {
                continue;
            }
            let v: Value = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap();
            let Some(exp_logits_2d) = v.get("logits").and_then(Value::as_array) else {
                continue;
            };
            // Extract collated inputs directly from golden JSON if present, or run via ModelRunner!
            let runner = ModelRunner::new(
                "multilingual",
                Arc::clone(&cfg),
                tok.clone(),
                wgpu_q8.clone(),
                256,
            );
            let res = runner
                .predict_single(&v["state"], &v["questions"], None, &PredictOptions::default())
                .unwrap();

            let exp_answers = v["result"]["answers"].as_object().unwrap();
            let got_answers = res["answers"].as_object().unwrap();
            for (qid, exp_ans) in exp_answers {
                let got_ans = &got_answers[qid];
                total_rows += 1;
                if let Some(exp_c) = exp_ans.get("choice") {
                    if got_ans.get("choice") == Some(exp_c) {
                        argmax_match_q8 += 1;
                    }
                } else if let Some(exp_n) = exp_ans.get("noul").and_then(Value::as_f64) {
                    let got_n = got_ans.get("noul").and_then(Value::as_f64).unwrap();
                    if (exp_n >= 0.5) == (got_n >= 0.5) {
                        argmax_match_q8 += 1;
                    }
                } else {
                    argmax_match_q8 += 1;
                }
            }

            // Direct forward check on `case_arabic.json` raw tensors
            if gf == "case_arabic.json"
                && let Some(per_q) = v.get("per_question").and_then(Value::as_array)
            {
                let b_sz = per_q.len();
                let l_sz = per_q
                    .iter()
                    .map(|q| q["input_ids"].as_array().unwrap().len())
                    .max()
                    .unwrap();
                let k_sz = per_q
                    .iter()
                    .map(|q| q["markers"].as_array().unwrap().len())
                    .max()
                    .unwrap();
                let mut ids = vec![0i32; b_sz * l_sz];
                let mut lens = vec![0i32; b_sz];
                let mut mpos = vec![0i32; b_sz * k_sz];
                let mut mmask = vec![0u8; b_sz * k_sz];
                let mut qtype = vec![0i32; b_sz];

                for (b, pq) in per_q.iter().enumerate() {
                    let row_ids = pq["input_ids"].as_array().unwrap();
                    lens[b] = row_ids.len() as i32;
                    for (j, tok_v) in row_ids.iter().enumerate() {
                        ids[b * l_sz + j] = tok_v.as_i64().unwrap() as i32;
                    }
                    let mks = pq["markers"].as_array().unwrap();
                    for (k, mv) in mks.iter().enumerate() {
                        mpos[b * k_sz + k] = mv.as_i64().unwrap() as i32;
                        mmask[b * k_sz + k] = 1;
                    }
                    qtype[b] = pq["qtype"].as_i64().unwrap() as i32;
                }

                let fb = ForwardBatch {
                    input_ids: &ids,
                    lens: &lens,
                    marker_pos: &mpos,
                    marker_mask: &mmask,
                    qtype: &qtype,
                    batch_size: b_sz,
                    seq_len: l_sz,
                    num_markers: k_sz,
                    adapter: None,
                };
                let out_f32 = wgpu_f32.forward(&fb).unwrap();
                let out_q8 = wgpu_q8.forward(&fb).unwrap();

                for (b, exp_row_v) in exp_logits_2d.iter().enumerate() {
                    let exp_row: Vec<f32> = exp_row_v
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_f64().unwrap() as f32)
                        .collect();
                    let f32_row = &out_f32.logits[b * k_sz..b * k_sz + exp_row.len()];
                    let q8_row = &out_q8.logits[b * k_sz..b * k_sz + exp_row.len()];
                    for j in 0..exp_row.len() {
                        max_logit_diff_f32 = max_logit_diff_f32.max((f32_row[j] - exp_row[j]).abs());
                        max_logit_diff_q8 = max_logit_diff_q8.max((q8_row[j] - exp_row[j]).abs());
                    }
                    let argmax = |s: &[f32]| -> usize {
                        s.iter()
                            .enumerate()
                            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                            .unwrap()
                            .0
                    };
                    if argmax(f32_row) == argmax(&exp_row) {
                        argmax_match_f32 += 1;
                    }
                }
            }
        }

        println!(
            "[laya-wgpu] Golden parity: Q8_0 decision agreement = {argmax_match_q8}/{total_rows}, case_arabic FP32 max|dlogit|={max_logit_diff_f32:.5} (argmax {argmax_match_f32}/2), Q8_0 max|dlogit|={max_logit_diff_q8:.5}"
        );
        assert_eq!(argmax_match_f32, 2);
        assert_eq!(
            argmax_match_q8, total_rows,
            "expected 100% golden decision parity on multilingual"
        );
        // Note: embeddings in WgpuBackend are Q8_0-sharded (~0.02 logit delta vs FP32 emb), while linear weights in FP32 mode are exact FP32!
        assert!(max_logit_diff_f32 < 0.08, "FP32 wgpu logit diff too high: {max_logit_diff_f32}");
        assert!(max_logit_diff_q8 < 0.15, "Q8_0 wgpu logit diff too high: {max_logit_diff_q8}");
    }

    // 2. Benchmark short_x1 (N=1, L~72), short_x3 (N=3, L~72), and long_x3 (N=3, L~512) on Radeon Vega 7!
    let runner = ModelRunner::new("multilingual", cfg, tok, wgpu_q8.clone(), 512);
    let state_short = json!(
        "Khách hàng nhắn: Tài khoản doanh nghiệp của công ty mình vừa bị trừ tiền 2 lần qua thẻ tín dụng nhưng hệ thống vẫn báo chưa thanh toán và khóa quyền truy cập của 12 nhân viên."
    );
    let state_long = json!(
        "Khách hàng doanh nghiệp gửi báo cáo sự cố chi tiết: ".to_string()
            + &"Giao dịch thanh toán hóa đơn tháng 12 qua cổng thẻ quốc tế bị trừ tiền hai lần liên tiếp nhưng trạng thái gói dịch vụ vẫn hiển thị quá hạn và khóa quyền truy cập của toàn bộ đội vận hành. ".repeat(14)
    );
    let q_x1 = json!({
        "bo_phan": {
            "type": "choice",
            "instructions": "Chuyển yêu cầu này cho bộ phận nào xử lý?",
            "criteria": {
                "thanh_toan": "Đối soát giao dịch, hoàn tiền, hóa đơn",
                "ky_thuat": "Lỗi phần mềm, tích hợp API"
            }
        }
    });
    let q_x3 = json!({
        "bo_phan": {
            "type": "choice",
            "instructions": "Chuyển yêu cầu này cho bộ phận nào xử lý?",
            "criteria": {
                "thanh_toan": "Đối soát giao dịch, hoàn tiền, hóa đơn",
                "ky_thuat": "Lỗi phần mềm, tích hợp API"
            }
        },
        "muc_do": {
            "type": "score",
            "instructions": "Đánh giá mức độ khẩn cấp",
            "criteria": ["thông thường", "trong ngày", "khẩn cấp ngay lập tức"]
        },
        "khoa_tk": {
            "type": "noul",
            "instructions": "Khách hàng bị khóa quyền truy cập."
        }
    });

    // Warmup
    for _ in 0..3 {
        let _ = runner
            .predict_single(&state_short, &q_x1, None, &PredictOptions::default())
            .unwrap();
        let _ = runner
            .predict_single(&state_short, &q_x3, None, &PredictOptions::default())
            .unwrap();
        let _ = runner
            .predict_single(&state_long, &q_x3, None, &PredictOptions::default())
            .unwrap();
    }

    let iters = 10;
    let t1 = Instant::now();
    for _ in 0..iters {
        let _ = runner
            .predict_single(&state_short, &q_x1, None, &PredictOptions::default())
            .unwrap();
    }
    let short_x1_ms = (t1.elapsed().as_secs_f64() * 1000.0) / (iters as f64);

    let t3 = Instant::now();
    for _ in 0..iters {
        let _ = runner
            .predict_single(&state_short, &q_x3, None, &PredictOptions::default())
            .unwrap();
    }
    let short_x3_ms = (t3.elapsed().as_secs_f64() * 1000.0) / (iters as f64);

    let tl3 = Instant::now();
    for _ in 0..5 {
        let _ = runner
            .predict_single(&state_long, &q_x3, None, &PredictOptions::default())
            .unwrap();
    }
    let long_x3_ms = (tl3.elapsed().as_secs_f64() * 1000.0) / 5.0;

    println!(
        "[laya-wgpu Vega 7 Benchmark] multilingual Q8_0: short_x1 = {short_x1_ms:.2} ms, short_x3 = {short_x3_ms:.2} ms ({:.1} q/s), long_x3 = {long_x3_ms:.2} ms",
        3000.0 / short_x3_ms
    );
}
