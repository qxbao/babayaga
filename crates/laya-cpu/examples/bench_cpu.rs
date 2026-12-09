use laya_core::{
    CheckpointConfig, ForwardBatch, HfTokenizer, LayaBackend, LayaModelWeights, LayaTokenizer,
    ModelRunner, PredictOptions, QuantFormat, QuestionSet, SequenceBuilder, collate_sequences,
};
use laya_cpu::CpuBackend;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn read_rss_breakdown_mb() -> (f64, f64, f64) {
    let mut rss = 0.0;
    let mut anon = 0.0;
    let mut file = 0.0;
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:")
                && let Some(kb) = rest.split_whitespace().next().and_then(|x| x.parse::<f64>().ok())
            {
                rss = kb / 1024.0;
            } else if let Some(rest) = line.strip_prefix("RssAnon:")
                && let Some(kb) = rest.split_whitespace().next().and_then(|x| x.parse::<f64>().ok())
            {
                anon = kb / 1024.0;
            } else if let Some(rest) = line.strip_prefix("RssFile:")
                && let Some(kb) = rest.split_whitespace().next().and_then(|x| x.parse::<f64>().ok())
            {
                file = kb / 1024.0;
            }
        }
    }
    (rss, anon, file)
}

fn percentile(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn bench_batch(backend: &CpuBackend, batch: &ForwardBatch<'_>, warmup: usize, iters: usize) -> (f64, f64) {
    for _ in 0..warmup {
        let _ = backend.forward(batch).unwrap();
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let out = backend.forward(batch).unwrap();
        std::hint::black_box(&out);
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (percentile(&times, 0.50), times[0])
}

fn main() {
    let models = [
        ("multilingual", "/home/pc/laya_models/multilingual"),
        ("english", "/home/pc/laya_models/english"),
    ];

    for (name, dir_str) in models {
        let dir = Path::new(dir_str);
        if !dir.is_dir() {
            println!("Skipping {name} (not found at {dir_str})");
            continue;
        }
        let (_, anon_before, _) = read_rss_breakdown_mb();
        let cfg = Arc::new(CheckpointConfig::from_checkpoint_dir(dir).unwrap());
        let weights =
            LayaModelWeights::open_checkpoint_dir(dir, &cfg.encoder, cfg.agent.head_layers).unwrap();
        let tok: Arc<dyn LayaTokenizer> = Arc::new(HfTokenizer::from_checkpoint_dir(dir).unwrap());
        let (_, anon_after_tok, _) = read_rss_breakdown_mb();

        let cpu_q8 = Arc::new(CpuBackend::load(&cfg, &weights, QuantFormat::Q8_0, None).unwrap());
        cpu_q8.warmup().unwrap();
        let (rss_after, anon_after, file_after) = read_rss_breakdown_mb();

        println!("==================================================================");
        println!("Model: {name}");
        println!("Device: {}", cpu_q8.device_info());
        println!(
            "Q8_0 Resident Weight Bytes: {:.2} MiB (Engine RssAnon delta: {:.1} MiB, +Tokenizer RssAnon: {:.1} MiB, total RssAnon: {:.1} MiB, mmap RssFile: {:.1} MiB, VmRSS: {:.1} MiB)",
            cpu_q8.memory_bytes() as f64 / (1024.0 * 1024.0),
            (anon_after - anon_after_tok).max(0.0),
            (anon_after - anon_before).max(0.0),
            anon_after,
            file_after,
            rss_after,
        );

        let golden_dir = Path::new("/home/pc/Code/laya/laya-rust/tests/golden").join(name);
        if golden_dir.is_dir() {
            let cpu_fp32: Arc<dyn LayaBackend> =
                Arc::new(CpuBackend::load(&cfg, &weights, QuantFormat::Fp32, None).unwrap());
            let cpu_sse: Arc<dyn LayaBackend> = Arc::new(
                CpuBackend::load_with_options(
                    &cfg,
                    &weights,
                    QuantFormat::Q8_0,
                    None,
                    Some(laya_core::SimdTier::Sse42),
                    false,
                )
                .unwrap(),
            );

            let cpu_q8_dyn: Arc<dyn LayaBackend> = Arc::clone(&cpu_q8) as Arc<dyn LayaBackend>;
            let r_q8 = ModelRunner::new(name, Arc::clone(&cfg), Arc::clone(&tok), cpu_q8_dyn, 512);
            let r_fp32 = ModelRunner::new(name, Arc::clone(&cfg), Arc::clone(&tok), cpu_fp32, 512);
            let r_sse = ModelRunner::new(name, Arc::clone(&cfg), Arc::clone(&tok), cpu_sse, 512);

            let mut total_q = 0usize;
            let mut argmax_match_fp32 = 0usize;
            let mut argmax_match_golden = 0usize;
            let mut max_dp_fp32 = 0.0f64;
            let mut max_dp_golden = 0.0f64;
            let mut max_dp_sse = 0.0f64;

            for case_name in [
                "case_batch_single_question.json",
                "case_batch_mixed.json",
                "case_arabic.json",
            ] {
                let p = golden_dir.join(case_name);
                if !p.is_file() {
                    continue;
                }
                let gv: Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
                let Some(states) = gv.get("states").and_then(|x| x.as_array()) else {
                    continue;
                };
                let Ok(qset) = QuestionSet::from_json(&gv["questions"]) else {
                    continue;
                };
                let Some(exp_arr) = gv.get("results").and_then(|x| x.as_array()) else {
                    continue;
                };

                let ans_q8 = r_q8
                    .predict_states(states, &gv["questions"], None, &PredictOptions::default())
                    .unwrap();
                let ans_f32 = r_fp32
                    .predict_states(states, &gv["questions"], None, &PredictOptions::default())
                    .unwrap();
                let ans_sse = r_sse
                    .predict_states(states, &gv["questions"], None, &PredictOptions::default())
                    .unwrap();

                for idx in 0..states.len() {
                    for (qid, _) in &qset.items {
                        let a8 = &ans_q8[idx]["answers"][qid];
                        let af = &ans_f32[idx]["answers"][qid];
                        let asse = &ans_sse[idx]["answers"][qid];
                        let eg = &exp_arr[idx]["answers"][qid];
                        total_q += 1;

                        if a8.get("choice").is_some() {
                            if a8["choice"] == af["choice"] {
                                argmax_match_fp32 += 1;
                            }
                            if a8["choice"] == eg["choice"] {
                                argmax_match_golden += 1;
                            }
                            if let (Some(p8), Some(pf), Some(ps), Some(pg)) = (
                                a8["probabilities"].as_object(),
                                af["probabilities"].as_object(),
                                asse["probabilities"].as_object(),
                                eg["probabilities"].as_object(),
                            ) {
                                for (k, v8) in p8 {
                                    let x8 = v8.as_f64().unwrap_or(0.0);
                                    let xf = pf.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
                                    let xs = ps.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
                                    let xg = pg.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
                                    max_dp_fp32 = max_dp_fp32.max((x8 - xf).abs());
                                    max_dp_sse = max_dp_sse.max((x8 - xs).abs());
                                    max_dp_golden = max_dp_golden.max((x8 - xg).abs());
                                }
                            }
                        } else if a8.get("noul").is_some() {
                            let x8 = a8["noul"].as_f64().unwrap();
                            let xf = af["noul"].as_f64().unwrap();
                            let xs = asse["noul"].as_f64().unwrap();
                            let xg = eg["noul"].as_f64().unwrap();
                            if (x8 >= 0.5) == (xf >= 0.5) {
                                argmax_match_fp32 += 1;
                            }
                            if (x8 >= 0.5) == (xg >= 0.5) {
                                argmax_match_golden += 1;
                            }
                            max_dp_fp32 = max_dp_fp32.max((x8 - xf).abs());
                            max_dp_sse = max_dp_sse.max((x8 - xs).abs());
                            max_dp_golden = max_dp_golden.max((x8 - xg).abs());
                        } else if a8.get("score").is_some() {
                            if let (Some(p8), Some(pf), Some(ps), Some(pg)) = (
                                a8["probabilities"].as_object(),
                                af["probabilities"].as_object(),
                                asse["probabilities"].as_object(),
                                eg["probabilities"].as_object(),
                            ) {
                                let argmax_obj = |obj: &serde_json::Map<String, Value>| -> String {
                                    obj.iter()
                                        .max_by(|(_, a), (_, b)| {
                                            a.as_f64().unwrap().partial_cmp(&b.as_f64().unwrap()).unwrap()
                                        })
                                        .map(|(k, _)| k.clone())
                                        .unwrap_or_default()
                                };
                                if argmax_obj(p8) == argmax_obj(pf) {
                                    argmax_match_fp32 += 1;
                                }
                                if argmax_obj(p8) == argmax_obj(pg) {
                                    argmax_match_golden += 1;
                                }
                                for (k, v8) in p8 {
                                    let x8 = v8.as_f64().unwrap_or(0.0);
                                    let xf = pf.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
                                    let xs = ps.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
                                    let xg = pg.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
                                    max_dp_fp32 = max_dp_fp32.max((x8 - xf).abs());
                                    max_dp_sse = max_dp_sse.max((x8 - xs).abs());
                                    max_dp_golden = max_dp_golden.max((x8 - xg).abs());
                                }
                            }
                        }
                    }
                }
            }
            println!(
                "Parity ({total_q} golden questions): Q8_0 vs FP32 = {argmax_match_fp32}/{total_q} (max |dp|={max_dp_fp32:.4}), Q8_0 vs Golden = {argmax_match_golden}/{total_q} (max |dp|={max_dp_golden:.4}), AVX2 vs SSE4.2 max |dp|={max_dp_sse:.6}"
            );
        }

        // Standard benchmark shapes (`short_x1`, `short_x3`, `long_x3`)
        let qset_3 = QuestionSet::from_json(&json!({
            "cancel": {"type": "noul", "instructions": "Customer threatens to cancel the subscription."},
            "dept": {"type": "choice", "instructions": "Route ticket.", "criteria": {"billing": "payment", "tech": "bug", "sales": "upgrade"}},
            "urgency": {"type": "score", "instructions": "Urgency level.", "criteria": ["low", "medium", "high"]}
        }))
        .unwrap();

        let heads: Vec<_> = qset_3
            .items
            .iter()
            .map(|(_, q)| {
                (
                    q.question_type(),
                    SequenceBuilder::build_head(&*tok, q, cfg.agent.head_max_len).unwrap(),
                )
            })
            .collect();

        let sep_id = tok.special().sep_id;
        let pad_id = tok.special().pad_id;

        let short_state = "Hi team, I was billed twice on invoice #88213 for my Pro subscription today and need an immediate refund before I cancel.";
        let s_ids = tok.encode(short_state).unwrap();
        let seq1 = vec![
            SequenceBuilder::assemble_from_head(
                sep_id,
                &heads[0].1,
                &s_ids,
                heads[0].0,
                cfg.agent.max_len,
                false,
            )
            .unwrap(),
        ];
        let col1 = collate_sequences(&seq1, pad_id);
        let fb_short1 = ForwardBatch {
            input_ids: &col1.input_ids,
            lens: &col1.lens,
            marker_pos: &col1.marker_pos,
            marker_mask: &col1.marker_mask,
            qtype: &col1.qtype,
            batch_size: col1.batch_size,
            seq_len: col1.seq_len,
            num_markers: col1.num_markers,
            adapter: None,
        };
        let (p50_s1, min_s1) = bench_batch(&cpu_q8, &fb_short1, 3, 15);
        println!(
            "  short_x1  (B={}, L={}): p50 = {:.2} ms, min = {:.2} ms",
            col1.batch_size, col1.seq_len, p50_s1, min_s1
        );

        let seq3: Vec<_> = heads
            .iter()
            .map(|(qt, h)| {
                SequenceBuilder::assemble_from_head(
                    sep_id,
                    h,
                    &s_ids,
                    *qt,
                    cfg.agent.max_len,
                    false,
                )
                .unwrap()
            })
            .collect();
        let col3 = collate_sequences(&seq3, pad_id);
        let fb_short3 = ForwardBatch {
            input_ids: &col3.input_ids,
            lens: &col3.lens,
            marker_pos: &col3.marker_pos,
            marker_mask: &col3.marker_mask,
            qtype: &col3.qtype,
            batch_size: col3.batch_size,
            seq_len: col3.seq_len,
            num_markers: col3.num_markers,
            adapter: None,
        };
        let (p50_s3, min_s3) = bench_batch(&cpu_q8, &fb_short3, 3, 15);
        println!(
            "  short_x3  (B={}, L={}): p50 = {:.2} ms, min = {:.2} ms ({:.1} q/s)",
            col3.batch_size,
            col3.seq_len,
            p50_s3,
            min_s3,
            3000.0 / p50_s3
        );

        let long_state = short_state.repeat(25);
        let l_ids = tok.encode(&long_state).unwrap();
        let seql3: Vec<_> = heads
            .iter()
            .map(|(qt, h)| {
                SequenceBuilder::assemble_from_head(
                    sep_id,
                    h,
                    &l_ids,
                    *qt,
                    cfg.agent.max_len,
                    false,
                )
                .unwrap()
            })
            .collect();
        let coll3 = collate_sequences(&seql3, pad_id);
        let fb_long3 = ForwardBatch {
            input_ids: &coll3.input_ids,
            lens: &coll3.lens,
            marker_pos: &coll3.marker_pos,
            marker_mask: &coll3.marker_mask,
            qtype: &coll3.qtype,
            batch_size: coll3.batch_size,
            seq_len: coll3.seq_len,
            num_markers: coll3.num_markers,
            adapter: None,
        };
        let (p50_l3, min_l3) = bench_batch(&cpu_q8, &fb_long3, 1, 3);
        println!(
            "  long_x3   (B={}, L={}): p50 = {:.2} ms, min = {:.2} ms",
            coll3.batch_size, coll3.seq_len, p50_l3, min_l3
        );
    }
}
