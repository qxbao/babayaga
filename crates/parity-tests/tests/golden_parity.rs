//! Golden parity against the upstream Python reference.
//!
//! These need the real checkpoint, so they are `#[ignore]`d in `cargo test`; run them with
//! `make parity` (which runs `cargo test -p parity-tests -- --ignored`).

use laya_core::{ModelRunner, PredictOptions, QuantFormat, QuestionSet, SequenceBuilder};
use parity_tests::*;
use serde_json::Value;

const CHECKPOINT: &str = "multilingual";

/// fp32 answers are rounded to 4 decimals by both sides; allow a couple of ulps of that plus fp32
/// accumulation-order drift.
const FP32_TOL: f64 = 2e-3;

fn report_scope() -> (Vec<(Case, Budgets)>, Vec<(String, String)>) {
    let mut ok = Vec::new();
    let mut skipped = Vec::new();
    for case in cases(CHECKPOINT) {
        match single_state_scope(&case) {
            Ok(b) => ok.push((case, b)),
            Err(why) => skipped.push((case.name, why)),
        }
    }
    (ok, skipped)
}

#[test]
#[ignore = "needs models/multilingual; run `make parity`"]
fn tokenizer_matches_python() {
    let model = load_model(CHECKPOINT);
    let probe = read_json(&golden_dir(CHECKPOINT).join("tokenizer_probe.json"));
    let mut failures = Vec::new();
    let entries = probe.as_array().expect("tokenizer_probe is a list");
    for entry in entries {
        let text = entry["text"].as_str().unwrap();
        let expected: Vec<u32> = entry["input_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let got = model.tokenizer.encode(text).unwrap();
        if got != expected {
            failures.push(format!("{text:?}: expected {expected:?}, got {got:?}"));
        }
    }
    println!(
        "tokenizer: {}/{} match",
        entries.len() - failures.len(),
        entries.len()
    );
    assert!(
        failures.is_empty(),
        "tokenizer mismatches:\n{}",
        failures.join("\n")
    );
}

#[test]
#[ignore = "needs models/multilingual; run `make parity`"]
fn sequences_match_python() {
    let model = load_model(CHECKPOINT);
    let (in_scope, skipped) = report_scope();
    let special = model.tokenizer.special().clone();
    let mut failures = Vec::new();
    let mut checked = 0usize;

    for (case, budgets) in &in_scope {
        let max_len = budgets.max_len.unwrap_or(model.config.agent.max_len);
        let head_max_len = budgets
            .head_max_len
            .unwrap_or(model.config.agent.head_max_len)
            .min(max_len);
        let qset = QuestionSet::from_json(&case.json["questions"]).unwrap();
        let state_ids =
            SequenceBuilder::encode_state(model.tokenizer.as_ref(), &case.json["state"]).unwrap();

        for pq in case.json["per_question"].as_array().unwrap() {
            let qid = pq["id"].as_str().unwrap();
            let q = &qset.items[qid];
            let head =
                SequenceBuilder::build_head(model.tokenizer.as_ref(), q, head_max_len).unwrap();
            let built = SequenceBuilder::assemble_from_head(
                special.sep_id,
                &head,
                &state_ids,
                q.question_type(),
                max_len,
                false,
            )
            .unwrap();
            let ids: Vec<u64> = built.ids.iter().map(|&x| x as u64).collect();
            let markers: Vec<u64> = built.markers.iter().map(|&x| x as u64).collect();
            let exp_ids: Vec<u64> = pq["input_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
            let exp_markers: Vec<u64> = pq["markers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
            if ids != exp_ids {
                let first = ids.iter().zip(&exp_ids).position(|(a, b)| a != b);
                failures.push(format!(
                    "{}/{qid}: input_ids differ (len {} vs {}, first diff at {first:?})",
                    case.name,
                    ids.len(),
                    exp_ids.len()
                ));
            }
            if markers != exp_markers {
                failures.push(format!(
                    "{}/{qid}: markers {markers:?} != {exp_markers:?}",
                    case.name
                ));
            }
            checked += 1;
        }
    }

    println!(
        "sequences: {checked} question sequences in {} cases checked, {} cases out of scope",
        in_scope.len(),
        skipped.len()
    );
    assert!(
        failures.is_empty(),
        "sequence mismatches:\n{}",
        failures.join("\n")
    );
}

fn predict_all(quant: QuantFormat) -> Vec<(String, Value, Value)> {
    let model = load_model(CHECKPOINT);
    let backend = cpu_backend(&model, quant);
    let runner = ModelRunner::new(
        CHECKPOINT,
        model.config.clone(),
        model.tokenizer.clone(),
        backend,
        256,
    );
    let (in_scope, _) = report_scope();
    in_scope
        .iter()
        .map(|(case, b)| {
            let opts = PredictOptions {
                max_len: b.max_len,
                head_max_len: b.head_max_len,
                ..PredictOptions::default()
            };
            let got = runner
                .predict_single(&case.json["state"], &case.json["questions"], None, &opts)
                .unwrap_or_else(|e| panic!("{}: {e}", case.name));
            (
                case.name.clone(),
                case.json["result"]["answers"].clone(),
                got["answers"].clone(),
            )
        })
        .collect()
}

#[test]
#[ignore = "needs models/multilingual; run `make parity`"]
fn fp32_answers_match_python() {
    let results = predict_all(QuantFormat::Fp32);
    let mut failures = Vec::new();
    let mut worst = 0.0f64;
    for (name, expected, got) in &results {
        worst = worst.max(max_abs_diff(expected, got));
        let mut diffs = Vec::new();
        diff_json(name, expected, got, FP32_TOL, &mut diffs);
        failures.extend(diffs);
    }
    println!(
        "fp32: {} cases, worst |d| = {worst:.2e} (tolerance {FP32_TOL:.0e})",
        results.len()
    );
    assert!(
        failures.is_empty(),
        "fp32 answer mismatches:\n{}",
        failures.join("\n")
    );
}

/// q8_0 is lossy, so this reports drift and only fails when a choice label changes on more than
/// a tenth of the choice answers.
#[test]
#[ignore = "needs models/multilingual; run `make parity`"]
fn q8_0_answers_track_python() {
    let results = predict_all(QuantFormat::Q8_0);
    let (mut choices, mut flipped, mut worst) = (0usize, Vec::new(), 0.0f64);
    for (name, expected, got) in &results {
        worst = worst.max(max_abs_diff(expected, got));
        for (qid, ans) in expected.as_object().unwrap() {
            if let Some(c) = ans.get("choice") {
                choices += 1;
                if got[qid].get("choice") != Some(c) {
                    flipped.push(format!("{name}/{qid}: {c} -> {}", got[qid]["choice"]));
                }
            }
        }
    }
    println!(
        "q8_0: {} cases, {}/{choices} choice labels changed, worst |d| = {worst:.2e}",
        results.len(),
        flipped.len()
    );
    for f in &flipped {
        println!("  {f}");
    }
    assert!(
        flipped.len() * 10 <= choices,
        "q8_0 changed {} of {choices} choice labels",
        flipped.len()
    );
}
