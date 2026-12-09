//! Post-hoc temperature calibration, in Rust, following upstream `laya/calibrate.py`.
//!
//! Calibration changes no weights. It fits one temperature `T` per question type (and per
//! `temp_bucket`, given enough data) so that `softmax(z / T)` matches how often answers are
//! right, by minimising the mean negative log-likelihood of labelled answers. The result is a
//! calibration-only adapter (`adapter_config.json` with temperatures and no tensors), or new
//! temperatures written into an existing LoRA adapter's config.
//!
//! Semantics shared with upstream:
//! - the objective is the soft-target NLL `-sum_j t_j log softmax(z / T)_j`, so `gold`
//!   probabilities and fractional score levels are used as given;
//! - `T` is searched on `log T`, `LOG_T_MARGIN` e-folds beyond `[TEMP_MIN, TEMP_MAX]`, then
//!   clamped into that band (a clamp is reported, since the bound alone cannot say whether the
//!   optimum was the bound or beyond it);
//! - a type-level temperature needs `MIN_TYPE_N` samples, a per-bucket one `MIN_BUCKET_N`;
//!   below the floor the current temperature is kept.
//!
//! Upstream optimises with LBFGS; this uses golden-section search, which finds the same minimum
//! because the NLL is convex in `1/T` and therefore unimodal in `log T`.

use std::collections::BTreeMap;

use indexmap::IndexMap;
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::answers::{ModelRunner, PredictOptions, effective_temperature, tempered_probabilities};
use crate::config::{TEMP_MAX, TEMP_MIN, clamp_temperature, temp_bucket};
use crate::error::{LayaError, Result};
use crate::lora::LoraAdapter;
use crate::sequence::{Question, QuestionSet, QuestionType};

/// Per-bucket floor, as upstream `MIN_BUCKET_N`.
pub const MIN_BUCKET_N: usize = 2000;
/// Type-level floor, as upstream `MIN_TYPE_N`.
pub const MIN_TYPE_N: usize = 10;
/// Search margin in e-folds outside `[TEMP_MIN, TEMP_MAX]`, as upstream `LOG_T_MARGIN`.
pub const LOG_T_MARGIN: f64 = 10.0;
/// Bins for expected calibration error.
pub const ECE_BINS: usize = 15;

/// One labelled question: its raw option logits and the target distribution over options.
#[derive(Debug, Clone)]
pub struct Sample {
    pub qtype: QuestionType,
    pub bucket: String,
    pub logits: Vec<f32>,
    pub target: Vec<f64>,
    /// Temperature serving applies today (adapter override, else checkpoint config).
    pub current_temperature: f64,
    /// Whether this sample belongs to the held-out evaluation split.
    pub holdout: bool,
}

/// Samples read from a dataset, plus what could not be used and why.
#[derive(Debug, Default)]
pub struct Collected {
    pub samples: Vec<Sample>,
    pub rows: usize,
    pub unlabelled_questions: usize,
}

/// Text form of a JSON label as Python's `str()` would give it, for matching against keys.
fn label_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        other => other.to_string(),
    }
}

/// Target distribution for `q` from a row's `gold` (probabilities) or `expected` (one answer),
/// following upstream `target_from_gold` / `target_from_expected`.
///
/// Score levels are labelled by index (a number, or its string). Returns `Ok(None)` when the row
/// does not label `qid`.
pub fn target_for(q: &Question, qid: &str, row: &Value) -> Result<Option<Vec<f64>>> {
    let k = q.option_count();
    let bad = |msg: String| LayaError::InvalidQuestion(format!("label for '{qid}': {msg}"));
    let gold = row
        .get("gold")
        .and_then(|g| g.get(qid))
        .filter(|g| !g.is_null());
    let expected = row
        .get("expected")
        .and_then(|e| e.get(qid))
        .filter(|e| !e.is_null());

    if let Some(gold) = gold {
        let probs = gold
            .get("probabilities")
            .and_then(Value::as_object)
            .ok_or_else(|| bad("gold needs a 'probabilities' object".into()))?;
        let get = |key: &str, default: f64| -> Result<f64> {
            match probs.get(key) {
                None => Ok(default),
                Some(v) => v
                    .as_f64()
                    .filter(|p| p.is_finite() && *p >= 0.0)
                    .ok_or_else(|| bad(format!("probability for '{key}' must be a number >= 0"))),
            }
        };
        let mut t: Vec<f64> = match q {
            Question::Choice { options, .. } => options
                .iter()
                .map(|(label, _)| get(label, 0.0))
                .collect::<Result<_>>()?,
            Question::Noul { .. } => vec![get("false", 0.5)?, get("true", 0.5)?],
            Question::Score { .. } => (0..k)
                .map(|i| get(&i.to_string(), 0.0))
                .collect::<Result<_>>()?,
        };
        let sum: f64 = t.iter().sum();
        if sum > 0.0 {
            t.iter_mut().for_each(|p| *p /= sum);
        } else {
            t = vec![1.0 / k as f64; k];
        }
        return Ok(Some(t));
    }

    let Some(ans) = expected else {
        return Ok(None);
    };
    if ans.as_str().is_some_and(|s| s.trim().is_empty()) {
        return Err(bad("empty label".into()));
    }
    let mut t = vec![0.0; k];
    match q {
        Question::Choice { options, .. } => {
            let want = label_str(ans);
            let idx = options
                .iter()
                .position(|(label, _)| *label == want)
                .ok_or_else(|| {
                    let labels: Vec<&str> = options.iter().map(|(l, _)| l.as_str()).collect();
                    bad(format!("'{want}' is not one of {labels:?}"))
                })?;
            t[idx] = 1.0;
        }
        Question::Noul { .. } => {
            let yes = match ans {
                Value::Bool(b) => Some(*b),
                Value::Number(n) => match n.as_f64() {
                    Some(x) if x == 1.0 => Some(true),
                    Some(x) if x == 0.0 => Some(false),
                    _ => None,
                },
                Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                    "true" | "1" | "yes" => Some(true),
                    "false" | "0" | "no" => Some(false),
                    _ => None,
                },
                _ => None,
            }
            .ok_or_else(|| bad(format!("noul answer must be true/false, got {ans}")))?;
            t[usize::from(yes)] = 1.0;
        }
        Question::Score { .. } => {
            // Score `criteria` is an array here, so levels are named by index ("0", "1", ...).
            let level = match ans {
                Value::Number(n) => n.as_f64(),
                Value::String(s) => s.trim().parse::<f64>().ok(),
                _ => None,
            }
            .filter(|x| x.is_finite())
            .ok_or_else(|| bad(format!("{ans} is not a score level 0..={}", k - 1)))?;
            if !(0.0..=(k - 1) as f64).contains(&level) {
                return Err(bad(format!("score {level} out of bounds [0, {}]", k - 1)));
            }
            // A fractional level splits its weight between the two neighbours, as upstream.
            let lo = level.floor() as usize;
            let frac = level - lo as f64;
            t[lo] += 1.0 - frac;
            if frac > 0.0 {
                t[lo + 1] += frac;
            }
        }
    }
    Ok(Some(t))
}

/// Deterministic split: row `i` is held out when a seeded hash of `i` falls under `frac`.
pub fn is_holdout(i: usize, frac: f64, seed: u64) -> bool {
    if frac <= 0.0 {
        return false;
    }
    let mut z = (i as u64)
        .wrapping_add(seed)
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z as f64 / u64::MAX as f64) < frac
}

/// Runs every labelled row through `runner` (with `adapter`, as serving would) and collects
/// one [`Sample`] per labelled question.
///
/// Rows are JSON objects with `state`, `questions` and `expected` or `gold`, the format
/// upstream `laya-train` reads. Rows sharing a question set are batched together.
pub fn collect_samples(
    runner: &ModelRunner,
    rows: &[Value],
    adapter: Option<&LoraAdapter>,
    lang: Option<&str>,
    holdout_frac: f64,
    seed: u64,
    batch_size: usize,
) -> Result<Collected> {
    let mut groups: IndexMap<String, Vec<usize>> = IndexMap::new();
    for (i, row) in rows.iter().enumerate() {
        let qs = row.get("questions").ok_or_else(|| {
            LayaError::InvalidQuestion(format!("row {}: missing 'questions'", i + 1))
        })?;
        if row.get("state").is_none() {
            return Err(LayaError::InvalidQuestion(format!(
                "row {}: missing 'state'",
                i + 1
            )));
        }
        groups
            .entry(serde_json::to_string(qs)?)
            .or_default()
            .push(i);
    }

    let opts = PredictOptions {
        lang: lang.map(str::to_string),
        ..PredictOptions::default()
    };
    let mut out = Collected {
        rows: rows.len(),
        ..Collected::default()
    };
    for (_, idxs) in groups {
        let questions = &rows[idxs[0]]["questions"];
        let qset = QuestionSet::from_json(questions)?;
        for chunk in idxs.chunks(batch_size.max(1)) {
            let states: Vec<Value> = chunk.iter().map(|&i| rows[i]["state"].clone()).collect();
            let fw = runner.forward_states(&states, questions, adapter, &opts)?;
            let q_count = qset.items.len();
            for (s, &row_idx) in chunk.iter().enumerate() {
                for (qi, (qid, q)) in qset.items.iter().enumerate() {
                    let Some(target) = target_for(q, qid, &rows[row_idx]).map_err(|e| {
                        LayaError::InvalidQuestion(format!("row {}: {e}", row_idx + 1))
                    })?
                    else {
                        out.unlabelled_questions += 1;
                        continue;
                    };
                    let k = q.option_count();
                    let r = s * q_count + qi;
                    let logits = fw.logits[r * fw.num_markers..r * fw.num_markers + k].to_vec();
                    out.samples.push(Sample {
                        qtype: q.question_type(),
                        bucket: temp_bucket(q.question_type(), k),
                        logits,
                        target,
                        current_temperature: effective_temperature(
                            &runner.config.agent,
                            adapter,
                            q.question_type(),
                            k,
                            lang,
                        ),
                        holdout: is_holdout(row_idx, holdout_frac, seed),
                    });
                }
            }
        }
    }
    Ok(out)
}

/// Mean soft-target NLL of `samples` at temperature `t`.
pub fn nll(samples: &[&Sample], t: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0;
    for s in samples {
        let p = tempered_probabilities(&s.logits, s.logits.len(), t);
        for (pj, tj) in p.iter().zip(&s.target) {
            if *tj > 0.0 {
                sum -= tj * pj.max(1e-300).ln();
            }
        }
    }
    sum / samples.len() as f64
}

/// NLL-optimal temperature before clamping (golden-section search on `log T`).
pub fn fit_unclamped(samples: &[&Sample]) -> f64 {
    let (mut a, mut b) = (TEMP_MIN.ln() - LOG_T_MARGIN, TEMP_MAX.ln() + LOG_T_MARGIN);
    let phi = (5f64.sqrt() - 1.0) / 2.0;
    let f = |u: f64| nll(samples, u.exp());
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let (mut fc, mut fd) = (f(c), f(d));
    while b - a > 1e-7 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = f(d);
        }
    }
    ((a + b) / 2.0).exp()
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct FitOptions {
    pub min_type_n: usize,
    pub min_bucket_n: usize,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            min_type_n: MIN_TYPE_N,
            min_bucket_n: MIN_BUCKET_N,
        }
    }
}

/// A clamp that moved a fitted value.
#[derive(Debug, Clone, Serialize)]
pub struct Clamped {
    pub key: String,
    pub fitted: f64,
    pub applied: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Fitted {
    /// Per question type `[choice, score, noul]`; types below the floor keep their current value.
    pub temperature: [f64; 3],
    /// Which entries of `temperature` were fitted (rather than kept).
    pub fitted_types: [bool; 3],
    pub temperature_by_options: BTreeMap<String, f64>,
    pub clamped: Vec<Clamped>,
    pub samples_by_type: [usize; 3],
    pub samples_by_bucket: BTreeMap<String, usize>,
}

impl Fitted {
    /// Temperature this fit gives a sample (bucket first, then its type).
    pub fn temperature_for(&self, s: &Sample) -> f64 {
        self.temperature_by_options
            .get(&s.bucket)
            .copied()
            .unwrap_or(self.temperature[s.qtype as usize])
    }
}

fn fit_clamped(key: &str, group: &[&Sample], clamped: &mut Vec<Clamped>) -> f64 {
    let raw = fit_unclamped(group);
    let applied = clamp_temperature(raw);
    if (applied - raw).abs() > 1e-9 {
        clamped.push(Clamped {
            key: key.to_string(),
            fitted: raw,
            applied,
        });
    }
    applied
}

/// Fits temperatures on `samples` (callers pass the training split).
///
/// `current` holds the per-type temperatures to keep for any type below `min_type_n`.
pub fn fit(samples: &[&Sample], current: [f64; 3], opts: FitOptions) -> Fitted {
    let mut out = Fitted {
        temperature: current,
        fitted_types: [false; 3],
        temperature_by_options: BTreeMap::new(),
        clamped: Vec::new(),
        samples_by_type: [0; 3],
        samples_by_bucket: BTreeMap::new(),
    };
    for qt in [
        QuestionType::Choice,
        QuestionType::Score,
        QuestionType::Noul,
    ] {
        let group: Vec<&Sample> = samples.iter().copied().filter(|s| s.qtype == qt).collect();
        out.samples_by_type[qt as usize] = group.len();
        if group.len() >= opts.min_type_n.max(1) {
            out.temperature[qt as usize] = fit_clamped(qt.as_str(), &group, &mut out.clamped);
            out.fitted_types[qt as usize] = true;
        }
    }
    let mut buckets: BTreeMap<&str, Vec<&Sample>> = BTreeMap::new();
    for s in samples {
        buckets.entry(s.bucket.as_str()).or_default().push(s);
    }
    for (key, group) in buckets {
        out.samples_by_bucket.insert(key.to_string(), group.len());
        if group.len() >= opts.min_bucket_n.max(1) {
            let t = fit_clamped(key, &group, &mut out.clamped);
            out.temperature_by_options.insert(key.to_string(), t);
        }
    }
    out
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Metrics {
    pub n: usize,
    pub accuracy: f64,
    pub nll: f64,
    pub ece: f64,
    pub mean_confidence: f64,
}

fn argmax(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .fold((0, f64::NEG_INFINITY), |best, (i, &x)| {
            if x > best.1 { (i, x) } else { best }
        })
        .0
}

/// Accuracy, NLL, 15-bin ECE and mean top-1 confidence of `samples` under `temp_for`.
pub fn evaluate(samples: &[&Sample], temp_for: impl Fn(&Sample) -> f64) -> Metrics {
    let n = samples.len();
    if n == 0 {
        return Metrics {
            n,
            accuracy: 0.0,
            nll: 0.0,
            ece: 0.0,
            mean_confidence: 0.0,
        };
    }
    let mut bins = vec![(0usize, 0.0f64, 0.0f64); ECE_BINS];
    let (mut correct, mut nll_sum, mut conf_sum) = (0usize, 0.0, 0.0);
    for s in samples {
        let t = temp_for(s);
        let p = tempered_probabilities(&s.logits, s.logits.len(), t);
        let pred = argmax(&p);
        let ok = pred == argmax(&s.target);
        let conf = p[pred];
        correct += usize::from(ok);
        conf_sum += conf;
        for (pj, tj) in p.iter().zip(&s.target) {
            if *tj > 0.0 {
                nll_sum -= tj * pj.max(1e-300).ln();
            }
        }
        let b = ((conf * ECE_BINS as f64) as usize).min(ECE_BINS - 1);
        bins[b].0 += 1;
        bins[b].1 += conf;
        bins[b].2 += f64::from(u8::from(ok));
    }
    let ece = bins
        .iter()
        .filter(|(c, _, _)| *c > 0)
        .map(|(c, conf, acc)| (*c as f64 / n as f64) * ((acc - conf) / *c as f64).abs())
        .sum();
    Metrics {
        n,
        accuracy: correct as f64 / n as f64,
        nll: nll_sum / n as f64,
        ece,
        mean_confidence: conf_sum / n as f64,
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Threshold {
    pub min_confidence: f64,
    /// Share of samples answered at this threshold.
    pub coverage: f64,
    /// Accuracy among answered samples.
    pub accuracy: f64,
}

/// Lowest `min_confidence` at which answered samples are wrong at most `target_error` of the
/// time, with at least `min_answered` answered. `None` when no threshold reaches it.
pub fn recommend_min_confidence(
    samples: &[&Sample],
    temp_for: impl Fn(&Sample) -> f64,
    target_error: f64,
    min_answered: usize,
) -> Option<Threshold> {
    let mut scored: Vec<(f64, bool)> = samples
        .iter()
        .map(|s| {
            let p = tempered_probabilities(&s.logits, s.logits.len(), temp_for(s));
            let pred = argmax(&p);
            (p[pred], pred == argmax(&s.target))
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut best = None;
    let mut correct = 0usize;
    for (i, &(conf, ok)) in scored.iter().enumerate() {
        correct += usize::from(ok);
        let answered = i + 1;
        // Only cut between distinct confidences, so the threshold admits exactly `answered`.
        if scored.get(i + 1).is_some_and(|next| next.0 == conf) {
            continue;
        }
        let acc = correct as f64 / answered as f64;
        if answered >= min_answered && 1.0 - acc <= target_error {
            best = Some(Threshold {
                min_confidence: conf,
                coverage: answered as f64 / scored.len() as f64,
                accuracy: acc,
            });
        }
    }
    best
}

/// Writes a fit into an adapter config object, preserving every other key.
///
/// Without `lang` the fit replaces `temperature` and `temperature_by_options`; with `lang` it
/// goes to `lang_temperatures[lang]` only, so other languages keep their current temperatures.
/// Only fitted types are written for a language entry; global `temperature` always carries all
/// three (unfitted ones at their current value).
pub fn apply_to_adapter_config(cfg: &mut Map<String, Value>, fitted: &Fitted, lang: Option<&str>) {
    let by_options: Map<String, Value> = fitted
        .temperature_by_options
        .iter()
        .map(|(k, v)| (k.clone(), json!(v)))
        .collect();
    match lang.map(str::trim).filter(|l| !l.is_empty()) {
        None => {
            cfg.insert("temperature".into(), json!(fitted.temperature));
            cfg.insert("temperature_by_options".into(), Value::Object(by_options));
        }
        Some(l) => {
            let langs = cfg
                .entry("lang_temperatures")
                .or_insert_with(|| Value::Object(Map::new()));
            if !langs.is_object() {
                *langs = Value::Object(Map::new());
            }
            langs.as_object_mut().unwrap().insert(
                l.to_ascii_lowercase(),
                json!({
                    "temperature": fitted.temperature,
                    "temperature_by_options": by_options,
                }),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(logits: &[f32], target: usize, holdout: bool) -> Sample {
        let mut t = vec![0.0; logits.len()];
        t[target] = 1.0;
        Sample {
            qtype: QuestionType::Choice,
            bucket: temp_bucket(QuestionType::Choice, logits.len()),
            logits: logits.to_vec(),
            target: t,
            current_temperature: 1.0,
            holdout,
        }
    }

    #[test]
    fn overconfident_logits_fit_a_temperature_above_one() {
        // Very confident logits that are right only 60% of the time.
        let mut v = Vec::new();
        for i in 0..100 {
            let right = i % 5 < 3;
            v.push(sample(&[6.0, 0.0, 0.0], if right { 0 } else { 1 }, false));
        }
        let refs: Vec<&Sample> = v.iter().collect();
        let t = fit_unclamped(&refs);
        // Optimum: softmax(6/T)[0] = 0.6, i.e. T = 6 / ln(0.6 / 0.2) = 5.46.
        assert!((t - 6.0 / (0.6f64 / 0.2).ln()).abs() < 1e-3, "t = {t}");
        let f = fit(&refs, [1.0; 3], FitOptions::default());
        assert_eq!(f.temperature[0], TEMP_MAX);
        assert_eq!(f.clamped.len(), 1);
        assert!(f.temperature_by_options.is_empty(), "bucket floor is 2000");
        let before = evaluate(&refs, |_| 1.0);
        let after = evaluate(&refs, |s| f.temperature_for(s));
        assert!(after.nll < before.nll && after.ece < before.ece);
    }

    #[test]
    fn underconfident_logits_fit_a_temperature_below_one() {
        let v: Vec<Sample> = (0..50).map(|_| sample(&[1.0, 0.0], 0, false)).collect();
        let refs: Vec<&Sample> = v.iter().collect();
        assert_eq!(
            fit(&refs, [1.0; 3], FitOptions::default()).temperature[0],
            TEMP_MIN
        );
    }

    #[test]
    fn targets_follow_upstream_label_rules() {
        let raw = json!({"type": "score", "instructions": "x", "criteria": ["a", "b", "c"]});
        let q = Question::from_json("s", &raw).unwrap();
        let tf = |row: Value| target_for(&q, "s", &row).unwrap();
        assert_eq!(
            tf(json!({"expected": {"s": 1.25}})).unwrap(),
            vec![0.0, 0.75, 0.25]
        );
        assert_eq!(
            tf(json!({"expected": {"s": "2"}})).unwrap(),
            vec![0.0, 0.0, 1.0]
        );
        let g = json!({"gold": {"s": {"probabilities": {"0": 1.0, "2": 3.0}}}});
        assert_eq!(tf(g).unwrap(), vec![0.25, 0.0, 0.75]);
        let z = json!({"gold": {"s": {"probabilities": {}}}});
        assert_eq!(tf(z).unwrap(), vec![1.0 / 3.0; 3]);
        assert!(tf(json!({"expected": {}})).is_none());
        assert!(target_for(&q, "s", &json!({"expected": {"s": 3}})).is_err());

        let nraw = json!({"type": "noul", "instructions": "x"});
        let n = Question::from_json("n", &nraw).unwrap();
        for (ans, want) in [(json!(true), 1), (json!("no"), 0), (json!(1), 1)] {
            let t = target_for(&n, "n", &json!({"expected": {"n": ans}}))
                .unwrap()
                .unwrap();
            assert_eq!(t[want], 1.0);
        }
        let half = json!({"gold": {"n": {"probabilities": {"true": 0.5}}}});
        assert_eq!(target_for(&n, "n", &half).unwrap().unwrap(), vec![0.5, 0.5]);
    }

    #[test]
    fn threshold_reaches_target_error() {
        let mut v = Vec::new();
        for i in 0..40 {
            v.push(sample(&[4.0, 0.0], 0, false)); // confident, right
            if i % 2 == 0 {
                v.push(sample(&[0.5, 0.0], 1, false)); // unsure, wrong
            }
        }
        let refs: Vec<&Sample> = v.iter().collect();
        let th = recommend_min_confidence(&refs, |_| 1.0, 0.05, 10).unwrap();
        assert!(th.accuracy >= 0.95 && th.min_confidence > 0.9);
    }

    #[test]
    fn lang_fit_goes_to_lang_entry_only() {
        let f = Fitted {
            temperature: [1.5, 1.0, 2.0],
            fitted_types: [true, false, true],
            temperature_by_options: BTreeMap::new(),
            clamped: vec![],
            samples_by_type: [10, 0, 10],
            samples_by_bucket: BTreeMap::new(),
        };
        let mut cfg = Map::new();
        cfg.insert("r".into(), json!(8));
        apply_to_adapter_config(&mut cfg, &f, Some("VI"));
        assert_eq!(cfg["r"], json!(8));
        assert!(cfg.get("temperature").is_none());
        assert_eq!(
            cfg["lang_temperatures"]["vi"]["temperature"],
            json!([1.5, 1.0, 2.0])
        );
    }
}
