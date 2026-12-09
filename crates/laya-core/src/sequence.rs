//! Typed question parsing, Python-identical JSON state/criterion serialization, bounded LRU
//! question-head token cache, and `ForwardBatch`-ready sequence collation.

use crate::error::{LayaError, Result};
use crate::tokenizer::LayaTokenizer;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::sync::Mutex;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QuestionType {
    Choice = 0,
    Score = 1,
    Noul = 2,
}

impl QuestionType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Choice => "choice",
            Self::Score => "score",
            Self::Noul => "noul",
        }
    }
}

#[derive(Debug, Clone)]
pub enum Question {
    Choice {
        instructions: Value,
        options: Vec<(String, Value)>,
    },
    Score {
        instructions: Value,
        levels: Vec<Value>,
    },
    Noul {
        instructions: Value,
        if_false: Value,
        if_true: Value,
    },
}

impl Question {
    pub fn question_type(&self) -> QuestionType {
        match self {
            Self::Choice { .. } => QuestionType::Choice,
            Self::Score { .. } => QuestionType::Score,
            Self::Noul { .. } => QuestionType::Noul,
        }
    }

    pub fn option_count(&self) -> usize {
        match self {
            Self::Choice { options, .. } => options.len(),
            Self::Score { levels, .. } => levels.len(),
            Self::Noul { .. } => 2,
        }
    }

    pub fn instructions(&self) -> &Value {
        match self {
            Self::Choice { instructions, .. }
            | Self::Score { instructions, .. }
            | Self::Noul { instructions, .. } => instructions,
        }
    }

    /// Parse one question definition from a `/v1/systemone` JSON entry (`qid`, `question_obj`).
    pub fn from_json(qid: &str, v: &Value) -> Result<Self> {
        let obj = v.as_object().ok_or_else(|| {
            LayaError::InvalidQuestion(format!("question '{qid}': definition must be an object"))
        })?;
        let qtype = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
            LayaError::InvalidQuestion(format!(
                "question '{qid}': missing string 'type' ('choice', 'score', or 'noul')"
            ))
        })?;
        let instructions = obj.get("instructions").cloned().unwrap_or(Value::String(String::new()));
        if matches!(instructions, Value::Null) {
            return Err(LayaError::InvalidQuestion(format!(
                "question '{qid}': 'instructions' cannot be null"
            )));
        }

        match qtype {
            "choice" => {
                let crit = obj
                    .get("criteria")
                    .or_else(|| obj.get("options"))
                    .ok_or_else(|| {
                        LayaError::InvalidQuestion(format!(
                            "question '{qid}': a choice question requires 'criteria' or 'options'"
                        ))
                    })?;
                let mut options: Vec<(String, Value)> = Vec::new();
                let mut seen = HashSet::new();
                match crit {
                    Value::Object(map) => {
                        for (label, desc) in map {
                            if label.trim().is_empty() {
                                return Err(LayaError::InvalidQuestion(format!(
                                    "question '{qid}': choice label cannot be empty"
                                )));
                            }
                            if !seen.insert(label.clone()) {
                                return Err(LayaError::InvalidQuestion(format!(
                                    "question '{qid}': duplicate choice label '{label}'"
                                )));
                            }
                            options.push((label.clone(), desc.clone()));
                        }
                    }
                    Value::Array(arr) => {
                        for item in arr {
                            let label = match item {
                                Value::String(s) => s.clone(),
                                Value::Number(n) => n.to_string(),
                                Value::Bool(b) => (if *b { "True" } else { "False" }).to_string(),
                                _ => {
                                    return Err(LayaError::InvalidQuestion(format!(
                                        "question '{qid}': choice array items must be scalar labels"
                                    )));
                                }
                            };
                            if label.trim().is_empty() {
                                return Err(LayaError::InvalidQuestion(format!(
                                    "question '{qid}': choice label cannot be empty"
                                )));
                            }
                            if !seen.insert(label.clone()) {
                                return Err(LayaError::InvalidQuestion(format!(
                                    "question '{qid}': duplicate choice label '{label}'"
                                )));
                            }
                            options.push((label, Value::Null));
                        }
                    }
                    _ => {
                        return Err(LayaError::InvalidQuestion(format!(
                            "question '{qid}': 'criteria' must be an object or array"
                        )));
                    }
                }
                if options.is_empty() {
                    return Err(LayaError::InvalidQuestion(format!(
                        "question '{qid}': a choice question needs at least one criterion"
                    )));
                }
                Ok(Self::Choice {
                    instructions,
                    options,
                })
            }
            "score" => {
                let crit = obj
                    .get("criteria")
                    .or_else(|| obj.get("levels"))
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        LayaError::InvalidQuestion(format!(
                            "question '{qid}': a score question requires a 'criteria' array"
                        ))
                    })?;
                if crit.is_empty() {
                    return Err(LayaError::InvalidQuestion(format!(
                        "question '{qid}': a score question needs at least one level"
                    )));
                }
                if let Some(null_idx) = crit.iter().position(Value::is_null) {
                    return Err(LayaError::InvalidQuestion(format!(
                        "score question '{qid}' has a null level at index {null_idx}; give every level a description"
                    )));
                }
                Ok(Self::Score {
                    instructions,
                    levels: crit.clone(),
                })
            }
            "noul" => {
                // Upstream (`Agent._to_internal`) reads only `criteria.false` / `criteria.true`,
                // keys lower-cased, and ignores `if_false` / `if_true`. Accepting those here
                // would render options that training never saw, so they are refused instead.
                let crit_obj = obj.get("criteria").and_then(Value::as_object);
                if obj.contains_key("if_false")
                    || obj.contains_key("if_true")
                    || crit_obj.is_some_and(|m| m.contains_key("if_false") || m.contains_key("if_true"))
                {
                    return Err(LayaError::InvalidQuestion(format!(
                        "question '{qid}': write noul option texts as \"criteria\": {{\"false\": ..., \"true\": ...}}; \
                         'if_false' / 'if_true' are not part of the Laya schema"
                    )));
                }
                let (if_false, if_true) = match obj.get("criteria") {
                    None | Some(Value::Null) => (Value::Null, Value::Null),
                    Some(Value::Object(m)) => {
                        let (mut f, mut t) = (Value::Null, Value::Null);
                        for (k, v) in m {
                            match k.to_lowercase().as_str() {
                                "false" => f = v.clone(),
                                "true" => t = v.clone(),
                                _ => {}
                            }
                        }
                        (f, t)
                    }
                    Some(_) => {
                        return Err(LayaError::InvalidQuestion(format!(
                            "question '{qid}': noul 'criteria' must be an object or null"
                        )));
                    }
                };
                Ok(Self::Noul {
                    instructions,
                    if_false,
                    if_true,
                })
            }
            other => Err(LayaError::InvalidQuestion(format!(
                "question '{qid}': unknown question type '{other}'"
            ))),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct QuestionSet {
    pub items: IndexMap<String, Question>,
}

impl QuestionSet {
    pub fn from_json(v: &Value) -> Result<Self> {
        let obj = v.as_object().ok_or_else(|| {
            LayaError::InvalidQuestion("'questions' must be a JSON object".into())
        })?;
        if obj.is_empty() {
            return Err(LayaError::InvalidQuestion(
                "'questions' must contain at least one question".into(),
            ));
        }
        let mut items = IndexMap::with_capacity(obj.len());
        for (qid, qval) in obj {
            items.insert(qid.clone(), Question::from_json(qid, qval)?);
        }
        Ok(Self { items })
    }
}

// ---------------------------------------------------------------------------------------------
// Python-identical `json.dumps(..., ensure_ascii=False)` dialect
// ---------------------------------------------------------------------------------------------

pub struct PythonJson;

impl PythonJson {
    pub fn state(value: &Value) -> String {
        if let Value::String(s) = value {
            return s.clone();
        }
        Self::dumps(value)
    }

    pub fn criterion(value: &Value) -> String {
        if let Value::String(s) = value {
            return s.clone();
        }
        Self::dumps(value)
    }

    pub fn instructions(value: &Value) -> String {
        if let Value::String(s) = value {
            return s.clone();
        }
        Self::dumps(value)
    }

    pub fn dumps(value: &Value) -> String {
        let mut out = String::new();
        Self::write_value(&mut out, value);
        out
    }

    fn write_value(out: &mut String, value: &Value) {
        match value {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::String(s) => Self::write_string(out, s),
            Value::Number(n) => {
                if n.is_f64() {
                    out.push_str(&Self::repr_f64(n.as_f64().unwrap()));
                } else {
                    out.push_str(&n.to_string());
                }
            }
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    Self::write_value(out, item);
                }
                out.push(']');
            }
            Value::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    Self::write_string(out, k);
                    out.push_str(": ");
                    Self::write_value(out, v);
                }
                out.push('}');
            }
        }
    }

    fn write_string(out: &mut String, s: &str) {
        out.push('"');
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\u{8}' => out.push_str("\\b"),
                '\u{c}' => out.push_str("\\f"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
    }

    pub fn repr_f64(value: f64) -> String {
        if value.is_nan() {
            return "NaN".into();
        }
        if value.is_infinite() {
            return if value > 0.0 {
                "Infinity".into()
            } else {
                "-Infinity".into()
            };
        }
        if value == 0.0 {
            return if value.is_sign_negative() {
                "-0.0".into()
            } else {
                "0.0".into()
            };
        }
        let neg = value.is_sign_negative();
        let abs = value.abs();
        let shortest = format!("{abs:e}");
        let mant = shortest.split('e').next().unwrap();
        let n = mant.chars().filter(|&c| c != '.').count();
        let rounded = format!("{:.*e}", n - 1, abs);
        let raw = if rounded.parse::<f64>() == Ok(abs) {
            rounded
        } else {
            shortest
        };
        let e_pos = raw.find('e').unwrap();
        let exp10: i32 = raw[e_pos + 1..].parse().unwrap();
        let mut digits: String = raw[..e_pos].chars().filter(|&c| c != '.').collect();
        while digits.len() > 1 && digits.ends_with('0') {
            digits.pop();
        }
        let prefix = if neg { "-" } else { "" };
        if !(-4..16).contains(&exp10) {
            let m_str = if digits.len() == 1 {
                digits
            } else {
                format!("{}.{}", &digits[..1], &digits[1..])
            };
            let e_str = if exp10 >= 0 {
                format!("e+{exp10:02}")
            } else {
                format!("e-{:02}", -exp10)
            };
            format!("{prefix}{m_str}{e_str}")
        } else if exp10 >= 0 {
            let int_digits = (exp10 + 1) as usize;
            if digits.len() <= int_digits {
                while digits.len() < int_digits {
                    digits.push('0');
                }
                format!("{prefix}{digits}.0")
            } else {
                format!("{prefix}{}.{}", &digits[..int_digits], &digits[int_digits..])
            }
        } else {
            let zeros = (-exp10 - 1) as usize;
            format!("{prefix}0.{}{digits}", "0".repeat(zeros))
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Sequence Builder + Bounded LRU Question-Head Cache + Collation
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct CachedQuestionHead {
    pub ids: Vec<u32>,
    pub markers: Vec<usize>,
}

pub struct QuestionHeadCache {
    cap: usize,
    inner: Mutex<IndexMap<String, CachedQuestionHead>>,
}

impl QuestionHeadCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            cap: capacity,
            inner: Mutex::new(IndexMap::new()),
        }
    }

    pub fn get_or_build(
        &self,
        cache_key: &str,
        build_fn: impl FnOnce() -> Result<CachedQuestionHead>,
    ) -> Result<CachedQuestionHead> {
        if self.cap > 0 {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = guard.shift_remove(cache_key) {
                let out = hit.clone();
                guard.insert(cache_key.to_string(), hit);
                return Ok(out);
            }
        }
        let built = build_fn()?;
        if self.cap > 0 {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.len() >= self.cap {
                guard.shift_remove_index(0);
            }
            guard.insert(cache_key.to_string(), built.clone());
        }
        Ok(built)
    }
}

#[derive(Debug, Clone)]
pub struct BuiltSequence {
    pub ids: Vec<u32>,
    pub markers: Vec<usize>,
    pub qtype: QuestionType,
    pub state_tokens: usize,
    pub state_tokens_dropped: usize,
}

pub struct SequenceBuilder;

impl SequenceBuilder {
    const MAX_OPTION_TOKENS: usize = 48;
    const MIN_HEAD_TOKENS: usize = 8;

    fn is_blank_criterion(v: &Value) -> bool {
        matches!(v, Value::Null) || matches!(v, Value::String(s) if s.is_empty())
    }

    fn scrub(text: &str, mask_token: &str) -> String {
        if mask_token.is_empty() {
            text.to_string()
        } else {
            text.replace(mask_token, " ")
        }
    }

    pub fn render_options(question: &Question) -> Vec<String> {
        match question {
            Question::Choice { options, .. } => options
                .iter()
                .map(|(label, desc)| {
                    if Self::is_blank_criterion(desc) {
                        label.clone()
                    } else {
                        format!("{label}: {}", PythonJson::criterion(desc))
                    }
                })
                .collect(),
            Question::Score { levels, .. } => levels
                .iter()
                .enumerate()
                .map(|(i, lv)| format!("level {i}: {}", PythonJson::criterion(lv)))
                .collect(),
            Question::Noul {
                if_false, if_true, ..
            } => {
                let f_txt = if Self::is_blank_criterion(if_false) {
                    "no, the statement does not hold".to_string()
                } else {
                    PythonJson::criterion(if_false)
                };
                let t_txt = if Self::is_blank_criterion(if_true) {
                    "yes, the statement holds".to_string()
                } else {
                    PythonJson::criterion(if_true)
                };
                vec![format!("false: {f_txt}"), format!("true: {t_txt}")]
            }
        }
    }

    pub fn build_head(
        tokenizer: &dyn LayaTokenizer,
        question: &Question,
        head_max_len: usize,
    ) -> Result<CachedQuestionHead> {
        let special = tokenizer.special();
        let mask_tok = special.mask_token.as_str();
        let options = Self::render_options(question);
        let instr = Self::scrub(&PythonJson::instructions(question.instructions()), mask_tok);
        let header_text = format!("{} question: {instr}", question.question_type().as_str());
        let mut header_ids = tokenizer.encode(&header_text)?;

        let mut option_ids: Vec<Vec<u32>> = Vec::with_capacity(options.len());
        for opt in &options {
            let encoded = tokenizer.encode(&format!(" {}", Self::scrub(opt, mask_tok)))?;
            let take = Self::MAX_OPTION_TOKENS.min(encoded.len());
            let mut frag = Vec::with_capacity(take + 1);
            frag.push(special.mask_id);
            frag.extend_from_slice(&encoded[..take]);
            option_ids.push(frag);
        }

        let head_bound = head_max_len as i64;
        let opt_sum = |opts: &[Vec<u32>]| -> i64 { opts.iter().map(|o| o.len() as i64).sum() };
        let mut opt_budget = head_bound.saturating_sub(opt_sum(&option_ids));
        if opt_budget < 16 {
            let per = 4i64.max(
                head_bound
                    .saturating_sub(16)
                    .div_euclid(1i64.max(option_ids.len() as i64)),
            ) as usize;
            for frag in &mut option_ids {
                if frag.len() > per {
                    frag.truncate(per);
                }
            }
            opt_budget = head_bound.saturating_sub(opt_sum(&option_ids));
        }

        let head_take = (Self::MIN_HEAD_TOKENS as i64).max(opt_budget) as usize;
        if header_ids.len() > head_take {
            header_ids.truncate(head_take);
        }

        let cap = header_ids.len() + option_ids.iter().map(Vec::len).sum::<usize>() + 3;
        let mut ids = Vec::with_capacity(cap);
        ids.push(special.cls_id);
        ids.extend_from_slice(&header_ids);
        ids.push(special.sep_id);

        let mut markers = Vec::with_capacity(option_ids.len());
        for frag in &option_ids {
            markers.push(ids.len());
            ids.extend_from_slice(frag);
        }
        ids.push(special.sep_id);

        Ok(CachedQuestionHead { ids, markers })
    }

    pub fn assemble_from_head(
        special_sep_id: u32,
        head: &CachedQuestionHead,
        state_ids: &[u32],
        qtype: QuestionType,
        max_len: usize,
        truncate_left: bool,
    ) -> Result<BuiltSequence> {
        let mut markers: Vec<usize> = head
            .markers
            .iter()
            .copied()
            .filter(|&m| m < max_len)
            .collect();
        if markers.len() != head.markers.len() {
            return Err(LayaError::InvalidQuestion(format!(
                "question options exceed max_len ({max_len}); raise max_len or head_max_len"
            )));
        }

        let head_take = head.ids.len().min(max_len);
        let room = max_len.saturating_sub(head_take + 1);
        let state_slice = if state_ids.len() <= room {
            state_ids
        } else if truncate_left {
            &state_ids[state_ids.len() - room..]
        } else {
            &state_ids[..room]
        };
        let dropped = state_ids.len().saturating_sub(state_slice.len());

        let mut ids = Vec::with_capacity((head_take + state_slice.len() + 1).min(max_len));
        ids.extend_from_slice(&head.ids[..head_take]);
        ids.extend_from_slice(state_slice);
        if ids.len() < max_len {
            ids.push(special_sep_id);
        } else if !ids.is_empty() {
            let last = ids.len() - 1;
            // Preserve final SEP unless it would overwrite the last marker
            if markers.last().copied() != Some(last) {
                ids[last] = special_sep_id;
            }
        }
        markers.retain(|&m| m < ids.len());

        Ok(BuiltSequence {
            ids,
            markers,
            qtype,
            state_tokens: state_ids.len(),
            state_tokens_dropped: dropped,
        })
    }

    pub fn encode_state(tokenizer: &dyn LayaTokenizer, state: &Value) -> Result<Vec<u32>> {
        let mask_tok = tokenizer.special().mask_token.as_str();
        let text = Self::scrub(&PythonJson::state(state), mask_tok);
        tokenizer.encode(&text)
    }
}

#[derive(Debug, Clone)]
pub struct CollatedBatch {
    pub input_ids: Vec<i32>,
    pub lens: Vec<i32>,
    pub marker_pos: Vec<i32>,
    pub marker_mask: Vec<u8>,
    pub qtype: Vec<i32>,
    pub batch_size: usize,
    pub seq_len: usize,
    pub num_markers: usize,
}

pub fn collate_sequences(sequences: &[BuiltSequence], pad_id: u32) -> CollatedBatch {
    let b = sequences.len();
    let max_l = sequences
        .iter()
        .map(|s| s.ids.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let max_k = sequences
        .iter()
        .map(|s| s.markers.len())
        .max()
        .unwrap_or(1)
        .max(1);

    let mut input_ids = vec![pad_id as i32; b * max_l];
    let mut lens = vec![0i32; b];
    let mut marker_pos = vec![0i32; b * max_k];
    let mut marker_mask = vec![0u8; b * max_k];
    let mut qtype = vec![0i32; b];

    for (row, seq) in sequences.iter().enumerate() {
        lens[row] = seq.ids.len() as i32;
        qtype[row] = seq.qtype as i32;
        let id_dst = &mut input_ids[row * max_l..row * max_l + seq.ids.len()];
        for (j, &tok) in seq.ids.iter().enumerate() {
            id_dst[j] = tok as i32;
        }
        for (k, &mpos) in seq.markers.iter().enumerate() {
            marker_pos[row * max_k + k] = mpos as i32;
            marker_mask[row * max_k + k] = 1;
        }
    }

    CollatedBatch {
        input_ids,
        lens,
        marker_pos,
        marker_mask,
        qtype,
        batch_size: b,
        seq_len: max_l,
        num_markers: max_k,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn noul_criteria_follow_upstream() {
        let q = Question::from_json(
            "n",
            &json!({"type": "noul", "instructions": "x", "criteria": {"False": "keep", "TRUE": "cancel"}}),
        )
        .unwrap();
        let Question::Noul { if_false, if_true, .. } = q else { panic!() };
        assert_eq!((if_false, if_true), (json!("keep"), json!("cancel")));

        for bad in [
            json!({"type": "noul", "instructions": "x", "if_true": "cancel"}),
            json!({"type": "noul", "instructions": "x", "criteria": {"if_false": "keep"}}),
        ] {
            let err = Question::from_json("n", &bad).unwrap_err().to_string();
            assert!(err.contains("criteria"), "{err}");
        }
    }
}
