//! Pure-Rust HuggingFace tokenizer wrapper (`fancy-regex`, zero `onig` C dependency) supporting
//! both native filesystem paths and WASM/browser `&[u8]` slices.

use crate::error::{LayaError, Result};
use serde_json::Value;
use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use tokenizers::Tokenizer as InnerTokenizer;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecialTokens {
    pub pad_id: u32,
    pub cls_id: u32,
    pub sep_id: u32,
    pub mask_id: u32,
    pub unk_id: u32,
    pub mask_token: String,
}

pub trait LayaTokenizer: Send + Sync {
    fn encode(&self, text: &str) -> Result<Vec<u32>>;

    fn encode_batch(&self, texts: &[&str]) -> Result<Vec<Vec<u32>>> {
        texts.iter().map(|t| self.encode(t)).collect()
    }

    fn special(&self) -> &SpecialTokens;

    fn decode(&self, _ids: &[u32]) -> Result<String> {
        Err(LayaError::Tokenizer(
            "decode not implemented for this tokenizer".into(),
        ))
    }
}

pub struct HfTokenizer {
    inner: InnerTokenizer,
    special: SpecialTokens,
}

impl HfTokenizer {
    pub fn from_bytes(
        tokenizer_json: &[u8],
        tokenizer_config_json: Option<&[u8]>,
    ) -> Result<Self> {
        let inner = InnerTokenizer::from_bytes(tokenizer_json)
            .map_err(|e| LayaError::Tokenizer(format!("failed to parse tokenizer.json: {e}")))?;
        let tok_val: Value = serde_json::from_slice(tokenizer_json)?;
        let cfg_val: Option<Value> = match tokenizer_config_json {
            Some(bytes) => Some(serde_json::from_slice(bytes)?),
            None => None,
        };
        let special = resolve_special_tokens(&tok_val, cfg_val.as_ref())?;
        Ok(Self { inner, special })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_checkpoint_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let (tok_path, cfg_path) = if dir.join("tokenizer/tokenizer.json").is_file() {
            (
                dir.join("tokenizer/tokenizer.json"),
                dir.join("tokenizer/tokenizer_config.json"),
            )
        } else {
            (
                dir.join("tokenizer.json"),
                dir.join("tokenizer_config.json"),
            )
        };
        let tok_bytes = std::fs::read(&tok_path).map_err(|e| {
            LayaError::Tokenizer(format!("failed reading '{}': {e}", tok_path.display()))
        })?;
        let cfg_bytes = std::fs::read(&cfg_path).ok();
        Self::from_bytes(&tok_bytes, cfg_bytes.as_deref())
    }
}

impl LayaTokenizer for HfTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode_fast(text, false)
            .map_err(|e| LayaError::Tokenizer(format!("encode failed: {e}")))?;
        Ok(encoding.get_ids().to_vec())
    }

    fn encode_batch(&self, texts: &[&str]) -> Result<Vec<Vec<u32>>> {
        let encodings = self
            .inner
            .encode_batch_fast(texts.to_vec(), false)
            .map_err(|e| LayaError::Tokenizer(format!("encode_batch failed: {e}")))?;
        Ok(encodings.into_iter().map(|e| e.get_ids().to_vec()).collect())
    }

    fn special(&self) -> &SpecialTokens {
        &self.special
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, false)
            .map_err(|e| LayaError::Tokenizer(format!("decode failed: {e}")))
    }
}

const CLS_ALIASES: &[&str] = &["[CLS]", "<bos>", "<s>"];
const SEP_ALIASES: &[&str] = &["[SEP]", "<eos>", "</s>"];
const PAD_ALIASES: &[&str] = &["[PAD]", "<pad>"];
const MASK_ALIASES: &[&str] = &["[MASK]", "<mask>"];
const UNK_ALIASES: &[&str] = &["[UNK]", "<unk>"];

fn resolve_special_tokens(tok_json: &Value, cfg_json: Option<&Value>) -> Result<SpecialTokens> {
    let mut id_by_content: HashMap<String, u32> = HashMap::new();
    if let Some(added) = tok_json.get("added_tokens").and_then(Value::as_array) {
        for entry in added {
            if let (Some(content), Some(id)) = (
                entry.get("content").and_then(Value::as_str),
                entry.get("id").and_then(Value::as_u64),
            ) {
                id_by_content.insert(content.to_string(), id as u32);
            }
        }
    }
    if let Some(special_tokens) = tok_json
        .get("post_processor")
        .and_then(Value::as_object)
        .and_then(|pp| pp.get("special_tokens"))
        .and_then(Value::as_object)
    {
        for (content, entry) in special_tokens {
            if id_by_content.contains_key(content) {
                continue;
            }
            if let Some(first_id) = entry
                .get("ids")
                .and_then(Value::as_array)
                .and_then(|ids| ids.first())
                .and_then(Value::as_u64)
            {
                id_by_content.insert(content.clone(), first_id as u32);
            }
        }
    }
    if let Some(vocab) = tok_json
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(Value::as_object)
    {
        for alias in CLS_ALIASES
            .iter()
            .chain(SEP_ALIASES)
            .chain(PAD_ALIASES)
            .chain(MASK_ALIASES)
            .chain(UNK_ALIASES)
        {
            if !id_by_content.contains_key(*alias)
                && let Some(id) = vocab.get(*alias).and_then(Value::as_u64)
            {
                id_by_content.insert((*alias).to_string(), id as u32);
            }
        }
    }

    if let Some(cfg) = cfg_json
        && let (Some(cls_s), Some(sep_s), Some(pad_s), Some(mask_s), Some(unk_s)) = (
            extract_cfg_tok(cfg, "cls_token"),
            extract_cfg_tok(cfg, "sep_token"),
            extract_cfg_tok(cfg, "pad_token"),
            extract_cfg_tok(cfg, "mask_token"),
            extract_cfg_tok(cfg, "unk_token"),
        )
        && let (Some(&cls_id), Some(&sep_id), Some(&pad_id), Some(&mask_id), Some(&unk_id)) = (
            id_by_content.get(&cls_s),
            id_by_content.get(&sep_s),
            id_by_content.get(&pad_s),
            id_by_content.get(&mask_s),
            id_by_content.get(&unk_s),
        )
    {
        return Ok(SpecialTokens {
            pad_id,
            cls_id,
            sep_id,
            mask_id,
            unk_id,
            mask_token: mask_s,
        });
    }

    let tpl = template_cls_sep(tok_json);
    let (cls_id, sep_id) = match tpl {
        Some((cls_s, sep_s))
            if id_by_content.contains_key(&cls_s) && id_by_content.contains_key(&sep_s) =>
        {
            (id_by_content[&cls_s], id_by_content[&sep_s])
        }
        _ => (
            find_alias(&id_by_content, CLS_ALIASES, "cls_token")?.1,
            find_alias(&id_by_content, SEP_ALIASES, "sep_token")?.1,
        ),
    };
    let (mask_token, mask_id) = find_alias(&id_by_content, MASK_ALIASES, "mask_token")?;
    let pad_id = find_alias(&id_by_content, PAD_ALIASES, "pad_token")?.1;
    let unk_id = find_alias(&id_by_content, UNK_ALIASES, "unk_token")
        .map(|x| x.1)
        .unwrap_or(pad_id);

    Ok(SpecialTokens {
        pad_id,
        cls_id,
        sep_id,
        mask_id,
        unk_id,
        mask_token,
    })
}

fn extract_cfg_tok(cfg: &Value, key: &str) -> Option<String> {
    let val = cfg.get(key)?;
    match val {
        Value::String(s) => Some(s.clone()),
        Value::Object(m) => m.get("content").and_then(Value::as_str).map(str::to_string),
        _ => None,
    }
}

fn template_cls_sep(tok_json: &Value) -> Option<(String, String)> {
    let specials: Vec<&str> = tok_json
        .get("post_processor")?
        .get("single")?
        .as_array()?
        .iter()
        .filter_map(|piece| piece.get("SpecialToken")?.get("id")?.as_str())
        .collect();
    match specials.as_slice() {
        [first, .., last] => Some(((*first).to_string(), (*last).to_string())),
        _ => None,
    }
}

fn find_alias(
    id_by_content: &HashMap<String, u32>,
    aliases: &[&str],
    role: &str,
) -> Result<(String, u32)> {
    for &alias in aliases {
        if let Some(&id) = id_by_content.get(alias) {
            return Ok((alias.to_string(), id));
        }
    }
    Err(LayaError::Tokenizer(format!(
        "could not resolve special token '{role}' from aliases {aliases:?}"
    )))
}
