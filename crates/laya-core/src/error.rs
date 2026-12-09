//! Unified error type for `laya-core` and backend implementations.

use thiserror::Error;

pub type Result<T> = std::result::Result<T, LayaError>;

#[derive(Debug, Error)]
pub enum LayaError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid checkpoint config: {0}")]
    Config(String),

    #[error("invalid model weights: {0}")]
    Weights(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("invalid question: {0}")]
    InvalidQuestion(String),

    #[error("LoRA adapter error: {0}")]
    Adapter(String),

    #[error("backend error: {0}")]
    Backend(String),

    #[error("unsupported operation: {0}")]
    Unsupported(String),
}
