//! HTTP routes.

use std::sync::Arc;
use std::time::Instant;

use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use laya_core::{LayaError, ModelRunner, PredictOptions};
use serde::Deserialize;
use serde_json::{Value, json};

pub struct AppState {
    pub model: String,
    pub device: String,
    pub runner: ModelRunner,
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/systemone", post(systemone))
        .with_state(state)
}

async fn health(State(s): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({ "status": "ok", "model": s.model, "device": s.device }))
}

#[derive(Deserialize)]
struct SystemOneRequest {
    state: Value,
    questions: Value,
    #[serde(default)]
    lang: Option<String>,
    #[serde(default)]
    max_len: Option<usize>,
    #[serde(default)]
    head_max_len: Option<usize>,
}

async fn systemone(State(s): State<Arc<AppState>>, Json(req): Json<SystemOneRequest>) -> Response {
    let opts = PredictOptions {
        max_len: req.max_len,
        head_max_len: req.head_max_len,
        lang: req.lang,
        ..PredictOptions::default()
    };
    let started = Instant::now();
    // The forward pass is CPU/GPU-bound and blocking; keep it off the async workers.
    let joined = tokio::task::spawn_blocking(move || {
        s.runner
            .predict_single(&req.state, &req.questions, None, &opts)
    })
    .await;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

    match joined {
        Ok(Ok(body)) => {
            let mut headers = HeaderMap::new();
            if let Ok(v) = HeaderValue::from_str(&format!("{elapsed_ms:.3}")) {
                headers.insert("x-inference-time-ms", v);
            }
            (headers, Json(body)).into_response()
        }
        Ok(Err(e)) => error(status_for(&e), &e.to_string()),
        Err(e) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("inference task failed: {e}"),
        ),
    }
}

fn status_for(e: &LayaError) -> StatusCode {
    match e {
        LayaError::InvalidQuestion(_) | LayaError::Json(_) | LayaError::Adapter(_) => {
            StatusCode::UNPROCESSABLE_ENTITY
        }
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

fn error(status: StatusCode, detail: &str) -> Response {
    (status, Json(json!({ "detail": detail }))).into_response()
}
