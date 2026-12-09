//! HTTP routes.

use std::sync::Arc;
use std::time::Instant;

use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use laya_core::{AdapterRegistry, LayaError, ModelRunner, PredictOptions, split_model_and_adapter};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::adapters::{self, LayerShapes};

pub struct AppState {
    pub model: String,
    pub device: String,
    pub runner: ModelRunner,
    pub adapters: AdapterRegistry,
    pub adapter_root: std::path::PathBuf,
    pub shapes: LayerShapes,
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/systemone", post(systemone))
        .route("/v1/adapters", get(list_adapters))
        .route("/v1/adapters/reload", post(reload_adapters))
        .with_state(state)
}

async fn health(State(s): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "model": s.model,
        "device": s.device,
        "adapters": s.adapters.list().len(),
    }))
}

fn adapter_list(s: &AppState) -> Vec<adapters::AdapterInfo> {
    let mut names: Vec<String> = s.adapters.list().into_iter().map(|(n, _, _)| n).collect();
    names.sort();
    names
        .iter()
        .filter_map(|n| s.adapters.get(n))
        .map(|a| adapters::info(&a))
        .collect()
}

async fn list_adapters(State(s): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({ "model": s.model, "adapters": adapter_list(&s) }))
}

/// Re-reads the adapter folder and swaps the set in one step; in-flight requests keep the
/// adapter they started with.
async fn reload_adapters(State(s): State<Arc<AppState>>) -> Response {
    let s2 = Arc::clone(&s);
    let report = tokio::task::spawn_blocking(move || {
        adapters::scan(&s2.adapter_root, &s2.adapters, &s2.shapes, &s2.model)
    })
    .await;
    match report {
        Ok(r) => Json(json!({
            "loaded": r.loaded,
            "failed": r.failed,
            "adapters": adapter_list(&s),
        }))
        .into_response(),
        Err(e) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("reload failed: {e}"),
        ),
    }
}

#[derive(Deserialize)]
struct SystemOneRequest {
    /// `"<base>"`, `"<base>:<adapter>"` or `":<adapter>"`; the base must be the served one.
    #[serde(default)]
    model: Option<String>,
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
    let (base, adapter_name) = split_model_and_adapter(req.model.as_deref().unwrap_or(""));
    if let Some(base) = base
        && base != s.model
    {
        return error(
            StatusCode::UNPROCESSABLE_ENTITY,
            &format!("this server serves '{}', not '{base}'", s.model),
        );
    }
    let adapter = match adapter_name {
        None => None,
        Some(name) => match s.adapters.get(name) {
            Some(a) => Some(a),
            None => {
                return error(StatusCode::NOT_FOUND, &format!("unknown adapter '{name}'"));
            }
        },
    };
    let opts = PredictOptions {
        max_len: req.max_len,
        head_max_len: req.head_max_len,
        lang: req.lang,
        ..PredictOptions::default()
    };
    let started = Instant::now();
    // The forward pass is CPU/GPU-bound and blocking; keep it off the async workers.
    let joined = tokio::task::spawn_blocking(move || {
        let mut body =
            s.runner
                .predict_single(&req.state, &req.questions, adapter.as_deref(), &opts)?;
        if let (Some(ad), Some(root)) = (adapter.as_deref(), body.as_object_mut()) {
            root.insert("adapter".into(), json!(ad.name));
        }
        Ok::<_, LayaError>(body)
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
