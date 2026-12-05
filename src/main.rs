//! HTTP service: POST /v1/classify, GET /health.
//! Config (env): TAMARILLO_ADDR (default 127.0.0.1:20190), TAMARILLO_MODEL_DIR (default ./model),
//! TAMARILLO_MAX_LEN (default 2048), TAMARILLO_MEDIUM_THRESHOLD / TAMARILLO_STRONG_THRESHOLD
//! (P(STRONG) cutoffs, default 0.45 / 0.82).
use axum::{
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    routing::{get, post},
    Json, Router as Http,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{env, path::PathBuf, sync::Arc};
use tamarillo_router::{ClassifyError, Router, LABELS};

/// Fitted against claude-haiku-5.5 routing decisions on 299 omp requests (request-only input):
/// 60% three-tier agreement on held-out sessions. Equal cutoffs give two tiers (weak/strong).
const DEFAULT_CUTOFFS: Cutoffs = Cutoffs { medium: 0.45, strong: 0.82 };

#[derive(Clone, Copy, serde::Serialize)]
struct Cutoffs {
    medium: f64,
    strong: f64,
}

impl Cutoffs {
    fn validate(self) -> Result<Self, &'static str> {
        if (0.0..=1.0).contains(&self.medium) && (0.0..=1.0).contains(&self.strong) && self.medium <= self.strong {
            Ok(self)
        } else {
            Err("thresholds must satisfy 0 <= medium <= strong <= 1")
        }
    }

    fn tier(self, p_strong: f64) -> &'static str {
        if p_strong >= self.strong {
            "strong"
        } else if p_strong >= self.medium {
            "medium"
        } else {
            "weak"
        }
    }
}

struct App {
    router: Router,
    cutoffs: Cutoffs,
    model_dir: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClassifyRequest {
    text: String,
    /// Optional per-request P(STRONG) cutoffs in [0, 1]; each falls back to the service default.
    medium_threshold: Option<f64>,
    strong_threshold: Option<f64>,
}

type ApiError = (StatusCode, Json<Value>);

fn err(status: StatusCode, msg: impl Into<String>) -> ApiError {
    (status, Json(json!({ "error": msg.into() })))
}

async fn classify(State(app): State<Arc<App>>, Json(req): Json<ClassifyRequest>) -> Result<Json<Value>, ApiError> {
    let cutoffs = Cutoffs {
        medium: req.medium_threshold.unwrap_or(app.cutoffs.medium),
        strong: req.strong_threshold.unwrap_or(app.cutoffs.strong),
    }
    .validate()
    .map_err(|m| err(StatusCode::BAD_REQUEST, m))?;
    if app.router.is_broken() {
        return Err(err(StatusCode::SERVICE_UNAVAILABLE, "engine failed; restart the service"));
    }
    let worker = app.clone();
    let p = tokio::task::spawn_blocking(move || worker.router.classify(&req.text))
        .await
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("worker failed: {e}")))?
        .map_err(|e| match e {
            ClassifyError::Input(_) => err(StatusCode::BAD_REQUEST, e.to_string()),
            ClassifyError::Broken(_) => {
                eprintln!("{e}");
                err(StatusCode::SERVICE_UNAVAILABLE, "engine failed; restart the service")
            }
        })?;

    let best = (0..LABELS.len()).max_by(|&a, &b| p.probabilities[a].total_cmp(&p.probabilities[b])).unwrap();
    let probabilities: serde_json::Map<String, Value> =
        LABELS.iter().zip(&p.probabilities).map(|(l, v)| (l.to_string(), json!(v))).collect();
    Ok(Json(json!({
        "tier": cutoffs.tier(p.p_strong()),
        "p_strong": p.p_strong(),
        "complexity": p.complexity(),
        "thresholds": cutoffs,
        "label": LABELS[best],
        "probabilities": probabilities,
        "tokens": p.tokens,
        "truncated": p.truncated,
        "latency_ms": { "tokenize": p.tokenize_ms, "inference": p.inference_ms },
    })))
}

async fn health(State(app): State<Arc<App>>) -> (StatusCode, Json<Value>) {
    let ok = !app.router.is_broken();
    (
        if ok { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE },
        Json(json!({
            "status": if ok { "ok" } else { "broken" },
            "model": "Tamarillo/prompt-complexity-router-small",
            "model_dir": app.model_dir,
            "max_len": app.router.max_len,
            "thresholds": app.cutoffs,
            "labels": LABELS,
        })),
    )
}

fn env_f64(name: &str, default: f64) -> Result<f64, String> {
    env::var(name).map_or(Ok(default), |v| v.parse().map_err(|e| format!("{name}: {e}")))
}

#[tokio::main]
async fn main() -> Result<(), String> {
    let addr = env::var("TAMARILLO_ADDR").unwrap_or_else(|_| "127.0.0.1:20190".into());
    let model_dir = PathBuf::from(env::var("TAMARILLO_MODEL_DIR").unwrap_or_else(|_| "model".into()));
    let max_len: usize = env::var("TAMARILLO_MAX_LEN").map_or(Ok(2048), |v| v.parse()).map_err(|e| format!("TAMARILLO_MAX_LEN: {e}"))?;
    let cutoffs = Cutoffs {
        medium: env_f64("TAMARILLO_MEDIUM_THRESHOLD", DEFAULT_CUTOFFS.medium)?,
        strong: env_f64("TAMARILLO_STRONG_THRESHOLD", DEFAULT_CUTOFFS.strong)?,
    }
    .validate()?;

    let router = Router::load(&model_dir, max_len)?;
    router.classify("warmup").map_err(|e| e.to_string())?;  // first launch pays CUDA module load
    let app = Arc::new(App { router, cutoffs, model_dir });

    let http = Http::new()
        .route("/v1/classify", post(classify))
        .route("/health", get(health))
        .layer(DefaultBodyLimit::max(4 * 1024 * 1024))
        .with_state(app);
    let listener = tokio::net::TcpListener::bind(&addr).await.map_err(|e| format!("bind {addr}: {e}"))?;
    eprintln!("tamarillo-router listening on http://{addr} (medium >= {}, strong >= {})", cutoffs.medium, cutoffs.strong);
    axum::serve(listener, http)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiers_split_at_cutoffs() {
        let c = DEFAULT_CUTOFFS;
        assert_eq!(c.tier(0.0), "weak");
        assert_eq!(c.tier(0.4499), "weak");
        assert_eq!(c.tier(0.45), "medium");
        assert_eq!(c.tier(0.8199), "medium");
        assert_eq!(c.tier(0.82), "strong");
        assert_eq!(c.tier(1.0), "strong");
    }

    #[test]
    fn equal_cutoffs_give_two_tiers_and_bad_cutoffs_fail() {
        let two = Cutoffs { medium: 0.2, strong: 0.2 }.validate().unwrap();
        assert_eq!((two.tier(0.19), two.tier(0.2)), ("weak", "strong"));
        assert!(Cutoffs { medium: 0.9, strong: 0.5 }.validate().is_err());
        assert!(Cutoffs { medium: -0.1, strong: 0.5 }.validate().is_err());
        assert!(Cutoffs { medium: 0.1, strong: f64::NAN }.validate().is_err());
    }
}
