//! Prompt-complexity classifier: Rust tokenizer + FFI to the FP16 CUDA engine (cuda/engine.cu).
pub mod context;

use std::{
    ffi::{c_char, c_int, CStr, CString},
    path::Path,
    ptr::NonNull,
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
    time::Instant,
};
use tokenizers::{Tokenizer, TruncationParams};

/// Class order of the checkpoint (config.json id2label).
pub const LABELS: [&str; 3] = ["STRONG_MODEL_NEEDED", "MODERATE_TIE", "WEAK_MODEL_SUFFICIENT"];

#[repr(C)]
struct MbEngine {
    _private: [u8; 0],
}

extern "C" {
    fn mb_create(weights_path: *const c_char, max_len: c_int) -> *mut MbEngine;
    fn mb_create_error() -> *const c_char;
    fn mb_num_labels(engine: *const MbEngine) -> c_int;
    fn mb_classify(engine: *mut MbEngine, ids: *const i32, len: c_int, logits_out: *mut f32) -> c_int;
    fn mb_last_error(engine: *const MbEngine) -> *const c_char;
    fn mb_destroy(engine: *mut MbEngine);
}

#[derive(Debug)]
pub enum ClassifyError {
    /// Rejected input; the engine stays usable.
    Input(String),
    /// CUDA failure; the engine must be restarted.
    Broken(String),
}

impl std::fmt::Display for ClassifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input(m) => write!(f, "invalid input: {m}"),
            Self::Broken(m) => write!(f, "engine failure: {m}"),
        }
    }
}

/// Owned engine handle. The C engine is single-stream and not thread-safe, so it lives behind a Mutex.
struct Engine(NonNull<MbEngine>);
// SAFETY: the handle is only used through &mut (Mutex-guarded); CUDA runtime calls are valid from any thread.
unsafe impl Send for Engine {}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { mb_destroy(self.0.as_ptr()) }
    }
}

pub struct Prediction {
    pub logits: Vec<f32>,
    pub probabilities: Vec<f64>,
    pub tokens: usize,
    pub truncated: bool,
    pub tokenize_ms: f64,
    pub inference_ms: f64,
}

impl Prediction {
    /// RouteLLM-compatible score: P(STRONG_MODEL_NEEDED).
    pub fn p_strong(&self) -> f64 {
        self.probabilities[0]
    }
    /// Model card's continuous complexity proxy: P[0] + 0.5 * P[1].
    pub fn complexity(&self) -> f64 {
        self.probabilities[0] + 0.5 * self.probabilities[1]
    }
}

pub struct Router {
    tokenizer: Tokenizer,
    engine: Mutex<Engine>,
    broken: AtomicBool,
    pub max_len: usize,
}

impl Router {
    /// Loads `<dir>/tokenizer.json` and `<dir>/weights.bin`; prompts are truncated to `max_len` tokens.
    pub fn load(dir: &Path, max_len: usize) -> Result<Self, String> {
        let mut tokenizer =
            Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| format!("tokenizer.json: {e}"))?;
        tokenizer
            .with_truncation(Some(TruncationParams { max_length: max_len, ..Default::default() }))
            .map_err(|e| format!("truncation: {e}"))?;
        tokenizer.with_padding(None);

        let weights = dir.join("weights.bin");
        let path = CString::new(weights.to_str().ok_or("weights path is not UTF-8")?).map_err(|e| e.to_string())?;
        let raw = unsafe { mb_create(path.as_ptr(), max_len as c_int) };
        let handle = NonNull::new(raw)
            .ok_or_else(|| unsafe { CStr::from_ptr(mb_create_error()) }.to_string_lossy().into_owned())?;
        let engine = Engine(handle);
        let nl = unsafe { mb_num_labels(engine.0.as_ptr()) } as usize;
        if nl != LABELS.len() {
            return Err(format!("weights have {nl} labels, expected {}", LABELS.len()));
        }
        Ok(Self { tokenizer, engine: Mutex::new(engine), broken: AtomicBool::new(false), max_len })
    }

    pub fn is_broken(&self) -> bool {
        self.broken.load(Ordering::Relaxed)
    }

    /// Token ids exactly as the HF tokenizer produces them (with <bos>/<eos>), truncated to max_len.
    pub fn encode(&self, text: &str) -> Result<(Vec<u32>, bool), ClassifyError> {
        let enc = self.tokenizer.encode(text, true).map_err(|e| ClassifyError::Input(e.to_string()))?;
        Ok((enc.get_ids().to_vec(), !enc.get_overflowing().is_empty()))
    }

    /// Full token count of `text` (window + overflow), tokenizing everything once.
    pub fn token_count(&self, text: &str) -> Result<usize, ClassifyError> {
        let enc = self.tokenizer.encode(text, true).map_err(|e| ClassifyError::Input(e.to_string()))?;
        Ok(enc.len() + enc.get_overflowing().iter().map(|o| o.len()).sum::<usize>())
    }

    /// Blocking: tokenizes, then runs the GPU engine (serialized across callers).
    pub fn classify(&self, text: &str) -> Result<Prediction, ClassifyError> {
        let t0 = Instant::now();
        let (ids, truncated) = self.encode(text)?;
        let tokenize_ms = t0.elapsed().as_secs_f64() * 1e3;
        let ids: Vec<i32> = ids.into_iter().map(|i| i as i32).collect();
        let mut logits = vec![0f32; LABELS.len()];

        let engine = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let t1 = Instant::now();
        let rc = unsafe { mb_classify(engine.0.as_ptr(), ids.as_ptr(), ids.len() as c_int, logits.as_mut_ptr()) };
        let inference_ms = t1.elapsed().as_secs_f64() * 1e3;
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(mb_last_error(engine.0.as_ptr())) }.to_string_lossy().into_owned();
            return Err(if rc == 1 {
                ClassifyError::Input(msg)
            } else {
                self.broken.store(true, Ordering::Relaxed);
                ClassifyError::Broken(msg)
            });
        }
        drop(engine);

        let max = logits.iter().fold(f64::NEG_INFINITY, |m, &z| m.max(z as f64));
        let exp: Vec<f64> = logits.iter().map(|&z| (z as f64 - max).exp()).collect();
        let sum: f64 = exp.iter().sum();
        Ok(Prediction {
            probabilities: exp.iter().map(|e| e / sum).collect(),
            logits,
            tokens: ids.len(),
            truncated,
            tokenize_ms,
            inference_ms,
        })
    }
}
