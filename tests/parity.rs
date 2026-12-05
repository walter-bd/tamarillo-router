//! Rust tokenizer must reproduce HF token ids, and the engine must match ONNX FP32 (model/cases.json).
//! Needs the GPU and model/ produced by scripts/convert.py.
use serde_json::Value;
use std::path::Path;
use tamarillo_router::Router;

#[test]
fn matches_hf_tokenizer_and_onnx_fp32() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("model");
    let router = Router::load(&dir, 2048).expect("load model");
    let cases: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(dir.join("cases.json")).unwrap()).unwrap();
    assert!(!cases.is_empty());
    for c in &cases {
        let name = c["name"].as_str().unwrap();
        let text = c["text"].as_str().unwrap();
        let want_ids: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        // cases with max_len < 2048 check truncation by loading a router with that limit
        let max_len = c["max_len"].as_u64().unwrap() as usize;
        let local;
        let r = if max_len == router.max_len { &router } else { local = Router::load(&dir, max_len).unwrap(); &local };
        let (ids, _) = r.encode(text).unwrap();
        assert_eq!(ids, want_ids, "{name}: token ids differ from HF tokenizer");

        let p = r.classify(text).unwrap();
        let reference: Vec<f64> = c["ref_logits"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let max = reference.iter().cloned().fold(f64::MIN, f64::max);
        let sum: f64 = reference.iter().map(|z| (z - max).exp()).sum();
        let ref_p: Vec<f64> = reference.iter().map(|z| (z - max).exp() / sum).collect();
        let argmax = |v: &[f64]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
        let dprob = ref_p.iter().zip(&p.probabilities).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        println!("{name:14} tokens={:5} dprob={dprob:.5} {:.1} ms", p.tokens, p.inference_ms);
        assert_eq!(argmax(&p.probabilities), argmax(&ref_p), "{name}: class differs");
        assert!(dprob < 0.005, "{name}: probability error {dprob}");
    }
}
