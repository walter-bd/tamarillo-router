//! Context-selection benchmark and evaluation on extracted omp sessions.
//!   cargo run --release --example ctxbench -- bench <bench.json> [--int8]
//!   cargo run --release --example ctxbench -- eval  <eval.json> <out.jsonl> [--int8]
use model2vec_rs::model::StaticModel;
use serde_json::{json, Value};
use std::{io::Write, path::Path, time::Instant};
use tamarillo_router::context::{find_instruction, pack, segment, EmbeddingCache, Msg, Role, Weights};
use tamarillo_router::Router;

const EMBED_MODEL: &str = "minishlab/potion-multilingual-128M";

fn to_msgs(v: &Value) -> Vec<Msg> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|m| {
            let role = match m["role"].as_str().unwrap_or("") {
                "user" => Role::User,
                "assistant" => Role::Assistant,
                "tool" => Role::Tool,
                _ => Role::System,
            };
            let mut text = m["content"].as_str().unwrap_or("").to_string();
            for c in m["tool_calls"].as_array().into_iter().flatten() {
                text.push_str(&format!("\ncall {}({})", c["function"]["name"].as_str().unwrap_or(""), c["function"]["arguments"].as_str().unwrap_or("")));
            }
            Msg { role, human: m["human"].as_bool().unwrap_or(false), text }
        })
        .collect()
}

fn render_all(msgs: &[Msg]) -> String {
    msgs.iter()
        .map(|m| format!("{}: {}", match m.role { Role::User => "User", Role::Assistant => "Assistant", Role::Tool => "Tool output", Role::System => "System" }, m.text))
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn load_embedder(int8: bool) -> (StaticModel, f64) {
    let t = Instant::now();
    let m = StaticModel::from_pretrained(EMBED_MODEL, None, None, None).expect("load potion");
    let m = if int8 { m.quantize_int8() } else { m };
    (m, t.elapsed().as_secs_f64() * 1e3)
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Tail baseline: the last N characters of the rendered context that fit the classifier.
fn tail_window(router: &Router, full: &str) -> String {
    let (mut lo, mut hi) = (0usize, full.len().min(64_000));
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        let mut s = full.len() - mid;
        while !full.is_char_boundary(s) {
            s += 1;
        }
        if router.encode(&full[s..]).unwrap().1 { hi = mid - 1 } else { lo = mid }
    }
    let mut s = full.len() - lo;
    while !full.is_char_boundary(s) {
        s += 1;
    }
    full[s..].to_string()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let int8 = args.iter().any(|a| a == "--int8");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("model");
    let router = Router::load(&dir, 2048).expect("load tamarillo");
    let fits = |t: &str| !router.encode(t).unwrap().1;
    let mut w = Weights::default();
    if let Some(i) = args.iter().position(|a| a == "--ctx") {
        w.context_tokens = args[i + 1].parse().expect("--ctx N");
    }
    let (model, load_ms) = load_embedder(int8);
    eprintln!("embedder {EMBED_MODEL} {} loaded in {load_ms:.0} ms", if int8 { "int8" } else { "f32" });
    let data: Value = serde_json::from_str(&std::fs::read_to_string(&args[2]).unwrap()).unwrap();

    match args[1].as_str() {
        "bench" => {
            let mut seen = Vec::new();
            let mut model = Some(model);
            for snap in data.as_array().unwrap() {
                let cold = to_msgs(&snap["cold"]);
                let key = (cold.len(), cold.iter().map(|m| m.text.len()).sum::<usize>());
                if seen.contains(&key) {
                    continue; // forked copy of a session already measured
                }
                seen.push(key);
                let full = render_all(&cold);
                let t = Instant::now();
                let tokens = router.token_count(&full).unwrap();
                let tok_all_ms = ms(t);
                let t = Instant::now();
                let segs = segment(&cold);
                let seg_ms = ms(t);

                let cache = EmbeddingCache::new(model.take().unwrap(), EMBED_MODEL, 100_000);
                let reps = 5;
                let (mut cold_ms, mut warm_req_ms, mut warm_hum_ms) = (vec![], vec![], vec![]);
                let (mut warm_req_stats, mut warm_hum_stats) = ((0, 0), (0, 0));
                let mut packed_text = String::new();
                let mut stages: [Option<tamarillo_router::context::Timings>; 3] = [None; 3];
                for _ in 0..reps {
                    cache.clear();
                    let t = Instant::now();
                    let p = pack(&cold, &cache, &w, fits);
                    cold_ms.push(ms(t));
                    packed_text = p.text;
                    stages[0] = Some(p.timings);
                    let next = to_msgs(&snap["next_request"]);
                    let t = Instant::now();
                    let p = pack(&next, &cache, &w, fits);
                    warm_req_ms.push(ms(t));
                    warm_req_stats = (p.embed.hits, p.embed.misses);
                    stages[1] = Some(p.timings);
                    if !snap["next_human"].is_null() {
                        let hum = to_msgs(&snap["next_human"]);
                        let t = Instant::now();
                        let p = pack(&hum, &cache, &w, fits);
                        warm_hum_ms.push(ms(t));
                        warm_hum_stats = (p.embed.hits, p.embed.misses);
                        stages[2] = Some(p.timings);
                    }
                }
                let pred = router.classify(&packed_text).unwrap();
                println!(
                    "{}",
                    json!({
                        "session": snap["session"], "messages": cold.len(), "context_tokens": tokens, "context_bytes": full.len(),
                        "segments": segs.len(), "tokenize_entire_context_ms": tok_all_ms, "segment_ms": seg_ms,
                        "cold_select_ms_median": median(cold_ms),
                        "warm_next_request_ms_median": median(warm_req_ms), "warm_next_request_hits_misses": warm_req_stats,
                        "warm_next_human_ms_median": if warm_hum_ms.is_empty() { Value::Null } else { json!(median(warm_hum_ms)) },
                        "warm_next_human_hits_misses": warm_hum_stats,
                        "packed_tokens": pred.tokens, "tamarillo_ms": pred.inference_ms, "tier_p_strong": pred.p_strong(),
                        "cache_entries": cache.len(),
                        "stages_cold_warmreq_warmhuman": stages.iter().map(|s| s.map(|t| format!("seg {:.1} embed {:.1} select {:.1} fit {:.1}ms/{}x", t.segment_ms, t.embed_ms, t.select_ms, t.fit_ms, t.fit_checks))).collect::<Vec<_>>(),
                    })
                );
                model = Some(cache.into_model());
            }
        }
        "eval" => {
            let cache = EmbeddingCache::new(model, EMBED_MODEL, 100_000);
            let mut out = std::fs::File::create(&args[3]).unwrap();
            for (n, item) in data.as_array().unwrap().iter().enumerate() {
                let msgs = to_msgs(&item["messages"]);
                let Some(ins) = find_instruction(&msgs) else { continue };
                let req = router.classify(&msgs[ins].text).unwrap();
                let t = Instant::now();
                let p = pack(&msgs, &cache, &w, fits);
                let select_ms = ms(t);
                let packed = router.classify(&p.text).unwrap();
                let tail = router.classify(&tail_window(&router, &render_all(&msgs))).unwrap();
                let row = json!({
                    "session": item["session"], "idx": item["idx"], "bucket": item["bucket"], "ctx_chars": item["ctx_chars"],
                    "instruction": msgs[ins].text.chars().take(600).collect::<String>(),
                    "request_only": req.probabilities, "packed": packed.probabilities, "tail": tail.probabilities,
                    "packed_tokens": packed.tokens, "picked_segments": p.picked_segments, "select_ms": select_ms,
                    "packed_text": p.text, "hindsight": item["hindsight"],
                });
                writeln!(out, "{row}").unwrap();
                eprintln!("{n} {} p_strong req={:.2} packed={:.2} tail={:.2}", item["bucket"], req.p_strong(), packed.p_strong(), tail.p_strong());
            }
        }
        m => panic!("unknown mode {m}"),
    }
}
