//! Long-context selection: pick the parts of a session that say most about the current task and pack
//! them into one classifier window (chronological, instruction last).
//!
//! Pipeline: segment each message independently (stable boundaries as the session grows) ->
//! embed segments through a content-addressed LRU cache -> score (similarity to the instruction +
//! recency + role prior) -> MMR selection under a token budget -> pack.
use lru::LruCache;
use model2vec_rs::model::StaticModel;
use std::{num::NonZeroUsize, sync::Arc, sync::Mutex, time::Instant};
use xxhash_rust::xxh3::Xxh3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Debug)]
pub struct Msg {
    pub role: Role,
    /// User text a human wrote (not a tool result, reminder or injected prompt).
    pub human: bool,
    pub text: String,
}

#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub msg: usize,
    pub start: usize,
    pub end: usize,
}

/// Target segment size in bytes (~400 tokens of code/prose).
pub const SEGMENT_BYTES: usize = 1600;

/// Splits every message on its own: blank line first, then newline, then a char boundary.
pub fn segment(msgs: &[Msg]) -> Vec<Segment> {
    let mut out = Vec::new();
    for (mi, m) in msgs.iter().enumerate() {
        let t = m.text.as_str();
        let mut start = 0;
        while start < t.len() {
            let mut end = (start + SEGMENT_BYTES).min(t.len());
            if end < t.len() {
                while !t.is_char_boundary(end) {
                    end -= 1;
                }
                let win = &t[start..end];
                let min = SEGMENT_BYTES / 4;
                let cut = win
                    .rfind("\n\n")
                    .filter(|&i| i > min)
                    .map(|i| i + 2)
                    .or_else(|| win.rfind('\n').filter(|&i| i > min).map(|i| i + 1))
                    .unwrap_or(win.len());
                end = start + cut;
            }
            if !t[start..end].trim().is_empty() {
                out.push(Segment { msg: mi, start, end });
            }
            start = end;
        }
    }
    out
}

pub struct EmbeddingCache {
    model: StaticModel,
    model_id: String,
    lru: Mutex<LruCache<u128, Arc<[f32]>>>,
}

pub struct EmbedStats {
    pub hits: usize,
    pub misses: usize,
}

impl EmbeddingCache {
    pub fn clear(&self) {
        self.lru.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    pub fn into_model(self) -> StaticModel {
        self.model
    }

    pub fn new(model: StaticModel, model_id: &str, capacity: usize) -> Self {
        Self { model, model_id: model_id.into(), lru: Mutex::new(LruCache::new(NonZeroUsize::new(capacity.max(1)).unwrap())) }
    }

    pub fn len(&self) -> usize {
        self.lru.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    fn key(&self, text: &str) -> u128 {
        let mut h = Xxh3::new();
        h.update(self.model_id.as_bytes());
        h.update(&[0]);
        h.update(text.as_bytes());
        h.digest128()
    }

    /// Unit-normalized embeddings for `texts`; only cache misses are encoded.
    pub fn embed(&self, texts: &[&str]) -> (Vec<Arc<[f32]>>, EmbedStats) {
        let keys: Vec<u128> = texts.iter().map(|t| self.key(t)).collect();
        let mut out: Vec<Option<Arc<[f32]>>> = vec![None; texts.len()];
        let mut miss_idx = Vec::new();
        {
            let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
            for (i, k) in keys.iter().enumerate() {
                match lru.get(k) {
                    Some(v) => out[i] = Some(v.clone()),
                    None => miss_idx.push(i),
                }
            }
        }
        // identical texts inside one request are encoded once
        let mut uniq: Vec<usize> = Vec::new();
        for &i in &miss_idx {
            if !uniq.iter().any(|&u| keys[u] == keys[i]) {
                uniq.push(i);
            }
        }
        let owned: Vec<String> = uniq.iter().map(|&i| texts[i].to_string()).collect();
        let vecs = if owned.is_empty() { Vec::new() } else { self.model.encode_with_args(&owned, Some(1024), 1024, Some(true)) };
        let fresh: Vec<Arc<[f32]>> = vecs.into_iter().map(Arc::from).collect();
        {
            let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
            for (&i, v) in uniq.iter().zip(&fresh) {
                lru.put(keys[i], v.clone());
            }
        }
        for &i in &miss_idx {
            let u = uniq.iter().position(|&u| keys[u] == keys[i]).unwrap();
            out[i] = Some(fresh[u].clone());
        }
        let stats = EmbedStats { hits: texts.len() - miss_idx.len(), misses: uniq.len() };
        (out.into_iter().map(Option::unwrap).collect(), stats)
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub struct Weights {
    pub recency: f32,
    pub mmr_lambda: f32,
    pub instruction_tokens: usize,
    pub tail_tokens: usize,
    /// Cap on non-instruction context in the window (tail + retrieved).
    pub context_tokens: usize,
    pub budget_tokens: usize,
}

impl Default for Weights {
    fn default() -> Self {
        Self { recency: 0.15, mmr_lambda: 0.7, instruction_tokens: 512, tail_tokens: 256, context_tokens: 2048, budget_tokens: 2048 }
    }
}

fn role_prior(m: &Msg) -> f32 {
    match (m.role, m.human) {
        (Role::User, true) => 0.20,
        (Role::Assistant, _) => 0.05,
        (Role::Tool, _) => 0.0,
        (Role::User, false) => -0.05,
        (Role::System, _) => -0.15,
    }
}

fn label(r: Role) -> &'static str {
    match r {
        Role::System => "System",
        Role::User => "User",
        Role::Assistant => "Assistant",
        Role::Tool => "Tool output",
    }
}

/// Byte-cheap token estimate used for selection; the final window is checked with the real tokenizer.
fn est_tokens(s: &str) -> usize {
    s.len() * 10 / 28 + 1 // ~2.8 bytes/token: measured 2.93 on omp sessions, rounded down to overestimate
}

/// Keep head and tail of `s` within roughly `max_tokens`.
fn head_tail(s: &str, max_tokens: usize) -> String {
    let max = max_tokens * 28 / 10;
    if s.len() <= max {
        return s.to_string();
    }
    let mut h = max / 2;
    while !s.is_char_boundary(h) {
        h -= 1;
    }
    let mut t = s.len() - max / 2;
    while !s.is_char_boundary(t) {
        t += 1;
    }
    format!("{} […] {}", &s[..h], &s[t..])
}

pub struct Packed {
    pub text: String,
    pub instruction_msg: Option<usize>,
    pub picked_segments: usize,
    pub candidate_segments: usize,
    pub embed: EmbedStats,
    pub timings: Timings,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Timings {
    pub segment_ms: f64,
    pub embed_ms: f64,
    pub select_ms: f64,
    pub fit_ms: f64,
    pub fit_checks: usize,
}

/// The current task: last human-written user message, else the last user message.
pub fn find_instruction(msgs: &[Msg]) -> Option<usize> {
    msgs.iter().rposition(|m| m.role == Role::User && m.human).or_else(|| msgs.iter().rposition(|m| m.role == Role::User))
}

/// Builds one classifier window. `fits(text)` must report whether `text` fits the classifier.
pub fn pack(msgs: &[Msg], cache: &EmbeddingCache, w: &Weights, fits: impl Fn(&str) -> bool) -> Packed {
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let mut tm = Timings::default();
    let t = Instant::now();
    let segs = segment(msgs);
    let ins = find_instruction(msgs);
    let instruction = ins.map(|i| head_tail(&msgs[i].text, w.instruction_tokens)).unwrap_or_default();
    tm.segment_ms = ms(t);

    let t = Instant::now();
    let texts: Vec<&str> = segs.iter().map(|s| &msgs[s.msg].text[s.start..s.end]).collect();
    let mut all: Vec<&str> = texts.clone();
    all.push(&instruction);
    let (embs, stats) = cache.embed(&all);
    let q = embs.last().unwrap().clone();
    tm.embed_ms = ms(t);

    let t = Instant::now();

    let n = msgs.len().max(1) as f32;
    let cand: Vec<usize> = (0..segs.len()).filter(|&i| Some(segs[i].msg) != ins).collect();
    let score: Vec<f32> = segs
        .iter()
        .enumerate()
        .map(|(i, s)| dot(&q, &embs[i]) + w.recency * (s.msg as f32 / n) + role_prior(&msgs[s.msg]))
        .collect();

    // recent tail: newest non-instruction segments, budgeted separately so the current state is always present
    let mut picked: Vec<usize> = Vec::new();
    let mut used = est_tokens(&instruction) + 16;
    let budget = w.budget_tokens.min(used + w.context_tokens);
    let tail_slot = w.tail_tokens.min(w.context_tokens / 2);
    let mut tail_used = 0;
    for &i in cand.iter().rev() {
        let t = est_tokens(texts[i]);
        if tail_used + t > tail_slot {
            break;
        }
        tail_used += t;
        picked.push(i);
    }
    used += tail_used;

    // MMR over the rest, best-scoring first; redundancy is updated incrementally per pick (O(pool) each)
    let mut pool: Vec<usize> = cand.iter().copied().filter(|i| !picked.contains(i)).collect();
    pool.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
    pool.truncate(256);
    let mut redundancy: Vec<f32> =
        pool.iter().map(|&i| picked.iter().map(|&j| dot(&embs[i], &embs[j])).fold(0.0f32, f32::max)).collect();
    while used < budget && !pool.is_empty() {
        let (mut best_k, mut best_v) = (0, f32::NEG_INFINITY);
        for (k, &i) in pool.iter().enumerate() {
            let v = w.mmr_lambda * score[i] - (1.0 - w.mmr_lambda) * redundancy[k];
            if v > best_v {
                (best_k, best_v) = (k, v);
            }
        }
        let best = pool.swap_remove(best_k);
        redundancy.swap_remove(best_k);
        let t = est_tokens(texts[best]);
        if used + t <= budget {
            used += t;
            picked.push(best);
            for (k, &i) in pool.iter().enumerate() {
                redundancy[k] = redundancy[k].max(dot(&embs[i], &embs[best]));
            }
        }
    }
    tm.select_ms = ms(t);

    // pack chronologically, instruction last; drop lowest-scoring picks until the real tokenizer agrees
    let render = |picked: &[usize]| -> String {
        let mut order = picked.to_vec();
        order.sort_by_key(|&i| (segs[i].msg, segs[i].start));
        let mut s = String::new();
        let mut prev: Option<usize> = None;
        for i in order {
            let m = segs[i].msg;
            if prev.is_some_and(|p| m > p + 1) {
                s.push_str("[…]\n\n");
            }
            if prev != Some(m) {
                s.push_str(label(msgs[m].role));
                s.push_str(": ");
            }
            s.push_str(texts[i].trim());
            s.push_str("\n\n");
            prev = Some(m);
        }
        if let Some(i) = ins {
            if prev.is_some_and(|p| i > p + 1) {
                s.push_str("[…]\n\n");
            }
            s.push_str("User: ");
            s.push_str(&instruction);
        }
        s
    };
    let t = Instant::now();
    let mut text = render(&picked);
    tm.fit_checks = 1;
    while !fits(&text) && !picked.is_empty() {
        let worst = (0..picked.len()).min_by(|&a, &b| score[picked[a]].total_cmp(&score[picked[b]])).unwrap();
        picked.remove(worst);
        text = render(&picked);
        tm.fit_checks += 1;
    }
    tm.fit_ms = ms(t);
    Packed { text, instruction_msg: ins, picked_segments: picked.len(), candidate_segments: cand.len(), embed: stats, timings: tm }
}
