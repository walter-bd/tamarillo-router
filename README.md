# tamarillo-router

HTTP prompt-complexity classifier for OmniRoute: [`Tamarillo/prompt-complexity-router-small`](https://huggingface.co/Tamarillo/prompt-complexity-router-small)
(ModernBERT, 141M, multilingual) on a custom FP16 CUDA engine, wrapped in a Rust (axum) service.

Built for GTX 16-series GPUs (no Tensor Cores), where cuBLAS FP16 is ~9x slower than FP32 and the stock
FP16 ONNX export produces NaN logits at 2,048 tokens. The engine uses packed `half2` math with FP32
accumulation flushes, FP32 residual/softmax/pooling, and real ±64-token sliding-window attention.

Measured on a GTX 1660 Ti Max-Q (balanced power mode), 2,048 tokens, batch 1: **~48 ms** vs
**~225 ms** for ONNX Runtime FP32 CUDA. Short prompts take ~10 ms. Max probability difference vs ONNX FP32 on the parity cases: 0.0006.

## Layout

```
cuda/engine.cu, engine.h   FP16 engine + C API (compiled by build.rs with nvcc)
src/lib.rs                 tokenizer (Rust `tokenizers`) + FFI wrapper
src/main.rs                HTTP server
tests/parity.rs            HF token-id parity + ONNX FP32 logit parity
scripts/convert.py         builds model/ from the Hugging Face checkpoint
scripts/bench_onnx.py      ONNX Runtime baseline benchmark
model/                     weights.bin, tokenizer.json, calibration.json, cases.json (generated)
```

## Build and run

Requires an NVIDIA driver, CUDA toolkit (`nvcc`), Rust, and `uv` (for the converter only).

```bash
uv run --no-project --with 'onnxruntime-gpu[cuda,cudnn]' --with 'transformers>=4.48,<5' \
  --with huggingface-hub --with safetensors --with numpy python scripts/convert.py   # once
cargo test --release -- --nocapture   # GPU parity test
cargo run --release                   # serves on 127.0.0.1:20190
```

`CUDA_ARCH` (default `sm_75`) and `CUDA_PATH` adjust the nvcc build.

| Env | Default | Meaning |
|---|---|---|
| `TAMARILLO_ADDR` | `127.0.0.1:20190` | Listen address. No auth: keep it on loopback. |
| `TAMARILLO_MODEL_DIR` | `model` | Directory produced by `scripts/convert.py` |
| `TAMARILLO_MAX_LEN` | `2048` | Token limit (the model was trained/evaluated up to 2,048) |
| `TAMARILLO_MEDIUM_THRESHOLD` | `0.45` | `p_strong` at or above this is at least `medium` |
| `TAMARILLO_STRONG_THRESHOLD` | `0.82` | `p_strong` at or above this is `strong` (must be >= medium; equal values give two tiers) |

## API

`POST /v1/classify`

```json
{ "text": "Implement a lock-free MPMC ring buffer in Rust...", "medium_threshold": 0.45, "strong_threshold": 0.82 }
```

Both thresholds are optional (0–1, medium <= strong) and fall back to the service defaults. Response:

```json
{
  "tier": "strong",
  "p_strong": 0.901,
  "complexity": 0.934,
  "thresholds": { "medium": 0.45, "strong": 0.82 },
  "label": "STRONG_MODEL_NEEDED",
  "probabilities": { "STRONG_MODEL_NEEDED": 0.901, "MODERATE_TIE": 0.066, "WEAK_MODEL_SUFFICIENT": 0.033 },
  "tokens": 24,
  "truncated": false,
  "latency_ms": { "tokenize": 0.14, "inference": 11.1 }
}
```

- `tier`: `weak` below `medium`, `medium` below `strong`, otherwise `strong`.
- `p_strong`: RouteLLM-compatible score, `P(STRONG_MODEL_NEEDED)`.
- `complexity`: `P[0] + 0.5 * P[1]`, the model card's continuous score.
- Errors: 400 bad threshold/JSON, 422 missing or unknown fields, 503 if the GPU engine failed (restart the process).

`GET /health` returns 200 `{"status":"ok",...}`, or 503 `{"status":"broken"}` after a CUDA failure.

## Limits

- One model (`small`), batch 1; concurrent requests queue on a single GPU stream.
- Tokenization reads the whole text before truncating; a ~100 KB prompt adds ~40 ms on CPU.
- Default cutoffs were fitted on 299 real omp requests against `claude-haiku-5.5` routing decisions, classifying the request alone (no session context): 60% three-tier agreement on held-out sessions, 28% routed one tier cheaper than Haiku chose. Tamarillo separates weak from the rest well (83% with one cut) but medium from strong poorly; re-fit on your own traffic.
- GPU throughput depends heavily on the laptop power profile (power-saver capped this GPU to ~1/5 speed).

## License and attribution

The runtime code is licensed under the [Apache License 2.0](LICENSE).
It uses the [Tamarillo prompt-complexity-router-small model](https://huggingface.co/Tamarillo/prompt-complexity-router-small),
published by Tamarillo Open-Model Lab under Apache-2.0. `model/calibration.json`
is copied from that model; `model/cases.json` contains outputs generated using it.
The model weights and tokenizer are downloaded separately. This project is not
affiliated with or endorsed by Tamarillo.

Third-party dependencies and the NVIDIA CUDA toolkit are subject to their own licenses.
