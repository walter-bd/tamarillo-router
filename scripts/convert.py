"""Prepare model/ for the service from Tamarillo/prompt-complexity-router-small.

Writes:
  model/weights.bin       int32 header [magic, V, D, L, F, NL] + FP16 tensors in engine order:
                          emb[V,D], emb_norm[D],
                          per layer: attn_norm[D] (ones for layer 0), Wqkv^T[D,3D], Wo^T[D,D],
                                     mlp_norm[D], Wi^T[D,2F] interleaved (input_c, gate_c), Wo_mlp^T[F,D]
                          final_norm[D], head_dense^T[D,D], head_norm[D], cls^T[D,NL], cls_bias[NL]
  model/tokenizer.json    HF tokenizer (loaded by the Rust `tokenizers` crate)
  model/calibration.json  published P(STRONG) thresholds
  model/cases.json        parity cases: text, max_len, HF token ids, ONNX FP32 reference logits

Run: uv run --no-project --with 'onnxruntime-gpu[cuda,cudnn]' --with 'transformers>=4.48,<5' \
       --with huggingface-hub --with safetensors --with numpy python scripts/convert.py
"""
import json
import shutil
import struct
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file
from transformers import AutoTokenizer

REPO = "Tamarillo/prompt-complexity-router-small"
OUT = Path(__file__).resolve().parent.parent / "model"
OUT.mkdir(exist_ok=True)

w = load_file(hf_hub_download(REPO, "model.safetensors"))
V, D = w["model.embeddings.tok_embeddings.weight"].shape
L = 1 + max(int(k.split(".")[2]) for k in w if k.startswith("model.layers."))
F = w["model.layers.0.mlp.Wo.weight"].shape[1]
NL = w["classifier.weight"].shape[0]
assert (D, L, F, NL) == (384, 22, 1152, 3), (D, L, F, NL)

parts = [w["model.embeddings.tok_embeddings.weight"], w["model.embeddings.norm.weight"]]
for i in range(L):
    p = f"model.layers.{i}."
    wi_t = w[p + "mlp.Wi.weight"].T  # [D, 2F]: [:, :F] -> GELU input, [:, F:] -> gate
    inter = np.empty_like(wi_t)
    inter[:, 0::2], inter[:, 1::2] = wi_t[:, :F], wi_t[:, F:]
    parts += [
        w.get(p + "attn_norm.weight", np.ones(D, np.float32)),
        w[p + "attn.Wqkv.weight"].T, w[p + "attn.Wo.weight"].T,
        w[p + "mlp_norm.weight"], inter, w[p + "mlp.Wo.weight"].T,
    ]
parts += [w["model.final_norm.weight"], w["head.dense.weight"].T, w["head.norm.weight"],
          w["classifier.weight"].T, w["classifier.bias"]]
with open(OUT / "weights.bin", "wb") as f:
    f.write(struct.pack("6i", 0x4D42_5254, V, D, L, F, NL))
    for t in parts:
        f.write(np.ascontiguousarray(t, dtype=np.float16).tobytes())

for name in ("tokenizer.json", "calibration.json"):
    shutil.copy(hf_hub_download(REPO, name), OUT / name)

tok = AutoTokenizer.from_pretrained(REPO)
multi = ("Analiza este sistema distribuido y explica cómo preservar la consistencia durante fallos de red. "
         "Compare les compromis entre latence, disponibilité et cohérence. "
         "Erkläre die Fehlerbehandlung und entwirf Tests für gleichzeitige Schreibzugriffe. "
         "日本語で復旧手順とデータ損失を防ぐ方法を説明してください。 ") * 180
code_pt = ("Implemente em Rust um buffer circular MPMC sem locks, com ordenações acquire-release, "
           "e prove a ausência do problema ABA. fn push(&self, v: T) -> Result<(), T> { loop { let t = self.tail.load(Ordering::Acquire); } } ") * 120
cases = [
    ("empty", "", 2048),
    ("short_en", "What is the capital of Portugal?", 2048),
    ("hard_en", "Implement a lock-free MPMC ring buffer in Rust with acquire-release orderings and prove ABA safety.", 2048),
    ("zh", "请用中文解释量子纠缠，并推导贝尔不等式在局域隐变量理论下的违背条件。", 2048),
    ("multi_300", multi, 300),
    ("code_pt_1000", code_pt, 1000),
    ("code_pt_2048", code_pt, 2048),
    ("multi_2048", multi, 2048),
]
ort.preload_dlls()
sess = ort.InferenceSession(hf_hub_download(REPO, "onnx/model.onnx"), providers=["CUDAExecutionProvider"])
out = []
for name, text, max_len in cases:
    enc = tok(text, truncation=True, max_length=max_len, return_tensors="np")
    logits = sess.run(None, {i.name: enc[i.name] for i in sess.get_inputs()})[0][0]
    out.append({"name": name, "text": text, "max_len": max_len,
                "ids": enc["input_ids"][0].tolist(), "ref_logits": [float(x) for x in logits]})
    print(f"{name:14s} len={len(out[-1]['ids']):5d} ref_logits={np.round(logits, 5).tolist()}")
(OUT / "cases.json").write_text(json.dumps(out, ensure_ascii=False))
