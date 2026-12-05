// Custom FP16 inference engine for Tamarillo/prompt-complexity-router-small (ModernBERT classifier)
// targeting GTX 16-series (sm_75 without Tensor Cores), where cuBLAS FP16 runs ~9x slower than FP32.
//
// Precision policy: matmuls and attention use packed half2 FMA; short FP16 partial sums are flushed
// into FP32 accumulators. Residual stream, LayerNorm statistics, softmax and pooling stay FP32.
// Local layers compute only the +-64 token window instead of masking full 2048x2048 attention.
#include "engine.h"
#include <cuda_fp16.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <memory>
#include <stdexcept>
#include <algorithm>

// Errors become exceptions; the C API below converts them into status codes + a message.
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string("CUDA ") + cudaGetErrorString(e_) + " at " #x); } while (0)

constexpr int D = 384, NH = 6, HD = 64, F = 1152, QKVW = 3 * D, WINDOW = 64, GLOBAL_EVERY = 3;
constexpr float EPS = 1e-5f;

// ---------------------------------------------------------------- GEMM: C = A[M,K] @ B[K,N]
#ifndef GEMM_FLUSH_TILES
#define GEMM_FLUSH_TILES 2
#endif
constexpr int BM = 128, BN = 128, BK = 16;
enum Epi { EPI_STORE, EPI_RESID, EPI_GEGLU };

__device__ __forceinline__ float gelu(float x) { return 0.5f * x * (1.f + erff(x * 0.70710678118654752f)); }

template <int EPI>
__global__ void __launch_bounds__(256, 2) gemm(const __half* __restrict__ A, const __half* __restrict__ B, int N, int K,
                                            __half* __restrict__ C, float* __restrict__ R) {
  __shared__ __align__(16) __half2 As[BK][BM];      // As[k][m] = (a, a): broadcast pairs ready for HFMA2
  __shared__ __align__(16) __half2 Bs[BK][BN / 2];
  const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
  const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
  const int ar = tid / 2, ac = (tid % 2) * 8, br = tid / 16, bc = (tid % 16) * 8;
  const __half* Ap = A + (size_t)(row0 + ar) * K + ac;
  const __half* Bp = B + (size_t)br * N + col0 + bc;
  uint4 ra = *reinterpret_cast<const uint4*>(Ap), rb = *reinterpret_cast<const uint4*>(Bp);
  float acc[8][8];
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j] = 0.f;

  // FP16 partials are flushed into FP32 every GEMM_FLUSH_TILES * 16 products (speed vs. FP16 rounding)
  __half2 h[8][4];
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) h[i][j] = __float2half2_rn(0.f);
  for (int k0 = 0; k0 < K; k0 += BK) {
    const __half* ah = reinterpret_cast<const __half*>(&ra);
#pragma unroll
    for (int q = 0; q < 8; q++) As[ac + q][ar] = __half2half2(ah[q]);
    *reinterpret_cast<uint4*>(&Bs[br][bc / 2]) = rb;
    __syncthreads();
    if (k0 + BK < K) {  // register prefetch of the next tile overlaps with this tile's math
      ra = *reinterpret_cast<const uint4*>(Ap + k0 + BK);
      rb = *reinterpret_cast<const uint4*>(Bp + (size_t)(k0 + BK) * N);
    }
#pragma unroll
    for (int k = 0; k < BK; k++) {
      uint4 a0 = *reinterpret_cast<const uint4*>(&As[k][ty * 8]);
      uint4 a1 = *reinterpret_cast<const uint4*>(&As[k][ty * 8 + 4]);
      uint4 b0 = *reinterpret_cast<const uint4*>(&Bs[k][tx * 4]);
      const __half2* a = reinterpret_cast<const __half2*>(&a0);
      const __half2* a_ = reinterpret_cast<const __half2*>(&a1);
      const __half2* b = reinterpret_cast<const __half2*>(&b0);
#pragma unroll
      for (int j = 0; j < 4; j++) {
#pragma unroll
        for (int i = 0; i < 4; i++) h[i][j] = __hfma2(a[i], b[j], h[i][j]);
#pragma unroll
        for (int i = 0; i < 4; i++) h[4 + i][j] = __hfma2(a_[i], b[j], h[4 + i][j]);
      }
    }
    if ((k0 / BK) % GEMM_FLUSH_TILES == GEMM_FLUSH_TILES - 1 || k0 + BK >= K) {
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
          float2 f = __half22float2(h[i][j]);
          acc[i][2 * j] += f.x;
          acc[i][2 * j + 1] += f.y;
          h[i][j] = __float2half2_rn(0.f);
        }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 8; i++) {
    const size_t row = row0 + ty * 8 + i;
    const int col = col0 + tx * 8;
    if (EPI == EPI_STORE) {
      uint4 o;
      __half2* o2 = reinterpret_cast<__half2*>(&o);
#pragma unroll
      for (int j = 0; j < 4; j++) o2[j] = __floats2half2_rn(acc[i][2 * j], acc[i][2 * j + 1]);
      *reinterpret_cast<uint4*>(C + row * N + col) = o;
    } else if (EPI == EPI_RESID) {
      float4* r = reinterpret_cast<float4*>(R + row * N + col);
      float4 r0 = r[0], r1 = r[1];
      r0.x += acc[i][0]; r0.y += acc[i][1]; r0.z += acc[i][2]; r0.w += acc[i][3];
      r1.x += acc[i][4]; r1.y += acc[i][5]; r1.z += acc[i][6]; r1.w += acc[i][7];
      r[0] = r0; r[1] = r1;
    } else {  // GEGLU: interleaved columns (input_c, gate_c) -> gelu(input_c) * gate_c, output width N/2
      uint2 o;
      __half2* o2 = reinterpret_cast<__half2*>(&o);
      o2[0] = __floats2half2_rn(gelu(acc[i][0]) * acc[i][1], gelu(acc[i][2]) * acc[i][3]);
      o2[1] = __floats2half2_rn(gelu(acc[i][4]) * acc[i][5], gelu(acc[i][6]) * acc[i][7]);
      *reinterpret_cast<uint2*>(C + row * (N / 2) + col / 2) = o;
    }
  }
}

// ---------------------------------------------------------------- LayerNorm (no bias), one warp per row
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}
__device__ __forceinline__ void ln_row(float (&v)[12], const __half* w, int lane) {
  float s = 0;
#pragma unroll
  for (int i = 0; i < 12; i++) s += v[i];
  const float mean = warp_sum(s) / D;
  float q = 0;
#pragma unroll
  for (int i = 0; i < 12; i++) { v[i] -= mean; q += v[i] * v[i]; }
  const float rstd = rsqrtf(warp_sum(q) / D + EPS);
#pragma unroll
  for (int i = 0; i < 12; i++) v[i] *= rstd * __half2float(w[lane + 32 * i]);
}
// resid = LN(emb[id]); xh = half(resid)  (layer 0 has no attn_norm)
__global__ void embed_ln(const int* ids, const __half* emb, const __half* w, float* resid, __half* xh, int S) {
  const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= S) return;
  const __half* e = emb + (size_t)ids[row] * D;
  float v[12];
#pragma unroll
  for (int i = 0; i < 12; i++) v[i] = __half2float(e[lane + 32 * i]);
  ln_row(v, w, lane);
#pragma unroll
  for (int i = 0; i < 12; i++) { resid[(size_t)row * D + lane + 32 * i] = v[i]; xh[(size_t)row * D + lane + 32 * i] = __float2half(v[i]); }
}
__global__ void layernorm(const float* resid, const __half* w, __half* out, int S) {
  const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= S) return;
  float v[12];
#pragma unroll
  for (int i = 0; i < 12; i++) v[i] = resid[(size_t)row * D + lane + 32 * i];
  ln_row(v, w, lane);
#pragma unroll
  for (int i = 0; i < 12; i++) out[(size_t)row * D + lane + 32 * i] = __float2half(v[i]);
}

// ---------------------------------------------------------------- RoPE on q,k (rotate-half), q also scaled by 1/8
__global__ void rope(__half* qkv, const float2* cs /*[S][32] (cos, sin)*/) {
  const int s = blockIdx.x, t = threadIdx.x;  // 384 threads: (q|k) x 6 heads x 32 pairs
  const int which = t / 192, h = (t % 192) / 32, i = t % 32;
  __half* p = qkv + (size_t)s * QKVW + which * D + h * HD;
  const float2 c = cs[s * 32 + i];
  const float x1 = __half2float(p[i]), x2 = __half2float(p[i + 32]);
  const float scale = which == 0 ? 0.125f : 1.f;  // head_dim^-0.5, exact power of two
  p[i] = __float2half((x1 * c.x - x2 * c.y) * scale);
  p[i + 32] = __float2half((x2 * c.x + x1 * c.y) * scale);
}

// ---------------------------------------------------------------- Flash-style attention, FP16 math, FP32 softmax
constexpr int AQ = 64, AKV = 64;
#ifndef ATT_QK_FLUSH
#define ATT_QK_FLUSH 2  // 4-half2 chunks of q.k accumulated in FP16 before an FP32 flush (8 = whole head)
#endif
__global__ void __launch_bounds__(256, 2) attention(const __half* __restrict__ qkv, __half* __restrict__ out, int len, int window) {
  __shared__ __align__(16) __half2 Qs[AQ][HD / 2 + 4];  // +4 half2 padding: conflict-free strided row reads
  __shared__ __align__(16) __half2 Vs[AKV][HD / 2];
  // K tile is dead once scores exist, so P reuses its storage: 26.6 KB/block lets 2 blocks share an SM
  __shared__ __align__(16) unsigned char kp[AKV * (HD / 2 + 4) * sizeof(__half2)];
  auto Ks = reinterpret_cast<__half2(*)[HD / 2 + 4]>(kp);
  auto Ps = reinterpret_cast<__half(*)[AKV + 8]>(kp);
  static_assert(AQ * (AKV + 8) * sizeof(__half) <= sizeof(kp), "P must fit in the K tile");
  const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16, h = blockIdx.y, q0 = blockIdx.x * AQ;
  for (int t = tid; t < AQ * 8; t += 256) {
    const int r = t / 8, c = t % 8;
    *reinterpret_cast<uint4*>(&Qs[r][c * 4]) = *reinterpret_cast<const uint4*>(qkv + (size_t)(q0 + r) * QKVW + h * HD + c * 8);
  }
  float m[4], l[4], o[4][4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    m[i] = -INFINITY; l[i] = 0.f;
#pragma unroll
    for (int d = 0; d < 4; d++) o[i][d] = 0.f;
  }
  const int ntiles = (len + AKV - 1) / AKV;
  int kb = 0, ke = ntiles;
  if (window >= 0) {
    kb = max(0, q0 - window) / AKV;
    ke = min(ntiles, (q0 + AQ - 1 + window) / AKV + 1);
  }
  for (int kt = kb; kt < ke; kt++) {
    const int k0 = kt * AKV;
    __syncthreads();
    for (int t = tid; t < AKV * 8; t += 256) {
      const int r = t / 8, c = t % 8;
      const __half* src = qkv + (size_t)(k0 + r) * QKVW + h * HD + c * 8;
      *reinterpret_cast<uint4*>(&Ks[r][c * 4]) = *reinterpret_cast<const uint4*>(src + D);
      *reinterpret_cast<uint4*>(&Vs[r][c * 4]) = *reinterpret_cast<const uint4*>(src + 2 * D);
    }
    __syncthreads();
    // scores: thread rows ty*4+i, cols tx+16*j
    float s[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 4; j++) s[i][j] = 0.f;
#pragma unroll
    for (int dc = 0; dc < 8; dc += ATT_QK_FLUSH) {
      __half2 hs[4][4];
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) hs[i][j] = __float2half2_rn(0.f);
#pragma unroll
      for (int c = dc; c < dc + ATT_QK_FLUSH; c++) {
        uint4 qv[4], kv[4];
#pragma unroll
        for (int i = 0; i < 4; i++) qv[i] = *reinterpret_cast<const uint4*>(&Qs[ty * 4 + i][c * 4]);
#pragma unroll
        for (int j = 0; j < 4; j++) kv[j] = *reinterpret_cast<const uint4*>(&Ks[tx + 16 * j][c * 4]);
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const __half2* q2 = reinterpret_cast<const __half2*>(&qv[i]);
            const __half2* k2 = reinterpret_cast<const __half2*>(&kv[j]);
#pragma unroll
            for (int e = 0; e < 4; e++) hs[i][j] = __hfma2(q2[e], k2[e], hs[i][j]);
          }
      }
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) { float2 f = __half22float2(hs[i][j]); s[i][j] += f.x + f.y; }
    }
    __syncthreads();  // every thread is done reading Ks before Ps overwrites it
    // mask + online softmax (rows shared by the 16 lanes with equal ty: one half-warp)
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int gr = q0 + ty * 4 + i;
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int gc = k0 + tx + 16 * j;
        if (gc >= len || (window >= 0 && abs(gr - gc) > window)) s[i][j] = -INFINITY;
        mx = fmaxf(mx, s[i][j]);
      }
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
      const float mn = fmaxf(m[i], mx);
      const float alpha = (mn == -INFINITY) ? 1.f : __expf(m[i] - mn);
      float sum = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float p = (s[i][j] == -INFINITY) ? 0.f : __expf(s[i][j] - mn);
        sum += p;
        Ps[ty * 4 + i][tx + 16 * j] = __float2half(p);
      }
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
      l[i] = l[i] * alpha + sum;
      m[i] = mn;
#pragma unroll
      for (int d = 0; d < 4; d++) o[i][d] *= alpha;
    }
    __syncthreads();
    // O += P @ V: thread rows ty*4+i, dims half2 index tx and tx+16
#pragma unroll
    for (int c0 = 0; c0 < AKV; c0 += 8) {
      __half2 ho[4][2];
#pragma unroll
      for (int i = 0; i < 4; i++) ho[i][0] = ho[i][1] = __float2half2_rn(0.f);
      uint4 pv[4];
#pragma unroll
      for (int i = 0; i < 4; i++) pv[i] = *reinterpret_cast<const uint4*>(&Ps[ty * 4 + i][c0]);
#pragma unroll
      for (int cc = 0; cc < 8; cc++) {
        const __half2 v0 = Vs[c0 + cc][tx], v1 = Vs[c0 + cc][tx + 16];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const __half2 p = __half2half2(reinterpret_cast<const __half*>(&pv[i])[cc]);
          ho[i][0] = __hfma2(p, v0, ho[i][0]);
          ho[i][1] = __hfma2(p, v1, ho[i][1]);
        }
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 a = __half22float2(ho[i][0]), b = __half22float2(ho[i][1]);
        o[i][0] += a.x; o[i][1] += a.y; o[i][2] += b.x; o[i][3] += b.y;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float inv = l[i] > 0.f ? 1.f / l[i] : 0.f;  // fully masked (padding) rows -> 0, never NaN
    __half2* dst = reinterpret_cast<__half2*>(out + (size_t)(q0 + ty * 4 + i) * D + h * HD);
    dst[tx] = __floats2half2_rn(o[i][0] * inv, o[i][1] * inv);
    dst[tx + 16] = __floats2half2_rn(o[i][2] * inv, o[i][3] * inv);
  }
}

// ---------------------------------------------------------------- final LN + masked mean pooling (FP32 sums)
__global__ void final_ln_pool(const float* resid, const __half* w, float* pooled, int len) {
  __shared__ float part[D];
  for (int c = threadIdx.x; c < D; c += blockDim.x) part[c] = 0.f;
  __syncthreads();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (int row = blockIdx.x * 64 + warp; row < min(len, (int)blockIdx.x * 64 + 64); row += 8) {
    float v[12];
#pragma unroll
    for (int i = 0; i < 12; i++) v[i] = resid[(size_t)row * D + lane + 32 * i];
    ln_row(v, w, lane);
#pragma unroll
    for (int i = 0; i < 12; i++) atomicAdd(&part[lane + 32 * i], v[i]);
  }
  __syncthreads();
  for (int c = threadIdx.x; c < D; c += blockDim.x) atomicAdd(&pooled[c], part[c]);
}
// head: logits = cls(LN(GELU(dense(mean))))
__global__ void head(const float* pooled, const __half* wd, const __half* wn, const __half* wc, const __half* bc,
                     int len, int nl, float* logits) {
  __shared__ float x[D], y[D], red[2][D / 32];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  x[t] = pooled[t] / len;
  __syncthreads();
  float a = 0;
  for (int i = 0; i < D; i++) a += x[i] * __half2float(wd[i * D + t]);
  a = gelu(a);
  float s = a;
  s = warp_sum(s);
  if (lane == 0) red[0][warp] = s;
  __syncthreads();
  float mean = 0;
  for (int i = 0; i < D / 32; i++) mean += red[0][i];
  mean /= D;
  const float dv = a - mean;
  float q = warp_sum(dv * dv);
  if (lane == 0) red[1][warp] = q;
  __syncthreads();
  float var = 0;
  for (int i = 0; i < D / 32; i++) var += red[1][i];
  y[t] = dv * rsqrtf(var / D + EPS) * __half2float(wn[t]);
  __syncthreads();
  if (t < nl) {
    float z = __half2float(bc[t]);
    for (int i = 0; i < D; i++) z += y[i] * __half2float(wc[i * nl + t]);
    logits[t] = z;
  }
}

// ---------------------------------------------------------------- host
struct Layer { const __half *attn_norm, *wqkv, *wo, *mlp_norm, *wi, *wo2; };

struct Engine {
  int V = 0, L = 0, NL = 0, max_len = 0;
  const __half *emb, *emb_norm, *final_norm, *head_dense, *head_norm, *cls_w, *cls_b;
  std::vector<Layer> layers;
  __half* weights = nullptr;
  int* ids = nullptr;
  float *resid = nullptr, *pooled = nullptr, *logits = nullptr;
  __half *xh = nullptr, *qkv = nullptr, *att = nullptr, *g = nullptr;
  float2* cs = nullptr;
  cudaStream_t st = nullptr;
  std::vector<int> padded;
  bool broken = false;  // a failed launch can leave the CUDA context unusable
  std::string error;

  ~Engine() {
    for (void* p : std::initializer_list<void*>{weights, ids, resid, pooled, logits, xh, qkv, att, g, cs}) if (p) cudaFree(p);
    if (st) cudaStreamDestroy(st);
  }

  void load(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) throw std::runtime_error(std::string("cannot open weights: ") + path);
    std::unique_ptr<FILE, int (*)(FILE*)> guard(f, fclose);
    int hdr[6];
    if (fread(hdr, 4, 6, f) != 6 || hdr[0] != 0x4D425254 || hdr[2] != D || hdr[4] != F || hdr[5] < 1 || hdr[5] > 16)
      throw std::runtime_error("bad weights header");
    V = hdr[1]; L = hdr[3]; NL = hdr[5];
    fseek(f, 0, SEEK_END);
    const long end = ftell(f);
    if (end < 24) throw std::runtime_error("weights file truncated");
    const size_t bytes = (size_t)end - 24;
    fseek(f, 24, SEEK_SET);
    std::vector<__half> host(bytes / 2);
    if (fread(host.data(), 2, host.size(), f) != host.size()) throw std::runtime_error("short read on weights");
    CK(cudaMalloc(&weights, bytes));
    CK(cudaMemcpy(weights, host.data(), bytes, cudaMemcpyHostToDevice));
    size_t off = 0;
    auto take = [&](size_t n) { const __half* p = weights + off; off += n; return p; };
    emb = take((size_t)V * D); emb_norm = take(D);
    for (int i = 0; i < L; i++)
      layers.push_back({take(D), take((size_t)D * QKVW), take((size_t)D * D), take(D), take((size_t)D * 2 * F), take((size_t)F * D)});
    final_norm = take(D); head_dense = take((size_t)D * D); head_norm = take(D); cls_w = take((size_t)D * NL); cls_b = take(NL);
    if (off * 2 != bytes) throw std::runtime_error("weights size does not match header");
  }

  void alloc(int max_s) {
    max_len = max_s;
    CK(cudaMalloc(&ids, max_s * sizeof(int)));
    CK(cudaMalloc(&resid, (size_t)max_s * D * 4)); CK(cudaMalloc(&pooled, D * 4)); CK(cudaMalloc(&logits, 16 * 4));
    CK(cudaMalloc(&xh, (size_t)max_s * D * 2)); CK(cudaMalloc(&qkv, (size_t)max_s * QKVW * 2));
    CK(cudaMalloc(&att, (size_t)max_s * D * 2)); CK(cudaMalloc(&g, (size_t)max_s * F * 2));
    // RoPE table exactly as HF: float32 inv_freq * position, cos/sin of that float32 angle
    std::vector<float2> t((size_t)max_s * 32);
    for (int s = 0; s < max_s; s++)
      for (int i = 0; i < 32; i++) {
        const float inv = 1.0f / powf(160000.0f, (float)(2 * i) / 64.0f);
        const float ang = (float)s * inv;
        t[(size_t)s * 32 + i] = make_float2((float)cos((double)ang), (float)sin((double)ang));
      }
    CK(cudaMalloc(&cs, t.size() * sizeof(float2)));
    CK(cudaMemcpy(cs, t.data(), t.size() * sizeof(float2), cudaMemcpyHostToDevice));
    CK(cudaFuncSetAttribute(attention, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CK(cudaStreamCreate(&st));
  }

  // One prompt (batch 1). ids are padded to a multiple of 128 with pad id 0; padding is masked
  // out of attention keys and pooling, and never mixes into valid rows (all other ops are row-local).
  void forward(const int* ids_host, int len, float* logits_host) {
    const int S = (len + BM - 1) / BM * BM;
    padded.assign(S, 0);
    std::copy(ids_host, ids_host + len, padded.begin());
    CK(cudaMemcpyAsync(ids, padded.data(), S * sizeof(int), cudaMemcpyHostToDevice, st));
    embed_ln<<<S / 8, 256, 0, st>>>(ids, emb, emb_norm, resid, xh, S);
    for (int li = 0; li < L; li++) {
      const Layer& w = layers[li];
      if (li > 0) layernorm<<<S / 8, 256, 0, st>>>(resid, w.attn_norm, xh, S);
      gemm<EPI_STORE><<<dim3(QKVW / BN, S / BM), 256, 0, st>>>(xh, w.wqkv, QKVW, D, qkv, nullptr);
      rope<<<S, 384, 0, st>>>(qkv, cs);
      attention<<<dim3(S / AQ, NH), 256, 0, st>>>(qkv, att, len, li % GLOBAL_EVERY == 0 ? -1 : WINDOW);
      gemm<EPI_RESID><<<dim3(D / BN, S / BM), 256, 0, st>>>(att, w.wo, D, D, nullptr, resid);
      layernorm<<<S / 8, 256, 0, st>>>(resid, w.mlp_norm, xh, S);
      gemm<EPI_GEGLU><<<dim3(2 * F / BN, S / BM), 256, 0, st>>>(xh, w.wi, 2 * F, D, g, nullptr);
      gemm<EPI_RESID><<<dim3(D / BN, S / BM), 256, 0, st>>>(g, w.wo2, D, F, nullptr, resid);
    }
    CK(cudaMemsetAsync(pooled, 0, D * 4, st));
    final_ln_pool<<<(len + 63) / 64, 256, 0, st>>>(resid, final_norm, pooled, len);
    head<<<1, D, 0, st>>>(pooled, head_dense, head_norm, cls_w, cls_b, len, NL, logits);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(logits_host, logits, NL * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
  }
};

static thread_local std::string g_create_error;

extern "C" {

MbEngine* mb_create(const char* weights_path, int max_len) {
  if (max_len < 1 || max_len > 8192) { g_create_error = "max_len must be in [1, 8192]"; return nullptr; }
  auto* e = new Engine();
  try {
    e->load(weights_path);
    e->alloc((max_len + BM - 1) / BM * BM);
    e->max_len = max_len;
    return reinterpret_cast<MbEngine*>(e);
  } catch (const std::exception& ex) {
    g_create_error = ex.what();
    delete e;
    return nullptr;
  }
}

const char* mb_create_error(void) { return g_create_error.c_str(); }

int mb_num_labels(const MbEngine* h) { return reinterpret_cast<const Engine*>(h)->NL; }
int mb_max_len(const MbEngine* h) { return reinterpret_cast<const Engine*>(h)->max_len; }

int mb_classify(MbEngine* h, const int32_t* ids, int len, float* logits_out) {
  auto* e = reinterpret_cast<Engine*>(h);
  if (e->broken) return MB_ERR_BROKEN;
  if (len < 1 || len > e->max_len) { e->error = "token count out of range"; return MB_ERR_INPUT; }
  for (int i = 0; i < len; i++)
    if (ids[i] < 0 || ids[i] >= e->V) { e->error = "token id out of vocabulary"; return MB_ERR_INPUT; }
  try {
    e->forward(ids, len, logits_out);
    return MB_OK;
  } catch (const std::exception& ex) {
    e->error = ex.what();
    e->broken = true;
    return MB_ERR_BROKEN;
  }
}

const char* mb_last_error(const MbEngine* h) { return reinterpret_cast<const Engine*>(h)->error.c_str(); }

void mb_destroy(MbEngine* h) { delete reinterpret_cast<Engine*>(h); }

}  // extern "C"
