// Row kernels of the video transformers: one block of threads owns one token, or two that share the reading of the head weights, so whatever needs a whole row (its RMS, its largest value)
// is settled in shared memory and every token is read from memory once.
//   vb_quant      norm, per-token modulation (or the feed-forward activation, or a factor per head), rotation in groups of 256, int8 rounding with
//                 one scale per token; on the way, 32 per-head gates 2 sigmoid(y @ heads + bias) from the modulated row y
//   vb_norm_rope  norm over all heads and the split-half rotary embedding, with one small cosine/sine table per axis
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "launch.h"
namespace vb {
constexpr int TH = 128;
__device__ __forceinline__ float f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float f32(__half v) { return __half2float(v); }
struct Quant { const void *x, *weight, *scale, *shift, *heads, *head_bias; const int* row; float* gates; int8_t* q; float* s; long n; int K, act, D; float eps; int half; };  // half: fp16 instead of bf16; eps below 0: the row keeps its size
// act: 0 norm + modulation, 1 as is, 2 tanh GELU, 3 SwiGLU
using BF = __nv_bfloat16;
struct Rope { const BF *x, *weight; BF* o; const float2* tab[3]; const int* pos[3]; long n; int K, D, skip; float eps, gain; };

// H4 of the "regular" Hadamard matrix is s - 2 x[3 - i]; its Kronecker powers are radix-4 passes.  Each call covers two digits, scaled by 1/4.
__device__ __forceinline__ void h4(float& a, float& b, float& c, float& d) { float s = a + b + c + d, A = s - 2 * d, B = s - 2 * c, C = s - 2 * b, D = s - 2 * a; a = A; b = B; c = C; d = D; }
__device__ __forceinline__ void h16(float* r) {
  #pragma unroll
  for (int i = 0; i < 4; ++i) h4(r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]);
  #pragma unroll
  for (int i = 0; i < 4; ++i) h4(r[i], r[i + 4], r[i + 8], r[i + 12]);
  #pragma unroll
  for (int i = 0; i < 16; ++i) r[i] *= .25f;
}
template<bool MAX> __device__ __forceinline__ float all(float v, float* sm) {  // sum or maximum over the block
  #pragma unroll
  for (int d = 16; d; d >>= 1) { float w = __shfl_xor_sync(0xffffffffu, v, d); v = MAX ? fmaxf(v, w) : v + w; }
  if (threadIdx.x % 32 == 0) sm[threadIdx.x / 32] = v;
  __syncthreads(); v = MAX ? fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])) : (sm[0] + sm[1]) + (sm[2] + sm[3]); __syncthreads(); return v;
}
__device__ __forceinline__ void put(int8_t* q, const float* r, float inv) { uint4 w; unsigned* p = &w.x;
  #pragma unroll
  for (int k = 0; k < 4; ++k) { unsigned a = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) a |= ((unsigned)(int)rintf(r[4 * k + i] * inv) & 255u) << (8 * i);
    p[k] = a; }
  *(uint4*)q = w; }
__device__ __forceinline__ float gelu(float v) { return .5f * v * (1.f + tanhf(.7978845608028654f * (v + .044715f * v * v * v))); }

// Values are read and written in whole pieces of 16 neighbours; the rotation's two passes commute, so the first one runs over these and the second one, 16 apart, stays in shared memory.
template<class E> __device__ __forceinline__ void take(float* v, const E* x) { const uint4 A = ((const uint4*)x)[0], B = ((const uint4*)x)[1]; const E *a = (const E*)&A, *b = (const E*)&B;
  #pragma unroll
  for (int i = 0; i < 8; ++i) { v[i] = f32(a[i]); v[8 + i] = f32(b[i]); } }
// Second pass and rounding: sm holds the row after the first pass.
__device__ __forceinline__ void finish(const Quant& p, long n, float* sm, float* red) { const int t = threadIdx.x, units = p.K / 16; float v[16], top = 0;
  for (int u = t; u < units; u += TH) { const int at = (u / 16) * 256 + u % 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = sm[at + 16 * i];
    h16(v);
    #pragma unroll
    for (int i = 0; i < 16; ++i) { top = fmaxf(top, fabsf(v[i])); sm[at + 16 * i] = v[i]; } }
  __syncthreads(); const float s = fmaxf(all<true>(top, red) / 127.f, 1e-30f); if (t == 0) p.s[n] = s;
  for (int u = t; u < units; u += TH) put(p.q + n * p.K + 16 * u, sm + 16 * u, 1.f / s);
}
// 32 dot products of each of a block's R rows with p.heads [32, K], one per lane of the first warp.  The weights are too many for the L1 cache, so each one that is read serves R rows.
template<class E, int U, int R> __device__ __forceinline__ void head_gates(const Quant& p, const float* v, long n, int rows, float* sm) { const int t = threadIdx.x, units = p.K / 16, lane = t % 32; float h[32 * R], f[16];
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    #pragma unroll
    for (int r = 0; r < R; ++r) h[32 * r + i] = 0;
    #pragma unroll
    for (int k = 0; k < U; ++k) { const int u = t + k * TH; if (u < units) { take(f, (const E*)p.heads + (long)(i * units + u) * 16);
      #pragma unroll
      for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int e = 0; e < 16; ++e) h[32 * r + i] += v[16 * (r * U + k) + e] * f[e]; } } }
  #pragma unroll
  for (int r = 0; r < R; ++r) if (r < rows) { float* o = h + 32 * r;
    #pragma unroll
    for (int d = 16; d; d >>= 1) { const bool up = lane & d;  // each exchange halves the sums a lane still keeps
      #pragma unroll
      for (int i = 0; i < d; ++i) { const float give = up ? o[i] : o[i + d], keep = up ? o[i + d] : o[i]; o[i] = keep + __shfl_xor_sync(0xffffffffu, give, d); } }
    sm[t] = o[0]; __syncthreads();
    if (t < 32) p.gates[(n + r) * 32 + t] = 2.f / (1.f + expf(-((sm[t] + sm[t + 32]) + (sm[t + 64] + sm[t + 96]) + (p.head_bias ? f32(((const E*)p.head_bias)[t]) : 0.f)))); __syncthreads(); }
}
template<class E, int U, int R> __global__ void quant_norm(const __grid_constant__ Quant p) { extern __shared__ float sm[]; float* red = sm + p.K;  // R rows per block
  const int t = threadIdx.x, units = p.K / 16; const long n = blockIdx.x * (long)R; const int rows = p.n - n < R ? (int)(p.n - n) : R; float v[16 * U * R];
  #pragma unroll
  for (int r = 0; r < R; ++r) if (r < rows) { const E *x = (const E*)p.x + (n + r) * p.K, *weight = (const E*)p.weight, *scale = (const E*)p.scale, *shift = (const E*)p.shift; float sum = 0, *y = v + 16 * U * r;
    #pragma unroll
    for (int k = 0; k < U; ++k) { const int u = t + k * TH; if (u < units) { take(y + 16 * k, x + 16 * u);
      #pragma unroll
      for (int i = 0; i < 16; ++i) sum += y[16 * k + i] * y[16 * k + i]; } }
    const float inv = p.eps < 0 ? 1.f : rsqrtf(all<false>(sum, red) / p.K + p.eps); const long m = p.row ? (long)p.row[n + r] * p.K : 0;
    #pragma unroll
    for (int k = 0; k < U; ++k) { const int u = t + k * TH; if (u < units) { float f[16], *w = y + 16 * k;
      #pragma unroll
      for (int i = 0; i < 16; ++i) w[i] *= inv;
      if (weight) { take(f, weight + 16 * u);
        #pragma unroll
        for (int i = 0; i < 16; ++i) w[i] *= f[i]; }
      if (scale) { take(f, scale + m + 16 * u);
        #pragma unroll
        for (int i = 0; i < 16; ++i) w[i] *= 1.f + f[i];
        take(f, shift + m + 16 * u);
        #pragma unroll
        for (int i = 0; i < 16; ++i) w[i] += f[i]; } } } }
  if (p.heads) head_gates<E, U, R>(p, v, n, rows, sm);
  #pragma unroll
  for (int r = 0; r < R; ++r) if (r < rows) {
    #pragma unroll
    for (int k = 0; k < U; ++k) { const int u = t + k * TH; if (u < units) { float* w = v + 16 * (r * U + k); h16(w);
      #pragma unroll
      for (int i = 0; i < 16; ++i) sm[16 * u + i] = w[i]; } }
    __syncthreads(); finish(p, n + r, sm, red); __syncthreads(); }
}
template<class E, int ACT> __global__ void quant_act(const __grid_constant__ Quant p) { extern __shared__ float sm[]; float* red = sm + p.K;
  const int t = threadIdx.x, units = p.K / 16; const long n = blockIdx.x; const E* x = (const E*)p.x + n * p.K * (ACT == 3 ? 2 : 1); float v[16], f[16];
  for (int u = t; u < units; u += TH) { take(v, x + 16 * u); if (ACT == 3) take(f, x + p.K + 16 * u); const float gate = ACT == 1 && p.gates ? p.gates[n * (p.K / p.D) + 16 * u / p.D] : 1.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { float a = v[i] * gate; if (ACT == 2) a = gelu(a); if (ACT == 3) a = a / (1.f + expf(-a)) * f[i]; v[i] = a; }
    h16(v);
    #pragma unroll
    for (int i = 0; i < 16; ++i) sm[16 * u + i] = v[i]; }
  __syncthreads(); finish(p, n, sm, red);
}
template<int U> __global__ void norm_rope(const __grid_constant__ Rope p) { __shared__ float red[4];  // a thread owns 8 pairs per unit
  const int t = threadIdx.x, half = p.D / 2, units = p.K / 16; const long n = blockIdx.x; const BF* x = p.x + n * p.K; BF* o = p.o + n * p.K; float v[16 * U], sum = 0;
  #pragma unroll
  for (int k = 0; k < U; ++k) { const int u = t + k * TH, j = 8 * u, a = (j / half) * p.D + j % half; if (u < units) { const uint4 A = *(const uint4*)(x + a), B = *(const uint4*)(x + a + half); const BF *pa = (const BF*)&A, *pb = (const BF*)&B;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { v[16 * k + i] = __bfloat162float(pa[i]); v[16 * k + 8 + i] = __bfloat162float(pb[i]); sum += v[16 * k + i] * v[16 * k + i] + v[16 * k + 8 + i] * v[16 * k + 8 + i]; } } }
  const float inv = rsqrtf(all<false>(sum, red) / p.K + p.eps) * p.gain; const float2* tab[3];
  #pragma unroll
  for (int a = 0; a < 3; ++a) tab[a] = p.tab[a] ? p.tab[a] + (long)p.pos[a][n] * (p.K / 2) : nullptr;
  #pragma unroll
  for (int k = 0; k < U; ++k) { const int u = t + k * TH, j = 8 * u, a = (j / half) * p.D + j % half; if (u < units) { uint4 A, B; BF *pa = (BF*)&A, *pb = (BF*)&B;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { float l = v[16 * k + i] * inv * __bfloat162float(p.weight[a + i]), r = v[16 * k + 8 + i] * inv * __bfloat162float(p.weight[a + half + i]);
      if (p.tab[0]) { const int c = j + i; const float2 cs = c < p.skip ? make_float2(1, 0) : tab[p.tab[1] ? (c - p.skip) % 3 : 0][c]; const float m = cs.x * l - cs.y * r; r = cs.y * l + cs.x * r; l = m; }
      pa[i] = __float2bfloat16(l); pb[i] = __float2bfloat16(r); }
    *(uint4*)(o + a) = A; *(uint4*)(o + a + half) = B; } }
}
}  // namespace vb
extern "C" int vb_quant(const vb::Quant* p, void* stream) {
  using namespace vb; void (*f)(const Quant) = nullptr; const int units = (p->K + 2047) / 2048; const bool pair = p->heads;
  if (p->half) f = p->act == 1 ? quant_act<__half, 1> : p->act == 0 && units == 1 && !pair ? quant_norm<__half, 1, 1> : nullptr;
  else if (p->act == 0) f = units == 1 ? pair ? quant_norm<BF, 1, 2> : quant_norm<BF, 1, 1> : units == 2 ? pair ? quant_norm<BF, 2, 2> : quant_norm<BF, 2, 1> : units == 3 && !pair ? quant_norm<BF, 3, 1> : nullptr;
  else f = p->act == 1 ? quant_act<BF, 1> : p->act == 2 ? quant_act<BF, 2> : p->act == 3 ? quant_act<BF, 3> : nullptr;
  if (!f || p->K <= 0 || p->K % 256) return cudaErrorInvalidValue;
  return p->n ? launch("quant", f, *p, dim3((unsigned)(pair ? (p->n + 1) / 2 : p->n)), TH, (p->K + 4) * sizeof(float), stream) : 0;
}
extern "C" int vb_norm_rope(const vb::Rope* p, void* stream) {
  using namespace vb; if (p->K <= 0 || p->K > 4096 || p->K % 16 || p->D % 16 || p->K % p->D) return cudaErrorInvalidValue;
  return p->n ? launch("norm_rope", p->K <= 2048 ? norm_rope<1> : norm_rope<2>, *p, dim3((unsigned)p->n), TH, 0, stream) : 0;
}
