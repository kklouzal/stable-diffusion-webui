// Row kernels of the video transformers: one block of threads owns one token, so whatever needs a whole row (its RMS, its largest value)
// is settled in shared memory and every token is read from memory once.
//   vb_quant      norm, per-token modulation (or the feed-forward activation, or a factor per head), rotation in groups of 256, int8 rounding with
//                 one scale per token; on the way, 32 per-head gates 2 sigmoid(y @ heads + bias) from the modulated row y
//   vb_norm_rope  norm over all heads and the split-half rotary embedding, with one small cosine/sine table per axis
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "launch.h"
typedef __nv_bfloat16 E;
namespace vb {
constexpr int TH = 128;
struct Quant { const E *x, *weight, *scale, *shift, *heads, *head_bias; const int* row; float* gates; int8_t* q; float* s; long n; int K, act, D; float eps; };  // act: 0 norm + modulation, 1 as is, 2 tanh GELU, 3 SwiGLU
struct Rope { const E *x, *weight; E* o; const float2* tab[3]; const int* pos[3]; long n; int K, D, skip; float eps; };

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

// 32 dot products of the row with p.heads [32, K] (stored in the order the threads hold the row), one per lane of the first warp.
template<int U> __device__ __forceinline__ void head_gates(const Quant& p, const float* v, long n, float* sm) { const int t = threadIdx.x, units = p.K / 16, lane = t % 32; float h[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) { h[i] = 0;
    #pragma unroll
    for (int k = 0; k < U; ++k) { const int u = t + k * TH; if (u < units) { const uint4* g = (const uint4*)(p.heads + (long)(i * units + u) * 16); const uint4 A = g[0], B = g[1]; const E *a = (const E*)&A, *b = (const E*)&B;
      #pragma unroll
      for (int e = 0; e < 8; ++e) h[i] += v[16 * k + e] * __bfloat162float(a[e]) + v[16 * k + 8 + e] * __bfloat162float(b[e]); } } }
  #pragma unroll
  for (int d = 16; d; d >>= 1) { const bool up = lane & d;  // each exchange halves the sums a lane still keeps
    #pragma unroll
    for (int i = 0; i < d; ++i) { const float give = up ? h[i] : h[i + d], keep = up ? h[i + d] : h[i]; h[i] = keep + __shfl_xor_sync(0xffffffffu, give, d); } }
  sm[t] = h[0]; __syncthreads(); if (t < 32) p.gates[n * 32 + t] = 2.f / (1.f + expf(-((sm[t] + sm[t + 32]) + (sm[t + 64] + sm[t + 96]) + (p.head_bias ? __bfloat162float(p.head_bias[t]) : 0.f)))); __syncthreads();
}
template<int U> __global__ void quant_norm(const __grid_constant__ Quant p) { extern __shared__ float sm[]; float* red = sm + p.K;
  const int t = threadIdx.x, units = p.K / 16; const long n = blockIdx.x; const E* x = p.x + n * p.K; float v[16 * U], sum = 0;
  #pragma unroll
  for (int k = 0; k < U; ++k) { const int u = t + k * TH, at = (u / 16) * 256 + u % 16; if (u < units)
    #pragma unroll
    for (int i = 0; i < 16; ++i) { v[16 * k + i] = __bfloat162float(x[at + 16 * i]); sum += v[16 * k + i] * v[16 * k + i]; } }
  const float inv = rsqrtf(all<false>(sum, red) / p.K + p.eps); const long m = p.row ? (long)p.row[n] * p.K : 0;
  #pragma unroll
  for (int k = 0; k < U; ++k) { const int u = t + k * TH, at = (u / 16) * 256 + u % 16; if (u < units) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) { const int c = at + 16 * i; float a = v[16 * k + i] * inv; if (p.weight) a *= __bfloat162float(p.weight[c]); if (p.scale) a = a * (1.f + __bfloat162float(p.scale[m + c])) + __bfloat162float(p.shift[m + c]); v[16 * k + i] = a; } } }
  if (p.heads) head_gates<U>(p, v, n, sm);
  #pragma unroll
  for (int k = 0; k < U; ++k) { const int u = t + k * TH, at = (u / 16) * 256 + u % 16; if (u < units) {
    h16(v + 16 * k);
    #pragma unroll
    for (int i = 0; i < 16; ++i) sm[at + 16 * i] = v[16 * k + i]; } }
  __syncthreads(); float top = 0;
  #pragma unroll
  for (int k = 0; k < U; ++k) { const int u = t + k * TH; if (u < units) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[16 * k + i] = sm[16 * u + i];
    h16(v + 16 * k);
    #pragma unroll
    for (int i = 0; i < 16; ++i) top = fmaxf(top, fabsf(v[16 * k + i])); } }
  const float s = fmaxf(all<true>(top, red) / 127.f, 1e-30f); if (t == 0) p.s[n] = s;
  #pragma unroll
  for (int k = 0; k < U; ++k) { const int u = t + k * TH; if (u < units) put(p.q + n * p.K + 16 * u, v + 16 * k, 1.f / s); }
}
template<int ACT> __global__ void quant_act(const __grid_constant__ Quant p) { extern __shared__ float sm[]; float* red = sm + p.K;
  const int t = threadIdx.x, units = p.K / 16; const long n = blockIdx.x; const E* x = p.x + n * p.K * (ACT == 3 ? 2 : 1); float v[16], top = 0;
  for (int u = t; u < units; u += TH) { const int at = (u / 16) * 256 + u % 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { const int c = at + 16 * i; float a = __bfloat162float(x[c]); if (ACT == 1 && p.gates) a *= p.gates[n * (p.K / p.D) + c / p.D]; if (ACT == 2) a = gelu(a); if (ACT == 3) a = a / (1.f + expf(-a)) * __bfloat162float(x[c + p.K]); v[i] = a; }
    h16(v);
    #pragma unroll
    for (int i = 0; i < 16; ++i) sm[at + 16 * i] = v[i]; }
  __syncthreads();
  for (int u = t; u < units; u += TH) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = sm[16 * u + i];
    h16(v);
    #pragma unroll
    for (int i = 0; i < 16; ++i) { top = fmaxf(top, fabsf(v[i])); sm[16 * u + i] = v[i]; } }
  __syncthreads(); const float s = fmaxf(all<true>(top, red) / 127.f, 1e-30f); if (t == 0) p.s[n] = s;
  for (int u = t; u < units; u += TH) put(p.q + n * p.K + 16 * u, sm + 16 * u, 1.f / s);
}
template<int U> __global__ void norm_rope(const __grid_constant__ Rope p) { __shared__ float red[4];  // a thread owns 8 pairs per unit
  const int t = threadIdx.x, half = p.D / 2, units = p.K / 16; const long n = blockIdx.x; const E* x = p.x + n * p.K; E* o = p.o + n * p.K; float v[16 * U], sum = 0;
  #pragma unroll
  for (int k = 0; k < U; ++k) { const int u = t + k * TH, j = 8 * u, a = (j / half) * p.D + j % half; if (u < units) { const uint4 A = *(const uint4*)(x + a), B = *(const uint4*)(x + a + half); const E *pa = (const E*)&A, *pb = (const E*)&B;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { v[16 * k + i] = __bfloat162float(pa[i]); v[16 * k + 8 + i] = __bfloat162float(pb[i]); sum += v[16 * k + i] * v[16 * k + i] + v[16 * k + 8 + i] * v[16 * k + 8 + i]; } } }
  const float inv = rsqrtf(all<false>(sum, red) / p.K + p.eps); const float2* tab[3];
  #pragma unroll
  for (int a = 0; a < 3; ++a) tab[a] = p.tab[a] ? p.tab[a] + (long)p.pos[a][n] * (p.K / 2) : nullptr;
  #pragma unroll
  for (int k = 0; k < U; ++k) { const int u = t + k * TH, j = 8 * u, a = (j / half) * p.D + j % half; if (u < units) { uint4 A, B; E *pa = (E*)&A, *pb = (E*)&B;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { float l = v[16 * k + i] * inv * __bfloat162float(p.weight[a + i]), r = v[16 * k + 8 + i] * inv * __bfloat162float(p.weight[a + half + i]);
      if (p.tab[0]) { const int c = j + i; const float2 cs = c < p.skip ? make_float2(1, 0) : tab[p.tab[1] ? (c - p.skip) % 3 : 0][c]; const float m = cs.x * l - cs.y * r; r = cs.y * l + cs.x * r; l = m; }
      pa[i] = __float2bfloat16(l); pb[i] = __float2bfloat16(r); }
    *(uint4*)(o + a) = A; *(uint4*)(o + a + half) = B; } }
}
}  // namespace vb
extern "C" int vb_quant(const vb::Quant* p, void* stream) {
  using namespace vb; void (*f)(const Quant) = nullptr; const int units = (p->K + 2047) / 2048;
  if (p->act == 0) f = units == 1 ? quant_norm<1> : units == 2 ? quant_norm<2> : units == 3 ? quant_norm<3> : nullptr;
  else f = p->act == 1 ? quant_act<1> : p->act == 2 ? quant_act<2> : p->act == 3 ? quant_act<3> : nullptr;
  if (!f || p->K <= 0 || p->K % 256) return cudaErrorInvalidValue;
  return p->n ? launch("quant", f, *p, dim3((unsigned)p->n), TH, (p->K + 4) * sizeof(float), stream) : 0;
}
extern "C" int vb_norm_rope(const vb::Rope* p, void* stream) {
  using namespace vb; if (p->K <= 0 || p->K > 4096 || p->K % 16 || p->D % 16 || p->K % p->D) return cudaErrorInvalidValue;
  return p->n ? launch("norm_rope", p->K <= 2048 ? norm_rope<1> : norm_rope<2>, *p, dim3((unsigned)p->n), TH, 0, stream) : 0;
}
