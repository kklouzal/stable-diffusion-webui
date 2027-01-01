// Row kernels of the video transformers: one block of threads owns one token, or eight that share the reading of the head weights, so whatever needs a whole row (its RMS, its largest value)
// is settled in shared memory and every token is read from memory once.
//   vb_quant      norm, per-token modulation (or the feed-forward activation, or a factor per head), rotation in groups of 256, int8 rounding with
//                 one scale per token; on the way, 32 per-head gates 2 sigmoid(y @ heads + bias) from the modulated row y
//   vb_norm_rope  norm over all heads and the split-half rotary embedding, with one small cosine/sine table per axis
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "launch.h"
#include "rope.h"
namespace vb {
constexpr int TH = 128;
__device__ __forceinline__ float f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float f32(__half v) { return __half2float(v); }
struct Quant { const void *x, *weight, *scale, *shift, *heads, *head_bias; const int* row; float* gates; int8_t* q; float* s; long n; int K, act, D; float eps; int half; const int* from; const float* share; int places; };  // half: fp16 instead of bf16; eps below 0: the row keeps its size
// act: 0 norm + modulation, 1 as is, 2 tanh GELU, 3 SwiGLU, 4 row n is the sum over p < places of share[p, n] x[from[p, n]], where a share of 0 is not read (fp16, at most 4 places)
using BF = __nv_bfloat16;
struct Rope { const BF* x; BF* o; long n; Turn turn; int D; };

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
__device__ __forceinline__ void mma(float* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {  // d += a b, 16 x 8 x 16 in bf16
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ float gelu(float v) { return .5f * v * (1.f + tanhf(.7978845608028654f * (v + .044715f * v * v * v))); }

// Values are read and written in whole pieces of 16 neighbours; the rotation's two passes commute, so the first one runs over these and the second one, 16 apart, stays in shared memory.
template<class E> __device__ __forceinline__ void take(float* v, const E* x) { const uint4 A = ((const uint4*)x)[0], B = ((const uint4*)x)[1]; const E *a = (const E*)&A, *b = (const E*)&B;
  #pragma unroll
  for (int i = 0; i < 8; ++i) { v[i] = f32(a[i]); v[8 + i] = f32(b[i]); } }
// Where value e of unit u lies in shared memory between the passes: on a diagonal, so that the threads of a warp never meet at a memory bank, neither when each
// has a unit of its own (first pass, and rounding) nor when each has its own value of 16 units (second pass).  A row takes room(K) places.
__device__ __forceinline__ int spot(int u, int e) { return (u / 32 * 16 + u % 16) * 32 + u / 16 % 2 * 16 + (e ^ (u % 16)); }
constexpr int room(int K) { return (K + 511) / 512 * 512; }
__device__ __forceinline__ void first(float* sm, int u, float* v) { h16(v);
  #pragma unroll
  for (int i = 0; i < 16; ++i) sm[spot(u, i)] = v[i]; }
__device__ __forceinline__ float second(float* sm, int u) { float v[16], top = 0;  // the largest value of these 16
  #pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = sm[spot(u / 16 * 16 + i, u % 16)];
  h16(v);
  #pragma unroll
  for (int i = 0; i < 16; ++i) { top = fmaxf(top, fabsf(v[i])); sm[spot(u / 16 * 16 + i, u % 16)] = v[i]; }
  return top; }
__device__ __forceinline__ void put(int8_t* q, const float* sm, int u, float inv) { uint4 w; unsigned* p = &w.x;
  #pragma unroll
  for (int k = 0; k < 4; ++k) { unsigned a = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) a |= ((unsigned)(int)rintf(sm[spot(u, 4 * k + i)] * inv) & 255u) << (8 * i);
    p[k] = a; }
  *(uint4*)(q + 16 * u) = w; }
__device__ __forceinline__ void finish(const Quant& p, long n, float* sm, float* red) { const int t = threadIdx.x, units = p.K / 16; float top = 0; __syncthreads();
  for (int u = t; u < units; u += TH) top = fmaxf(top, second(sm, u));
  __syncthreads(); const float s = fmaxf(all<true>(top, red) / 127.f, 1e-30f); if (t == 0) p.s[n] = s;
  for (int u = t; u < units; u += TH) put(p.q + n * p.K, sm, u, 1.f / s);
}
// y = (x inv weight) (1 + scale) + shift for the 16 values that a thread has of a row
template<class E> struct Turned { float w[16], a[16], b[16]; const E *weight, *scale, *shift; long at = -1;
  __device__ __forceinline__ Turned(const Quant& p, int u) : weight(p.weight ? (const E*)p.weight + 16 * u : nullptr), scale(p.scale ? (const E*)p.scale + 16 * u : nullptr), shift((const E*)p.shift + 16 * u) { if (weight) take(w, weight); }
  __device__ __forceinline__ void operator()(float* y, float inv, long m) { if (scale && m != at) { take(a, scale + m); take(b, shift + m); at = m; }  // neighbours mostly share a row of the table
    #pragma unroll
    for (int i = 0; i < 16; ++i) { y[i] *= inv; if (weight) y[i] *= w[i]; if (scale) y[i] = y[i] * (1.f + a[i]) + b[i]; } }
};
template<class E, int U> __global__ void quant_norm(const __grid_constant__ Quant p) { extern __shared__ float sm[]; float* red = sm + room(p.K);
  const int t = threadIdx.x, units = p.K / 16; const long n = blockIdx.x; const E* x = (const E*)p.x + n * p.K; float v[16 * U], sum = 0;
  #pragma unroll
  for (int k = 0; k < U; ++k) { const int u = t + k * TH; if (u < units) { take(v + 16 * k, x + 16 * u);
    #pragma unroll
    for (int i = 0; i < 16; ++i) sum += v[16 * k + i] * v[16 * k + i]; } }
  const float inv = p.eps < 0 ? 1.f : rsqrtf(all<false>(sum, red) / p.K + p.eps); const long m = p.row ? (long)p.row[n] * p.K : 0;
  #pragma unroll
  for (int k = 0; k < U; ++k) { const int u = t + k * TH; if (u < units) { float* w = v + 16 * k; Turned<E>(p, u)(w, inv, m); first(sm, u, w); } }
  finish(p, n, sm, red);
}
// The same for eight rows at a time, with their 32 head gates.  The head weights are too many for the L1 cache, so all eight rows share one reading of them.
// The matrix units take the rows in bf16 and 32 columns in an order of their own: the 16 bytes that a thread reads, 8 neighbours of one head or of one row,
// are its operands for two products.
#ifndef VB_ROWS_AHEAD
#define VB_ROWS_AHEAD 48
#endif
constexpr int AHEAD = VB_ROWS_AHEAD;
template<class E> __global__ void quant_heads(const __grid_constant__ Quant p) { extern __shared__ float sm[]; constexpr int R = 8;
  const int t = threadIdx.x, lane = t % 32, warp = t / 32, K = p.K, u = t; const bool mine = u < K / 16; const long n0 = blockIdx.x * (long)R; const int rows = p.n - n0 < R ? (int)(p.n - n0) : R;
  E* sy = (E*)sm; float *sf = sm, *part = sm + R / 2 * room(K), *red = part + 8 * 32 * R; float v[R][16];
  // largest value or sum of each of N rows over the block
  auto reduce = [&](float* a, int N, auto op) {
    for (int r = 0; r < N; ++r) { float x = a[r];
      #pragma unroll
      for (int d = 16; d; d >>= 1) x = op(x, __shfl_xor_sync(0xffffffffu, x, d));
      if (lane == 0) red[r * 8 + warp] = x; }
    __syncthreads();
    for (int r = 0; r < N; ++r) { const float *b = red + r * 8; a[r] = op(op(op(b[0], b[1]), op(b[2], b[3])), op(op(b[4], b[5]), op(b[6], b[7]))); }
    __syncthreads(); };
  float inv[R];
  #pragma unroll
  for (int r = 0; r < R; ++r) { inv[r] = 0; if (mine && r < rows) { take(v[r], (const E*)p.x + (n0 + r) * K + 16 * u);
    #pragma unroll
    for (int i = 0; i < 16; ++i) inv[r] += v[r][i] * v[r][i]; } else
      #pragma unroll
      for (int i = 0; i < 16; ++i) v[r][i] = 0; }
  // The block that will follow on this processor finds its rows in the L2 cache.
  #pragma unroll
  for (int r = 0; r < R; ++r) if (const long n = n0 + (long)AHEAD * R + r; n < p.n && t < K / 32) asm volatile("prefetch.global.L2 [%0];" :: "l"((const E*)p.x + n * K + 32 * t));
  reduce(inv, R, [](float a, float b) { return a + b; });
  if (mine) { Turned<E> turned(p, u);
    #pragma unroll
    for (int r = 0; r < R; ++r) if (r < rows) { turned(v[r], p.eps < 0 ? 1.f : rsqrtf(inv[r] / K + p.eps), p.row ? (long)p.row[n0 + r] * K : 0); E w[16];
      #pragma unroll
      for (int i = 0; i < 16; ++i) w[i] = __float2bfloat16(v[r][i]);
      #pragma unroll
      for (int i = 0; i < 2; ++i) ((uint4*)(sy + r * K + 16 * u))[i] = *(const uint4*)(w + 8 * i); } }
  __syncthreads();
  { float d[2][4] = {}; const int each = K / 32 / 8, from = warp * each * 32 + lane % 4 * 8; const E* w = (const E*)p.heads + from; const E* y = sy + lane / 4 * K + from;
    #pragma unroll 4
    for (int g = 0; g < each; ++g) { const uint4 b = *(const uint4*)(y + 32 * g);
      #pragma unroll
      for (int h = 0; h < 2; ++h) { const uint4 a0 = *(const uint4*)(w + (long)(16 * h + lane / 4) * K + 32 * g), a1 = *(const uint4*)(w + (long)(16 * h + lane / 4 + 8) * K + 32 * g); mma(d[h], a0.x, a1.x, a0.y, a1.y, b.x, b.y); mma(d[h], a0.z, a1.z, a0.w, a1.w, b.z, b.w); } }
    #pragma unroll
    for (int h = 0; h < 2; ++h)
      #pragma unroll
      for (int i = 0; i < 4; ++i) part[((16 * h + lane / 4 + i / 2 * 8) * R + lane % 4 * 2 + i % 2) * 8 + warp] = d[h][i]; }
  __syncthreads();
  if (warp < rows) { const float* a = part + (lane * R + warp) * 8; p.gates[(n0 + warp) * 32 + lane] = 2.f / (1.f + expf(-(((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])) + (p.head_bias ? f32(((const E*)p.head_bias)[lane]) : 0.f)))); }
  for (int r0 = 0; r0 < rows; r0 += R / 2) { float top[R / 2] = {}; const int next = room(K);
    if (mine)
      #pragma unroll
      for (int r = 0; r < R / 2; ++r) { float w[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) w[i] = r0 ? v[r + R / 2][i] : v[r][i];
        first(sf + r * next, u, w); }
    __syncthreads();
    if (mine)
      #pragma unroll
      for (int r = 0; r < R / 2; ++r) top[r] = second(sf + r * next, u);
    reduce(top, R / 2, [](float a, float b) { return fmaxf(a, b); });
    #pragma unroll
    for (int r = 0; r < R / 2; ++r) if (r0 + r < rows) { const float s = fmaxf(top[r] / 127.f, 1e-30f); if (t == 0) p.s[n0 + r0 + r] = s; if (mine) put(p.q + (n0 + r0 + r) * K, sf + r * next, u, 1.f / s); }
    __syncthreads(); }
}
template<class E, int ACT> __global__ void quant_act(const __grid_constant__ Quant p) { extern __shared__ float sm[]; float* red = sm + room(p.K);
  const int t = threadIdx.x, units = p.K / 16; const long n = blockIdx.x; const E* x = (const E*)p.x + n * p.K * (ACT == 3 ? 2 : 1); float v[16], f[16];
  for (int u = t; u < units; u += TH) { take(v, x + 16 * u); if (ACT == 3) take(f, x + p.K + 16 * u); const float gate = ACT == 1 && p.gates ? p.gates[n * (p.K / p.D) + 16 * u / p.D] : 1.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { float a = v[i] * gate; if (ACT == 2) a = gelu(a); if (ACT == 3) a = a / (1.f + expf(-a)) * f[i]; v[i] = a; }
    first(sm, u, v); }
  finish(p, n, sm, red);
}
__global__ void quant_sum(const __grid_constant__ Quant p) { extern __shared__ float sm[]; float* red = sm + room(p.K); constexpr int MOST = 4;
  const int t = threadIdx.x, units = p.K / 16; const long n = blockIdx.x; const __half* x[MOST]; float share[MOST];
  #pragma unroll
  for (int i = 0; i < MOST; ++i) { share[i] = i < p.places ? p.share[i * p.n + n] : 0.f; x[i] = (const __half*)p.x + (i < p.places ? (long)p.from[i * p.n + n] : 0) * p.K; }
  for (int u = t; u < units; u += TH) { float v[16] = {};
    #pragma unroll
    for (int i = 0; i < MOST; ++i) if (share[i] != 0) { float w[16]; take(w, x[i] + 16 * u);
      #pragma unroll
      for (int e = 0; e < 16; ++e) v[e] += share[i] * w[e]; }
    first(sm, u, v); }
  finish(p, n, sm, red);
}
template<int U> __global__ void norm_rope(const __grid_constant__ Rope p) { __shared__ float red[4];  // a thread owns 8 pairs per unit
  const int t = threadIdx.x, K = p.turn.K, half = p.D / 2, units = K / 16; const long n = blockIdx.x; const BF* x = p.x + n * K; BF* o = p.o + n * K; float v[16 * U], sum = 0; Angles angles[U];
  #pragma unroll
  for (int k = 0; k < U; ++k) { const int u = t + k * TH, j = 8 * u, a = (j / half) * p.D + j % half; if (u < units) { angles[k].read(p.turn, n, j); const uint4 A = *(const uint4*)(x + a), B = *(const uint4*)(x + a + half); const BF *pa = (const BF*)&A, *pb = (const BF*)&B;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { v[16 * k + i] = f32(pa[i]); v[16 * k + 8 + i] = f32(pb[i]); sum += v[16 * k + i] * v[16 * k + i] + v[16 * k + 8 + i] * v[16 * k + 8 + i]; } } }
  const float scale = rsqrtf(all<false>(sum, red) / K + p.turn.eps) * p.turn.gain;
  #pragma unroll
  for (int k = 0; k < U; ++k) { const int u = t + k * TH, j = 8 * u, a = (j / half) * p.D + j % half; if (u < units) { uint4 A, B; turn8(A, B, v + 16 * k, v + 16 * k + 8, p.turn, angles[k], a, half, scale); *(uint4*)(o + a) = A; *(uint4*)(o + a + half) = B; } }
}
}  // namespace vb
extern "C" int vb_quant(const vb::Quant* p, void* stream) {
  using namespace vb; void (*f)(const Quant) = nullptr; const int units = (p->K + 2047) / 2048; if (p->K <= 0 || p->K % 256) return cudaErrorInvalidValue; if (!p->n) return 0;
  if (p->act == 0 && p->heads) return p->half || p->K > 4096 ? cudaErrorInvalidValue : launch("quant", quant_heads<BF>, *p, dim3((unsigned)((p->n + 7) / 8)), 256, (4 * room(p->K) + 8 * 32 * 8 + 64) * sizeof(float), stream);
  if (p->act == 4) f = p->half && p->from && p->places <= 4 ? quant_sum : nullptr;
  else if (p->half) f = p->act == 1 ? quant_act<__half, 1> : p->act == 0 && units == 1 ? quant_norm<__half, 1> : nullptr;
  else if (p->act == 0) f = units == 1 ? quant_norm<BF, 1> : units == 2 ? quant_norm<BF, 2> : units == 3 ? quant_norm<BF, 3> : nullptr;
  else f = p->act == 1 ? quant_act<BF, 1> : p->act == 2 ? quant_act<BF, 2> : p->act == 3 ? quant_act<BF, 3> : nullptr;
  return f ? launch("quant", f, *p, dim3((unsigned)p->n), TH, (room(p->K) + 4) * sizeof(float), stream) : cudaErrorInvalidValue;
}
extern "C" int vb_norm_rope(const vb::Rope* p, void* stream) {
  using namespace vb; const int K = p->turn.K; if (K <= 0 || K > 4096 || K % 16 || p->D % 16 || K % p->D) return cudaErrorInvalidValue;
  return p->n ? launch("norm_rope", K <= 2048 ? norm_rope<1> : norm_rope<2>, *p, dim3((unsigned)p->n), TH, 0, stream) : 0;
}
