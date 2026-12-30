// The small steps between the products of the LTX decoder's first four stages (early.py), bf16 in place, fp32 in between.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "launch.h"
namespace vb {
using BF = __nv_bfloat16; constexpr int TH = 128;

struct Turn { BF* qkv; const float *q_norm, *k_norm; const float2 *rt, *rh, *rw; long first; int H, W, heads; };
// Rows of 3 x heads x 64: queries, keys, values.  Queries and keys of each head: rms norm * weight, then their pairs (2 i, 2 i + 1) turned by the token's
// place: 8 pairs by its frame, 12 by its row, 12 by its column.  A block has one token, eight threads have one head.
__global__ void turn(const __grid_constant__ Turn p) {
  const int t = threadIdx.x, c = t % 8, plane = p.H * p.W; const long at = p.first + blockIdx.x; const int f = at / plane, in = at % plane, h = in / p.W, w = in % p.W; float2 cs[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) { const int pr = c * 4 + i; cs[i] = pr < 8 ? p.rt[f * 8 + pr] : pr < 20 ? p.rh[h * 12 + pr - 8] : p.rw[w * 12 + pr - 20]; }
  for (int head = t / 8; head < 2 * p.heads; head += TH / 8) { BF* x = p.qkv + ((long)blockIdx.x * 3 * p.heads + head) * 64 + c * 8; uint4 A = *(const uint4*)x; BF* a = (BF*)&A; float v[8], sum = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = __bfloat162float(a[i]); sum += v[i] * v[i]; }
    #pragma unroll
    for (int d = 4; d; d /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    const float inv = rsqrtf(sum / 64 + 1e-6f); const float* n = (head < p.heads ? p.q_norm : p.k_norm) + c * 8;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { const float l = v[2 * i] * inv * n[2 * i], r = v[2 * i + 1] * inv * n[2 * i + 1]; a[2 * i] = __float2bfloat16(l * cs[i].x - r * cs[i].y); a[2 * i + 1] = __float2bfloat16(l * cs[i].y + r * cs[i].x); }
    *(uint4*)x = A; }
}

struct Gate { BF* g; const BF* u; long n; };
// g = silu(g) u, n values
__global__ void gate(const __grid_constant__ Gate p) {
  for (long i = (long)blockIdx.x * TH * 128 + threadIdx.x * 8, e = min(p.n, (long)(blockIdx.x + 1) * TH * 128); i < e; i += TH * 8) { uint4 G = *(const uint4*)(p.g + i), U = *(const uint4*)(p.u + i); BF *g = (BF*)&G, *u = (BF*)&U;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { const float x = __bfloat162float(g[j]); g[j] = __float2bfloat16(x / (1.f + expf(-x)) * __bfloat162float(u[j])); }
    *(uint4*)(p.g + i) = G; }
}
}  // namespace vb
extern "C" int vb_turn(const vb::Turn* p, long tokens, void* stream) { return vb::launch("turn", vb::turn, *p, dim3((unsigned)tokens), vb::TH, 0, stream); }
extern "C" int vb_gate(void* g, const void* u, long n, void* stream) {
  if (n % 8) return cudaErrorInvalidValue;
  return vb::launch("gate", vb::gate, vb::Gate{(vb::BF*)g, (const vb::BF*)u, n}, dim3((unsigned)((n + vb::TH * 128 - 1) / (vb::TH * 128))), vb::TH, 0, stream);
}
