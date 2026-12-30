// The RMS norm over all heads of a row and the split-half rotary embedding, for whoever has the row at hand: the row kernels, and the attention while it reads its queries.
#pragma once
#include <cuda_bf16.h>
namespace vb {
using Pair = __nv_bfloat162;  // cosine and sine
// weight [K]; tab: one small table [entries, K / 2] per axis, of which three take turns pair by pair, starting with axis `lead`; pos: the entry of each row; gain: a further factor
struct Turn { const __nv_bfloat16* weight; const Pair* tab[3]; const int* pos[3]; int K, lead; float eps, gain; };
// The angles of 8 pairs of a row, from pair c on.  Read on their own, before anything is computed from them: otherwise each would wait for the one before.
struct Angles { Pair at[8];
  __device__ __forceinline__ void read(const Turn& p, long row, int c) { if (!p.tab[0]) return; const Pair* tab[3];
    #pragma unroll
    for (int a = 0; a < 3; ++a) tab[a] = p.tab[a] ? p.tab[a] + (long)p.pos[a][row] * (p.K / 2) + c : nullptr;
    #pragma unroll
    for (int i = 0; i < 8; ++i) at[i] = tab[p.tab[1] ? (c + i + p.lead) % 3 : 0][i]; }
};
// 8 pairs, l and r, that lie half a head apart, from column a on: times scale and weight, turned, in bf16
__device__ __forceinline__ void turn8(uint4& A, uint4& B, const float* l, const float* r, const Turn& p, const Angles& angles, int a, int half, float scale) {
  const uint4 X = *(const uint4*)(p.weight + a), Y = *(const uint4*)(p.weight + a + half); const __nv_bfloat16 *x = (const __nv_bfloat16*)&X, *y = (const __nv_bfloat16*)&Y; __nv_bfloat16 *pa = (__nv_bfloat16*)&A, *pb = (__nv_bfloat16*)&B;
  #pragma unroll
  for (int i = 0; i < 8; ++i) { float u = l[i] * scale * __bfloat162float(x[i]), v = r[i] * scale * __bfloat162float(y[i]);
    if (p.tab[0]) { const float co = __bfloat162float(angles.at[i].x), si = __bfloat162float(angles.at[i].y), w = co * u - si * v; v = si * u + co * v; u = w; }
    pa[i] = __float2bfloat16(u); pb[i] = __float2bfloat16(v); }
}
}  // namespace vb
