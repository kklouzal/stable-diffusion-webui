// Queries, keys and values as the int8 attention wants them: what the matrix product that writes them and the attention that reads them share.
#pragma once
#include <cuda_runtime.h>
#define UR _Pragma("unroll")
namespace vb {
constexpr int CHUNK = 64;
// q [S, H, 128] and its scales sq [H, S].  kv [chunks * 32, H, 512]: two neighbouring tokens' keys, 128 bytes each, then their values, interleaved byte by byte;
// s [H, chunks]: {scale of the keys, scale of the values, -, -}.  Queries and keys are turned by an orthonormal Hadamard matrix, which leaves their products as they are
// and spreads the few large values that would spoil the rounding of all the others.
struct Packed { signed char *q, *kv; float* sq; float4* s; };
template<int N> __device__ __forceinline__ void hadamard(float* x) { UR for (int z = 1; z < N; z *= 2) UR for (int i = 0; i < N; ++i) if (!(i & z)) { const float a = x[i], b = x[i + z]; x[i] = a + b; x[i + z] = a - b; } }
__device__ __forceinline__ float largest(const float* x, int n) { float t = 1e-30f; UR for (int i = 0; i < n; ++i) t = fmaxf(t, fabsf(x[i])); return t; }
__device__ __forceinline__ unsigned bytes(unsigned a, unsigned b, unsigned c, unsigned d) { return __byte_perm(__byte_perm(a, b, 0x0040), __byte_perm(c, d, 0x4000), 0x7610); }  // the lowest of each
// Four values as int8.  f: 127 / the largest one.
__device__ __forceinline__ unsigned round4(const float* x, float f) { auto o = [&](int i) { return __float_as_uint(fmaf(x[i], f, 12582912.f)); }; return bytes(o(0), o(1), o(2), o(3)); }
}  // namespace vb
