// RMS norm over rows of any width:  o = x * (mean(x^2) + eps)^-1/2 * weight, rounded once: from fp32 for the 16-bit types, from fp64 for fp32.
// PyTorch gives the same values (for fp32 with its own rounding errors on top), but compiles a kernel for every width it meets: a sixth of a second each
// and a second for the first, in every new process.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "launch.h"
namespace vb {
struct Norm { const void *x, *weight; void* o; long n; int K, kind; float eps; };  // kind: 0 fp32, 1 bf16, 2 fp16
constexpr int THREADS = 128;
template<class E> struct Wide { using T = float; };
template<> struct Wide<float> { using T = double; };
__device__ __forceinline__ double wide(float v) { return v; }
__device__ __forceinline__ float wide(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float wide(__half v) { return __half2float(v); }
__device__ __forceinline__ void put(float& o, double v) { o = (float)v; }
__device__ __forceinline__ void put(__nv_bfloat16& o, float v) { o = __float2bfloat16(v); }
__device__ __forceinline__ void put(__half& o, float v) { o = __float2half(v); }
// G threads share a row, 32 or all; a block takes ROWS rows, one after the other in each group of threads.
template<class E, int G, int ROWS> __global__ void norm(const __grid_constant__ Norm p) { using T = typename Wide<E>::T; __shared__ T part[THREADS / 32];
  constexpr int V = 16 / sizeof(E), SIDE = THREADS / G; const int t = threadIdx.x % G, units = p.K / V;
  const long first = (long)blockIdx.x * ROWS, end = min(p.n, first + ROWS);
  for (long n = first + threadIdx.x / G; n < end; n += SIDE) {
    const E* x = (const E*)p.x + n * p.K; E* o = (E*)p.o + n * p.K; T sum = 0;
    for (int u = t; u < units; u += G) { const uint4 a = ((const uint4*)x)[u];
      #pragma unroll
      for (int i = 0; i < V; ++i) { const T v = wide(((const E*)&a)[i]); sum += v * v; } }
    #pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (G == THREADS) { if (t % 32 == 0) part[t / 32] = sum; __syncthreads(); sum = (part[0] + part[1]) + (part[2] + part[3]); __syncthreads(); }
    const T inv = rsqrt(sum / p.K + T(p.eps));
    for (int u = t; u < units; u += G) { const uint4 a = ((const uint4*)x)[u], b = p.weight ? ((const uint4*)p.weight)[u] : uint4{}; uint4 r;
      #pragma unroll
      for (int i = 0; i < V; ++i) { T v = wide(((const E*)&a)[i]) * inv; if (p.weight) v *= wide(((const E*)&b)[i]); put(((E*)&r)[i], v); }
      ((uint4*)o)[u] = r; } }
}
template<class E> int run(const Norm& p, void* stream) { const bool narrow = p.K * sizeof(E) <= 1024; const int rows = narrow ? 64 : 1;
  return launch("norm", narrow ? norm<E, 32, 64> : norm<E, THREADS, 1>, p, dim3((unsigned)((p.n + rows - 1) / rows)), THREADS, 0, stream); }
}  // namespace vb
// x, weight and o start on 16 bytes, and K fills whole pieces of 16 bytes.  o may be x.
extern "C" int vb_rms_norm(const vb::Norm* p, void* stream) {
  using namespace vb; if (p->K <= 0 || p->K % 8 || p->kind < 0 || p->kind > 2 || (((size_t)p->x | (size_t)p->weight | (size_t)p->o) & 15)) return cudaErrorInvalidValue;
  return !p->n ? 0 : p->kind == 0 ? run<float>(*p, stream) : p->kind == 1 ? run<__nv_bfloat16>(*p, stream) : run<__half>(*p, stream);
}
