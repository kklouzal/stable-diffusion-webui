// The text model's matrix products: tokens in fp16, a factor of its own for each, times NVFP4 weights, which are unpacked on the way, so that no weight is ever written to memory in a wider format.
// An e2m1 value times its e4m3 scale has at most 6 significant bits: fp16 holds it exactly.  The sums are fp32.
//   vb_ready   a row of fp32 values, normalised by its RMS or not, times a vector, in fp16 with the largest value between 2^13 and 2^14
//   vb_wide    their product with the weights; of two weight matrices at once, silu(first) * second
#define FLASH_NAMESPACE vb
#include "flash_fwd_kernel.h"
#include "launch.h"
#include "tile.h"
namespace vb {
using namespace cute; using H = cutlass::half_t;
struct Ready { const float* x; const __nv_bfloat16* by; H* q; float* s; int n, k; float eps; };  // eps < 0: no norm
struct Wide { const H* a; const float* sa; const unsigned char *w[2], *scale[2]; const float* whole[2]; float* out; int m, n, k, swiglu, add; };
// out [m, n], to which the product is added or not; weights [n, k / 2], two values to a byte, the first one in its upper half; scale: one for every 16 values, in cuBLAS's order of blocks; whole: one for the matrix

__global__ void ready(__grid_constant__ const Ready p) { constexpr int T = 256; __shared__ float red[2][8]; const int t = threadIdx.x; const long n = blockIdx.x; const float* x = p.x + n * p.k; float sum = 0, top = 0;
  const auto by = [&](int at) -> float4 { if (!p.by) return make_float4(1, 1, 1, 1); const uint2 v = *(const uint2*)(p.by + at); const __nv_bfloat162 a = *(const __nv_bfloat162*)&v.x, b = *(const __nv_bfloat162*)&v.y; const float2 c = __bfloat1622float2(a), d = __bfloat1622float2(b); return make_float4(c.x, c.y, d.x, d.y); };
  for (int u = t * 4; u < p.k; u += T * 4) { const float4 v = *(const float4*)(x + u), w = by(u); sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; top = fmaxf(top, fmaxf(fmaxf(fabsf(v.x * w.x), fabsf(v.y * w.y)), fmaxf(fabsf(v.z * w.z), fabsf(v.w * w.w)))); }
  #pragma unroll
  for (int d = 16; d; d >>= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, d); top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, d)); }
  if (t % 32 == 0) { red[0][t / 32] = sum; red[1][t / 32] = top; } __syncthreads(); sum = top = 0;
  #pragma unroll
  for (int i = 0; i < 8; ++i) { sum += red[0][i]; top = fmaxf(top, red[1][i]); }
  const float inv = p.eps < 0 ? 1.f : rsqrtf(sum / p.k + p.eps); int e; frexpf(fmaxf(top * inv, 1e-30f), &e); const float f = ldexpf(1.f, 14 - e), g = f * inv; if (t == 0) p.s[n] = 1.f / f;
  for (int u = t * 4; u < p.k; u += T * 4) { const float4 v = *(const float4*)(x + u), w = by(u); uint2 o; *(__half2*)&o.x = __floats2half2_rn(v.x * w.x * g, v.y * w.y * g); *(__half2*)&o.y = __floats2half2_rn(v.z * w.z * g, v.w * w.w * g); *(uint2*)(p.q + n * p.k + u) = o; } }

constexpr int M = 128, N = 256, K = 32, S = 3, T = 256, TA = M * K, TB = N * K;  // a step: 32 values of 128 tokens and of 256 rows of weights, which are 16 bytes each in memory
constexpr int SHARED = S * (TA + TB) * 2 + 256 * 4;
__global__ __maxnreg__(255) void wide(__grid_constant__ const Wide p) { extern __shared__ char sm[]; const int t = threadIdx.x, F = p.swiglu ? 2 : 1, no = N / F;
  const int MT = (p.m + M - 1) / M, b = blockIdx.x, steps = p.k / K, m0 = b % MT * M, n0 = b / MT * no, ml = min(M, p.m - m0);
  using LA = decltype(composition(Swizzle<2, 3, 2>{}, Layout<Shape<Int<M>, Int<K>>, Stride<Int<K>, _1>>{})); using LB = decltype(composition(Swizzle<2, 3, 2>{}, Layout<Shape<Int<N>, Int<K>>, Stride<Int<K>, _1>>{}));
  using Mma = TiledMMA<MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>, Layout<Shape<_2, _4, _1>>, Tile<_32, _64, _16>>;
  H* s = (H*)sm; __half2* two = (__half2*)(s + S * (TA + TB));  // what a byte of weights stands for
  { constexpr float G[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6}; auto v = [&](int c) { return c & 8 ? -G[c & 7] : G[c & 7]; }; two[t] = __floats2half2_rn(v(t >> 4), v(t & 15)); }
  Mma mma; auto thr = mma.get_thread_slice(t); Tensor s0 = make_tensor(make_smem_ptr(s), LA{}); Tensor s1 = make_tensor(make_smem_ptr(s + TA), LB{});
  Tensor rA = thr.partition_fragment_A(s0); Tensor rB = thr.partition_fragment_B(s1); Tensor acc = partition_fragment_C(mma, Shape<Int<M>, Int<N>>{}); clear(acc);
  auto cA = make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, H>{}, mma); auto tA = cA.get_thread_slice(t); auto cB = make_tiled_copy_B(Copy_Atom<SM75_U32x4_LDSM_N, H>{}, mma); auto tB = cB.get_thread_slice(t);
  // A thread's share: two pieces of 8 values of the tokens, and one row of the weights, which it holds in registers from the step before they are needed.
  const int ra = t / 4, ca = t % 4 * 8, f = t / no, row = min(n0 + t % no, p.n - 1), to_a = LA{}(ra, ca); int to_b[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) to_b[i] = TA + LB{}(t, i * 8);
  const H *from0 = p.a + (long)(m0 + min(ra, ml - 1)) * p.k + ca, *from1 = p.a + (long)(m0 + min(ra + M / 2, ml - 1)) * p.k + ca;
  const unsigned char *w = p.w[f] + (long)row * (p.k / 2), *scale = p.scale[f] + (long)(row / 128) * (p.k / 64) * 512 + row % 32 * 16 + row % 128 / 32 * 4; uint4 raw; unsigned short by;
  auto read = [&](int k) { if (k < steps) { raw = *(const uint4*)(w + k * 16); by = *(const unsigned short*)(scale + k / 2 * 512 + k % 2 * 2); } };
  auto tokens = [&](int k) { if (k < steps) { H* at = s + k % S * (TA + TB) + to_a; cp16(at, from0 + k * K); cp16(at + M / 2 * K, from1 + k * K); } cp_async_fence(); };
  auto unpack = [&](int k) { if (k < steps) { H* at = s + k % S * (TA + TB); const unsigned* r = &raw.x;
    #pragma unroll
    for (int h = 0; h < 2; ++h) { const unsigned c = by >> (8 * h) & 255u, e = c >> 3 & 15u, m = c & 7u; const float v = e ? __uint_as_float(((e + 120) << 23) | (m << 20)) : float(m) * (1.f / 512);  // e4m3
      const __half2 g = __floats2half2_rn(v, v);
      #pragma unroll
      for (int i = 0; i < 2; ++i) { uint4 o; __half2* z = (__half2*)&o; const unsigned x = r[2 * h + i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) z[j] = __hmul2(two[x >> (8 * j) & 255u], g);
        *(uint4*)(at + to_b[2 * h + i]) = o; } } } };
  auto times = [&](int k, auto part) { H* at = s + k % S * (TA + TB); Tensor xA = make_tensor(make_smem_ptr(at), LA{}); Tensor xB = make_tensor(make_smem_ptr(at + TA), LB{}); Tensor qA = tA.partition_S(xA); Tensor qB = tB.partition_S(xB); Tensor dA = tA.retile_D(rA); Tensor dB = tB.retile_D(rB);
    cute::copy(cA, qA(_, _, part), dA(_, _, part)); cute::copy(cB, qB(_, _, part), dB(_, _, part)); cute::gemm(mma, rA(_, _, part), rB(_, _, part), acc); };
  __syncthreads(); read(0); tokens(0); tokens(1); unpack(0); read(1); cp_async_wait<1>(); __syncthreads();
  for (int k = 0; k < steps; ++k) { tokens(k + 2); unpack(k + 1); read(k + 2); times(k, Int<0>{}); times(k, Int<1>{}); cp_async_wait<1>(); __syncthreads(); }
  Tensor id = make_identity_tensor(Shape<Int<M>, Int<N>>{}); Tensor cC = thr.partition_C(id); constexpr int I = decltype(size<1>(acc))::value, J = decltype(size<2>(acc))::value;
  #pragma unroll
  for (int i = 0; i < I; ++i)
    #pragma unroll
    for (int h = 0; h < 2; ++h) { const int r = get<0>(cC(2 * h, i, 0)); if (r >= ml) continue; const float sa = p.sa[m0 + r] * *p.whole[0]; float* o = p.out + (long)(m0 + r) * p.n + n0;
      for (int j = 0; j < J; ++j) { const int q = get<1>(cC(0, 0, j)); float2 v = make_float2(acc(2 * h, i, j), acc(2 * h + 1, i, j)); v.x *= sa; v.y *= sa;
        if (p.swiglu) { if (j >= J / 2) continue; const float g = p.sa[m0 + r] * *p.whole[1]; v.x = v.x / (1.f + expf(-v.x)) * acc(2 * h, i, j + J / 2) * g; v.y = v.y / (1.f + expf(-v.y)) * acc(2 * h + 1, i, j + J / 2) * g; }
        if (n0 + q >= p.n) continue; if (p.add) { const float2 w = *(const float2*)(o + q); v.x += w.x; v.y += w.y; } *(float2*)(o + q) = v; } } }
}  // namespace vb
extern "C" int vb_ready(const vb::Ready* p, void* stream) { return p->k % 4 ? cudaErrorInvalidValue : vb::launch("ready", vb::ready, *p, dim3(p->n), 256, 0, stream); }
extern "C" int vb_wide(const vb::Wide* p, void* stream) { using namespace vb; if (p->k % 64 || p->n % 128 || p->m <= 0) return cudaErrorInvalidValue; const int no = p->swiglu ? N / 2 : N;
  return launch("wide", wide, *p, dim3((p->m + M - 1) / M * ((p->n + no - 1) / no)), T, SHARED, stream); }
