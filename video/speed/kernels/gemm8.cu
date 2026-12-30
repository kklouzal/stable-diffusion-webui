// int8 matrix product with the block's bookkeeping in its last step:
//   out[m, n] = residual[m, n] + gate[row[m], n] * (sum_k a[m, k] w[n, k] * sa[m] * sw[n] + bias[n])      (residual, gate and bias optional)
// in fp32, rounded to bf16 once.  Or an activation of the product: tanh GELU, or SwiGLU, silu(first half of n) * second half, where a tile holds matching
// columns of both halves so that only their product is ever written.  Tiles are visited in chunks of rows that stay in the L2 cache while the weights stream past them.
#define FLASH_NAMESPACE vb
#include "flash_fwd_kernel.h"
#include "launch.h"
namespace vb {
using namespace cute;
using E = cutlass::bfloat16_t;
struct Gemm8 { const int8_t *a, *w; const float *sa, *sw; const E *bias, *gate, *residual; const int* row; E* out; long m; int n, k, sw_step, chunk, act; };  // act: 0 none, 2 tanh GELU, 3 SwiGLU (n counts both halves)

template<int M_, int N_, int K_, int S_, int WM, int WN> struct Shape8 {  // WM x WN warps share the tile
  static constexpr int M = M_, N = N_, K = K_, S = S_, W = WM * WN, bits = K == 64 ? 2 : 3;
  using LA = decltype(composition(Swizzle<bits, 4, bits>{}, Layout<Shape<Int<M>, Int<K>>, Stride<Int<K>, _1>>{}));
  using LB = decltype(composition(Swizzle<bits, 4, bits>{}, Layout<Shape<Int<N>, Int<K>>, Stride<Int<K>, _1>>{}));
  using Mma = TiledMMA<MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>, Layout<Shape<Int<WM>, Int<WN>, _1>>, Tile<Int<16 * WM>, Int<16 * WN>, _32>>;
  static constexpr int TA = M * K, TB = N * K, bytes = S * (TA + TB) > M * N * 2 ? S * (TA + TB) : M * N * 2;
};
__device__ __forceinline__ void cp16(void* d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((unsigned)__cvta_generic_to_shared(d)), "l"(s)); }
// A thread's share of a [ROWS, K]-byte tile, 16 bytes at a time.  Addresses are settled before the main loop: worked out inside it, they
// would keep every warp busy just behind the barrier while the matrix units run dry.
template<int ROWS, int K, int T, class L> struct Share {
  static constexpr int COUNT = ROWS * K / 16 / T, STEP = T / (K / 16); static_assert(COUNT * 16 * T == ROWS * K && STEP % 8 == 0);
  const int8_t* from[COUNT]; int to;
  template<class Row> __device__ __forceinline__ Share(const int8_t* g, long stride, const Row& row) { const int r = threadIdx.x / (K / 16), c = threadIdx.x % (K / 16) * 16; to = L{}(r, c);
    #pragma unroll
    for (int i = 0; i < COUNT; ++i) from[i] = g + row(r + i * STEP) * stride + c; }
  __device__ __forceinline__ void load(int8_t* tile, long k) const {  // the next rows of a thread are STEP lower, where the swizzle repeats
    #pragma unroll
    for (int i = 0; i < COUNT; ++i) cp16(tile + to + i * STEP * K, from[i] + k); }
};
constexpr int AHEAD = 8;  // steps between asking the L2 cache for weights and needing them
template<class C, int ACT, int R> __global__ __maxnreg__(R) void gemm8(__grid_constant__ const Gemm8 p) {
  constexpr int M = C::M, N = C::N, K = C::K, S = C::S, T = 32 * C::W; extern __shared__ char sm[]; const int tidx = threadIdx.x;
  constexpr int F = ACT == 3 ? 2 : 1, NO = N / F; const int no = p.n / F;  // columns of the result: per tile, in all
  const int MT = (p.m + M - 1) / M, NT = (no + NO - 1) / NO, steps = p.k / K; int b = blockIdx.x, c = b / (p.chunk * NT); b -= c * p.chunk * NT; const int rows = min(p.chunk, MT - c * p.chunk);
  const long m0 = long(c * p.chunk + b % rows) * M; const int n0 = b / rows * NO, ml = int(min((long)M, p.m - m0)), nl = min(NO, no - n0);
  // Row of the weights behind row q of a tile.  For SwiGLU rows q and q + NO are partners from the two halves; a thread holds both of their results.
  auto col = [&](int q) -> long { return n0 + min(q % NO, nl - 1) + (q < NO ? 0 : no); };
  int8_t* s8 = (int8_t*)sm; const Share<M, K, T, typename C::LA> a(p.a + m0 * p.k, p.k, [&](int r) -> long { return min(r, ml - 1); }); const Share<N, K, T, typename C::LB> w(p.w, p.k, col);
  typename C::Mma mma; auto thr = mma.get_thread_slice(tidx);
  Tensor s0 = make_tensor(make_smem_ptr(s8), typename C::LA{}); Tensor s1 = make_tensor(make_smem_ptr(s8 + C::TA), typename C::LB{});
  Tensor rA = thr.partition_fragment_A(s0); Tensor rB = thr.partition_fragment_B(s1); Tensor acc = partition_fragment_C(mma, Shape<Int<M>, Int<N>>{}); clear(acc);
  auto cA = make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, int8_t>{}, mma); auto tA = cA.get_thread_slice(tidx); auto cB = make_tiled_copy_B(Copy_Atom<SM75_U32x4_LDSM_N, int8_t>{}, mma); auto tB = cB.get_thread_slice(tidx);
  auto fetch = [&](int k) { if (k < steps) { int8_t* at = s8 + k % S * (C::TA + C::TB); a.load(at, (long)k * K); w.load(at + C::TA, (long)k * K); } cp_async_fence(); };
  // The registers of the next step are filled behind the barrier while the multiplications of this one are still queued, so the matrix units do not wait.
  constexpr int KS = K / 32; Tensor dA = tA.retile_D(rA); Tensor dB = tB.retile_D(rB); auto regs = [&](int k, auto part) { int8_t* at = s8 + k % S * (C::TA + C::TB);
    Tensor xA = make_tensor(make_smem_ptr(at), typename C::LA{}); Tensor xB = make_tensor(make_smem_ptr(at + C::TA), typename C::LB{}); Tensor qA = tA.partition_S(xA); Tensor qB = tB.partition_S(xB);
    cute::copy(cA, qA(_, _, part), dA(_, _, part)); cute::copy(cB, qB(_, _, part), dB(_, _, part)); };
  #pragma unroll
  for (int k = 0; k < S - 1; ++k) fetch(k);
  cp_async_wait<S - 2>(); __syncthreads(); regs(0, Int<0>{});
  for (int k = 0; k < steps; ++k) {
    for_each(make_int_sequence<KS - 1>{}, [&](auto i) { regs(k, Int<decltype(i)::value + 1>{}); { Tensor xa = rA(_, _, i); Tensor xb = rB(_, _, i); cute::gemm(mma, xa, xb, acc); } });
    fetch(k + S - 1);
    if (b % rows == 0 && k + AHEAD < steps) for (int u = tidx; u < N * (K / 64); u += T) asm volatile("prefetch.global.L2 [%0];" :: "l"(p.w + col(u / (K / 64)) * p.k + (long)(k + AHEAD) * K + u % (K / 64) * 64));
    cp_async_wait<S - 2>(); __syncthreads(); if (k + 1 < steps) regs(k + 1, Int<0>{});
    { Tensor xa = rA(_, _, Int<KS - 1>{}); Tensor xb = rB(_, _, Int<KS - 1>{}); cute::gemm(mma, xa, xb, acc); }
  }
  cp_async_wait<0>(); __syncthreads();
  // Last step.  The residual comes in and the result goes out through shared memory, 16 bytes at a time.
  E* st = (E*)sm;
  if (p.residual) { const E* g = p.residual + m0 * no + n0;
    for (int u = tidx; u < M * NO / 8; u += T) { const int r = u / (NO / 8), q = u % (NO / 8) * 8; if (r < ml && q < nl) *(uint4*)(st + r * NO + q) = *(const uint4*)(g + (long)r * no + q); }
    __syncthreads(); }
  Tensor id = make_identity_tensor(Shape<Int<M>, Int<N>>{}); Tensor cC = thr.partition_C(id);
  auto value = [&](int e, int i, int j, int r, long c) { float v = float(acc(e, i, j)) * p.sa[m0 + r] * p.sw[c * p.sw_step]; return p.bias ? v + float(p.bias[c]) : v; };
  constexpr int J = decltype(size<2>(acc))::value / F;
  #pragma unroll
  for (int j = 0; j < J; ++j)
    #pragma unroll
    for (int i = 0; i < size<1>(acc); ++i)
      #pragma unroll
      for (int e = 0; e < size<0>(acc); ++e) { auto x = cC(e, i, j); const int r = get<0>(x), q = get<1>(x); if (r >= ml || q >= nl) continue;
        float v = value(e, i, j, r, n0 + q);
        if constexpr (ACT == 2) v = .5f * v * (1.f + tanhf(.7978845608028654f * (v + .044715f * v * v * v)));
        if constexpr (ACT == 3) v = v / (1.f + expf(-v)) * value(e, i, j + J, r, n0 + no + q);
        if constexpr (ACT == 0) { if (p.gate) v *= float(p.gate[(p.row ? (long)p.row[m0 + r] * no : 0) + n0 + q]); if (p.residual) v += float(st[r * NO + q]); }
        st[r * NO + q] = E(v); }
  __syncthreads(); E* g = p.out + m0 * no + n0;
  for (int u = tidx; u < M * NO / 8; u += T) { const int r = u / (NO / 8), q = u % (NO / 8) * 8; if (r < ml && q < nl) *(uint4*)(g + (long)r * no + q) = *(const uint4*)(st + r * NO + q); }
}
template<int M, int N, int K, int S, int WM, int WN, int ACT, int R> int run8(const Gemm8& p, void* stream) {
  using C = Shape8<M, N, K, S, WM, WN>; if (p.k % K || p.n % (ACT == 3 ? 16 : 8) || p.m <= 0) return cudaErrorInvalidValue;
  return launch("gemm8", &gemm8<C, ACT, R>, p, dim3(unsigned((p.m + M - 1) / M * ((p.n + N - 1) / N))), 32 * WM * WN, C::bytes, stream);
}
}  // namespace vb
extern "C" int vb_gemm8(const vb::Gemm8* p, void* stream) {
  using namespace vb;
  switch (p->act) {
    case 0: return run8<128, 128, 64, 3, 2, 2, 0, 255>(*p, stream);
    case 2: return run8<128, 128, 64, 3, 2, 2, 2, 255>(*p, stream);
    case 3: return run8<128, 128, 64, 3, 2, 2, 3, 255>(*p, stream);
  }
  return cudaErrorInvalidValue;
}
