// int8 matrix product with the block's bookkeeping in its last step:
//   out[m, n] = residual[m, n] + gate[row[m], n] * (sum_k a[m, k] w[n, k] * sa[m] * sw[n] + bias[n])      (residual, gate and bias optional)
// in fp32, rounded once to E, bf16 or fp16.  Or an activation of the product: tanh GELU, or SwiGLU, silu(first half of n) * second half, where a tile holds matching
// columns of both halves so that only their product is ever written.  Or queries, keys and values in heads of D
// columns, one or two to a tile, of which the queries and keys are normalised per head and turned by the rotary embedding.  Tiles are visited in chunks of rows that stay in the L2 cache while the weights stream past them
// (chunk: tiles, or 0 for what suits the shape).  Such queries, keys and values can also be written the way the int8 attention reads them, without a detour through bf16.
#define FLASH_NAMESPACE vb
#include "flash_fwd_kernel.h"
#include "launch.h"
#include "packed.h"
#include "tile.h"
namespace vb {
using namespace cute;
struct Gemm8 { const int8_t *a, *w; const float *sa, *sw; const void *bias, *gate, *residual; const int* row; void* out; long m; int n, k, sw_step, chunk, act, half; const void *turn, *norm[2]; float eps; int head, weave; float gain; float* sums; Packed to; };
// act: 0 none, 2 tanh GELU, 3 SwiGLU (n counts both halves), 4 norm and turn, 5 the same into `to` instead of out, for heads of 128 that do not alternate.  half: fp16 instead of bf16.  For 4: heads of 128 or 64 columns; weave: q, k and v
// alternate head by head instead of following each other; turn [m, 2 P] holds the cosines and sines of a head's pairs (i, i + P), i < P = 3/8 head; norm: weights
// for q and k, if any; gain: a further factor of q.  sums [m, tiles of n]: where the sum of the squares of a row's results in a tile goes, if anywhere.

template<int M_, int N_, int K_, int S_, int WM, int WN> struct Shape8 {  // WM x WN warps share the tile
  static constexpr int M = M_, N = N_, K = K_, S = S_, W = WM * WN, bits = K == 64 ? 2 : 3;
  using LA = decltype(composition(Swizzle<bits, 4, bits>{}, Layout<Shape<Int<M>, Int<K>>, Stride<Int<K>, _1>>{}));
  using LB = decltype(composition(Swizzle<bits, 4, bits>{}, Layout<Shape<Int<N>, Int<K>>, Stride<Int<K>, _1>>{}));
  using Mma = TiledMMA<MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>, Layout<Shape<Int<WM>, Int<WN>, _1>>, Tile<Int<16 * WM>, Int<16 * WN>, _32>>;
  static constexpr int TA = M * K, TB = N * K, bytes = S * (TA + TB) > M * N * 2 ? S * (TA + TB) : M * N * 2;
};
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
__device__ __forceinline__ void ask(const void* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
#ifndef VB_AHEAD
#define VB_AHEAD 8
#endif
constexpr int AHEAD = VB_AHEAD;  // steps between asking the L2 cache for something and needing it
template<class C, class E, int ACT, int D, int R> __global__ __maxnreg__(R) void gemm8(__grid_constant__ const Gemm8 p) {
  const E *p_bias = (const E*)p.bias, *p_gate = (const E*)p.gate, *p_residual = (const E*)p.residual; E* p_out = (E*)p.out;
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
    // The first tile to need a stretch of weights or of tokens asks the L2 cache for it, and every tile for its part of the residual.
    if (k + AHEAD < steps) {
      if (b % rows == 0) for (int u = tidx; u < N * (K / 64); u += T) ask(p.w + col(u / (K / 64)) * p.k + (long)(k + AHEAD) * K + u % (K / 64) * 64);
      if (n0 == 0) for (int u = tidx; u < ml * (K / 64); u += T) ask(p.a + (m0 + u / (K / 64)) * p.k + (long)(k + AHEAD) * K + u % (K / 64) * 64);
    } else if (k + AHEAD == steps && p.residual) for (int u = tidx; u < ml * (NO / 32); u += T) ask(p_residual + (m0 + u / (NO / 32)) * no + n0 + min(u % (NO / 32) * 32, nl - 1));
    cp_async_wait<S - 2>(); __syncthreads(); if (k + 1 < steps) regs(k + 1, Int<0>{});
    { Tensor xa = rA(_, _, Int<KS - 1>{}); Tensor xb = rB(_, _, Int<KS - 1>{}); cute::gemm(mma, xa, xb, acc); }
  }
  cp_async_wait<0>(); __syncthreads();
  // Last step.  The residual comes in and the result goes out through shared memory, 16 bytes at a time.  A thread's results are pairs of neighbouring columns
  // in 2 I rows and 2 J columns, so what belongs to a row or a column is looked up once.
  E* st = (E*)sm;
  if (ACT == 0 && p_residual) { const E* g = p_residual + m0 * no + n0;
    for (int u = tidx; u < M * NO / 8; u += T) { const int r = u / (NO / 8), q = u % (NO / 8) * 8; if (r < ml && q < nl) *(uint4*)(st + r * NO + q) = *(const uint4*)(g + (long)r * no + q); }
    __syncthreads(); }
  Tensor id = make_identity_tensor(Shape<Int<M>, Int<N>>{}); Tensor cC = thr.partition_C(id); constexpr int I = decltype(size<1>(acc))::value, J = decltype(size<2>(acc))::value / F;
  int r_[2 * I], q_[J]; long gr[2 * I]; float sa[2 * I], sw[F][2 * J], bias[F][2 * J], gate[2 * J]; bool one = true;
  #pragma unroll
  for (int i = 0; i < 2 * I; ++i) { const int r = r_[i] = get<0>(cC(i % 2 * 2, i / 2, 0)), at = min(r, ml - 1); sa[i] = p.sa[m0 + at]; gr[i] = p_gate && p.row ? (long)p.row[m0 + at] * no : 0; one &= gr[i] == gr[0]; }
  #pragma unroll
  for (int j = 0; j < J; ++j) { q_[j] = get<1>(cC(0, 0, j));
    #pragma unroll
    for (int e = 0; e < 2; ++e) { const long c = n0 + min(q_[j] + e, nl - 1); gate[2 * j + e] = p_gate && one ? float(p_gate[gr[0] + c]) : 1.f;
      #pragma unroll
      for (int f = 0; f < F; ++f) { sw[f][2 * j + e] = p.sw[(c + f * no) * p.sw_step]; bias[f][2 * j + e] = p_bias ? float(p_bias[c + f * no]) : 0.f; } } }
  if constexpr (ACT >= 4) { constexpr int CELLS = N / D, P = D * 3 / 8, JOBS = P / 8 + (D - 2 * P) / 8, ROW = CELLS * JOBS, H = M / 2, SIDE = N / (2 * J); static_assert(N == 128 && SIDE == 8);
    auto kind = [&](int c) { const int at = n0 / D + c; return p.weave ? at % 3 : at / (no / D / 3); };  // 0 queries, 1 keys, 2 values
    // Half of the rows at a time: their values, eight partial sums of squares per row and head and the cosines and sines meet in shared memory; then a
    // thread turns eight pairs of a row, or passes on eight of the values that do not turn.
    if (ACT == 5 || CELLS > 1 || kind(0) < 2) { const int slot = q_[0] / 2 % SIDE;
      float *fs = (float*)sm, *red = fs + H * N; E* tab = (E*)(red + H * CELLS * SIDE); static_assert(H * N * 4 + H * CELLS * SIDE * 4 + H * 2 * P * 2 <= C::bytes); E* g = p_out + m0 * no + n0;
      for (int h = 0; h < M; h += H) {
        #pragma unroll
        for (int i = 0; i < 2 * I; ++i) if (r_[i] >= h && r_[i] < h + H) { float sum[CELLS];
          #pragma unroll
          for (int c = 0; c < CELLS; ++c) sum[c] = 0;
          #pragma unroll
          for (int j = 0; j < J; ++j) { float2 x; x.x = float(acc(i % 2 * 2, i / 2, j)) * sa[i] * sw[0][2 * j] + bias[0][2 * j]; x.y = float(acc(i % 2 * 2 + 1, i / 2, j)) * sa[i] * sw[0][2 * j + 1] + bias[0][2 * j + 1];
            sum[j * CELLS / J] += x.x * x.x + x.y * x.y; *(float2*)(fs + (r_[i] - h) * N + q_[j]) = x; }
          #pragma unroll
          for (int c = 0; c < CELLS; ++c) red[((r_[i] - h) * CELLS + c) * SIDE + slot] = sum[c]; }
        for (int u = tidx; u < H * P / 4; u += T) { const int r = h + u / (P / 4); if (ACT == 5 || r < ml) *(uint4*)(tab + u * 8) = *(const uint4*)((const E*)p.turn + (m0 + min(r, ml - 1)) * 2 * P + u % (P / 4) * 8); }
        __syncthreads();
        for (int u = tidx; u < H * ROW; u += T) { const int r = u / ROW, c = u / JOBS % CELLS, job = u % JOBS, q = job < P / 8 ? job * 8 : 2 * P + (job - P / 8) * 8, what = kind(c); if (ACT == 5 ? what == 2 : h + r >= ml) continue;
          float *x = fs + r * N + c * D + q; const float *part = red + (r * CELLS + c) * SIDE; const float4 a = ((const float4*)part)[0], b = ((const float4*)part)[1]; E* o = g + (long)(h + r) * no + c * D + q;
          const E* norm = what < 2 ? (const E*)p.norm[what] : nullptr; const float inv = what < 2 ? rsqrtf(((a.x + a.y) + (a.z + a.w) + ((b.x + b.y) + (b.z + b.w))) / D + p.eps) * (what ? 1.f : p.gain) : 1.f;
          auto take = [&](float* v, int at) { *(float4*)v = *(const float4*)(x + at); *(float4*)(v + 4) = *(const float4*)(x + at + 4); uint4 w; if (norm) w = *(const uint4*)(norm + q + at);
            #pragma unroll
            for (int e = 0; e < 8; ++e) { v[e] *= inv; if (norm) v[e] *= float(((const E*)&w)[e]); } };
          auto give = [&](float* v, int at) { if constexpr (ACT == 5) { hadamard<8>(v); *(float4*)(x + at) = *(const float4*)v; *(float4*)(x + at + 4) = *(const float4*)(v + 4); } else { uint4 w;
            #pragma unroll
            for (int e = 0; e < 8; ++e) ((E*)&w)[e] = E(v[e]);
            *(uint4*)(o + at) = w; } };
          float l[8]; take(l, 0);
          if (job < P / 8) { float w[8]; take(w, P);
            if (what < 2) { const uint4 c4 = *(const uint4*)(tab + r * 2 * P + q), s4 = *(const uint4*)(tab + r * 2 * P + P + q);
              #pragma unroll
              for (int e = 0; e < 8; ++e) { const float co = float(((const E*)&c4)[e]), si = float(((const E*)&s4)[e]), y = si * l[e] + co * w[e]; l[e] = co * l[e] - si * w[e]; w[e] = y; } }
            give(w, P); }
          give(l, 0); }
        __syncthreads();
        // For the int8 attention: the rest of the Hadamard transform, whose first three stages are behind the values above, on combs of 16; the largest value of a query, or of 64 keys or values; and the rounding.
        // Rows behind the last token are copies of it, which the attention leaves out.
        if constexpr (ACT == 5) { static_assert(D == 128 && H % CHUNK == 0 && T == 256); constexpr int JOB = H * 8 / T; const int heads = no / D / 3, head = n0 / D % heads, what = kind(0); const long m1 = m0 + h, next = heads * 128l; float x[JOB][16];
          if (h < ml) {
          UR for (int i = 0; i < JOB; ++i) { const int u = tidx + i * T;
            if (what < 2) { UR for (int e = 0; e < 16; ++e) x[i][e] = fs[u / 8 * N + e * 8 + u % 8]; hadamard<16>(x[i]); }
            else UR for (int z = 0; z < 2; ++z) UR for (int e = 0; e < 8; e += 4) *(float4*)&x[i][z * 8 + e] = *(const float4*)(fs + (u / 16 * 2 + z) * N + u % 16 * 8 + e); }
          constexpr float ROOT = 0.08838834764831845f / 127.f;  // 1 / sqrt(128) for the transform
          if (what == 0) UR for (int i = 0; i < JOB; ++i) { const int u = tidx + i * T, r = u / 8; float t = largest(x[i], 16); UR for (int z = 1; z < 8; z *= 2) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, z));
            if (h + r < ml) { const float f = 127.f / t; *(uint4*)(p.to.q + (m1 + r) * next + head * 128 + u % 8 * 16) = make_uint4(round4(x[i], f), round4(x[i] + 4, f), round4(x[i] + 8, f), round4(x[i] + 12, f)); if (u % 8 == 0) p.to.sq[head * p.m + m1 + r] = t * ROOT; } }
          else { constexpr int CHUNKS = H / CHUNK, EACH = JOB / CHUNKS; float t[CHUNKS], *tops = (float*)tab; __syncthreads();
            UR for (int c = 0; c < CHUNKS; ++c) { t[c] = 0; UR for (int i = 0; i < EACH; ++i) t[c] = fmaxf(t[c], largest(x[c * EACH + i], 16)); UR for (int z = 1; z < 32; z *= 2) t[c] = fmaxf(t[c], __shfl_xor_sync(0xffffffffu, t[c], z)); if (tidx % 32 == 0) tops[c * 8 + tidx / 32] = t[c]; }
            __syncthreads();
            UR for (int c = 0; c < CHUNKS; ++c) { UR for (int w = 0; w < 8; ++w) t[c] = fmaxf(t[c], tops[c * 8 + w]); if (h + c * CHUNK >= ml) continue;
              const float f = 127.f / t[c]; if (tidx == 0) (&p.to.s[head * ((p.m + CHUNK - 1) / CHUNK) + m1 / CHUNK + c].x)[what - 1] = what == 1 ? t[c] * ROOT : t[c] / 127.f;
              UR for (int i = c * EACH; i < (c + 1) * EACH; ++i) { const int u = tidx + i * T; signed char* to = p.to.kv + (m1 / 2 * next + head * 128) * 4;
                if (what == 1) *(uint4*)(to + u / 16 * 4 * next + u / 8 % 2 * 128 + u % 8 * 16) = make_uint4(round4(x[i], f), round4(x[i] + 4, f), round4(x[i] + 8, f), round4(x[i] + 12, f));
                else { auto two = [&](int e) { const float y[4] = {x[i][e], x[i][8 + e], x[i][e + 1], x[i][8 + e + 1]}; return round4(y, f); }; *(uint4*)(to + u / 16 * 4 * next + 256 + u % 16 * 16) = make_uint4(two(0), two(2), two(4), two(6)); } } } } }
          __syncthreads(); }
        }
      return; } }
  #pragma unroll
  for (int i = 0; i < 2 * I; ++i) if (r_[i] < ml)
    #pragma unroll
    for (int j = 0; j < J; ++j) if (q_[j] < nl) { E* at = st + r_[i] * NO + q_[j]; unsigned pair = ACT == 0 && p_residual ? *(unsigned*)at : 0u; E* two = (E*)&pair;
      #pragma unroll
      for (int e = 0; e < 2; ++e) { auto value = [&](int f) { return float(acc(i % 2 * 2 + e, i / 2, j + f * J)) * sa[i] * sw[f][2 * j + e] + bias[f][2 * j + e]; }; float v = value(0);
        if constexpr (ACT == 2) v = .5f * v * (1.f + tanhf(.7978845608028654f * (v + .044715f * v * v * v)));
        if constexpr (ACT == 3) v = v / (1.f + expf(-v)) * value(1);
        if constexpr (ACT == 0) { v *= p_gate && !one ? float(p_gate[gr[i] + n0 + q_[j] + e]) : gate[2 * j + e]; if (p_residual) v += float(two[e]); }
        two[e] = E(v); }
      *(unsigned*)at = pair; }
  __syncthreads(); E* g = p_out + m0 * no + n0;
  for (int u = tidx; u < M * NO / 8; u += T) { const int r = u / (NO / 8), q = u % (NO / 8) * 8; if (r < ml && q < nl) *(uint4*)(g + (long)r * no + q) = *(const uint4*)(st + r * NO + q); }
  if (ACT == 0 && p.sums) for (int u = tidx; u < M * NO / 8; u += T) { const int r = u / (NO / 8); const E* x = st + u * 8; float sum = 0;  // a row belongs to NO / 8 neighbouring threads of a warp
    #pragma unroll
    for (int e = 0; e < 8; ++e) if (u % (NO / 8) * 8 + e < nl) sum += float(x[e]) * float(x[e]);
    #pragma unroll
    for (int d = NO / 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (u % (NO / 8) == 0 && r < ml) p.sums[(m0 + r) * NT + n0 / NO] = sum; }
}
template<class C, class E, int ACT, int D> int tiled8(Gemm8 p, int chunk, void* stream) {
  if (p.k % C::K || p.n % (ACT >= 4 ? 3 * 128 : ACT == 3 ? 16 : 8) || p.m <= 0) return cudaErrorInvalidValue;
  if (!p.chunk) p.chunk = chunk;
  return launch("gemm8", &gemm8<C, E, ACT, D, 255>, p, dim3(unsigned((p.m + C::M - 1) / C::M * ((p.n + C::N - 1) / C::N))), 32 * C::W, C::bytes, stream);
}
// Two blocks per processor with small tiles, which fill each other's gaps, where the weights stay in the L2 cache; one with a tile of twice the size, which reads a
// quarter less per product, where they do not.  The chunks are found by trial on the GB10.
template<class E, int ACT, int D = 0> int run8(const Gemm8& p, void* stream) {
  if ((long)p.n * p.k > 24 << 20 && p.m > 1024) return tiled8<Shape8<256, 128, 64, 4, 4, 2>, E, ACT, D>(p, p.k > 12288 && p.n > 4096 ? 4 : 6, stream);
  return tiled8<Shape8<128, 128, 64, 3, 2, 2>, E, ACT, D>(p, 10, stream);
}
template<class E> int typed8(const Gemm8& p, void* stream) {
  switch (p.act) {
    case 0: return run8<E, 0>(p, stream);
    case 2: return run8<E, 2>(p, stream);
    case 3: return run8<E, 3>(p, stream);
    case 5: return p.head == 128 && !p.weave && p.m > 1024 ? tiled8<Shape8<256, 128, 64, 4, 4, 2>, E, 5, 128>(p, p.k > 12288 ? 4 : 6, stream) : cudaErrorInvalidValue;
    case 4: return p.head == 128 ? run8<E, 4, 128>(p, stream) : p.head == 64 ? run8<E, 4, 64>(p, stream) : cudaErrorInvalidValue;
  }
  return cudaErrorInvalidValue;
}
}  // namespace vb
extern "C" int vb_gemm8(const vb::Gemm8* p, void* stream) { return p->half ? vb::typed8<cutlass::half_t>(*p, stream) : vb::typed8<cutlass::bfloat16_t>(*p, stream); }
