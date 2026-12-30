// Stage 5 of the LTX video decoder as two fused kernels around the neighbourhood attention (na.cu). dim 256, 4 heads of 64, bf16 in and out,
// fp32 in between. A block handles 64 consecutive tokens of one frame (every frame has a multiple of 64 tokens).
#define FLASH_NAMESPACE vb
#include "flash_fwd_kernel.h"
#include "launch.h"
namespace vb {
using namespace cute;
using E = cutlass::bfloat16_t;
constexpr int M = 64, D = 256;

// One thread's view of the usual [M x D] and [M x N] tiles.
template<int N> struct Tile {
  using T = Flash_fwd_kernel_traits<D, M, N, 4, false, false, E>;
  static constexpr int A = M * D * 2, B = N * D * 2;  // bytes of an [M, D] and an [N, D] tile in shared memory
};
__device__ __forceinline__ void cp16(void* d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((unsigned)__cvta_generic_to_shared(d)), "l"(s)); }

template<class T, class Smem> __device__ __forceinline__ void load_tile(Smem& s, const E* g, long stride) {  // rows of 256 at g + row * stride
  typename T::GmemTiledCopyQKV cp; auto th = cp.get_thread_slice(threadIdx.x); Tensor d = th.partition_D(s);
  Tensor id = make_identity_tensor(make_shape(size<0>(s), size<1>(s))); Tensor c = th.partition_S(id);
  #pragma unroll
  for (int m = 0; m < size<1>(d); ++m)
    #pragma unroll
    for (int k = 0; k < size<2>(d); ++k) cp16(&d(0, m, k), g + get<0>(c(0, m, k)) * stride + get<1>(c(0, m, k)));
}
template<class T, class Smem> __device__ __forceinline__ void store_tile(Smem& s, E* g, long stride) {
  typename T::GmemTiledCopyQKV cp; auto th = cp.get_thread_slice(threadIdx.x); Tensor d = th.partition_S(s);
  Tensor id = make_identity_tensor(make_shape(size<0>(s), size<1>(s))); Tensor c = th.partition_S(id);
  #pragma unroll
  for (int m = 0; m < size<1>(d); ++m)
    #pragma unroll
    for (int k = 0; k < size<2>(d); ++k) *(uint4*)(g + get<0>(c(0, m, k)) * stride + get<1>(c(0, m, k))) = *(uint4*)&d(0, m, k);
}
// Accumulator element (mi, ni) of a thread: row lane/4 + 8 mi of the warp's 16, column 8 (ni/2) + 2 (lane%4) + ni%2.
__device__ __forceinline__ int acol(int ni) { return ni / 2 * 8 + threadIdx.x % 4 * 2 + ni % 2; }
__device__ __forceinline__ int arow(int mi) { return threadIdx.x / 32 * 16 + threadIdx.x % 32 / 4 + 8 * mi; }

struct Pre { E *x; const E* up; E *q, *k, *v; const E *wc; const float* bc; const E* wq; const float *bq, *mod, *qn, *kn, *rt, *rh, *rw; int f0, H, W, R; };
// x += up @ wc + bc;  h = norm(x) * nw * scale + shift;  q, k, v = h @ wq + bq;  q, k: rms norm * weight, then rotary by position.
// wc is [256 in, 256 out] (transposed weight), wq [768 out, 256 in]; mod = scale (1 + s) * nw [256], shift [256].
__global__ void pre(__grid_constant__ const Pre p) {
  constexpr int N = 32; using T = typename Tile<N>::T; extern __shared__ char sm[];
  const int hw = p.H * p.W; const long tok = (long)blockIdx.x * M; const int f = p.f0 + tok / hw, in = tok % hw, lane = threadIdx.x % 32; const long at = (long)f * hw + in;
  Tensor sA = make_tensor(make_smem_ptr((E*)sm), typename T::SmemLayoutQ{});
  Tensor sX = make_tensor(sA.data() + size(sA), typename T::SmemLayoutQ{});
  Tensor sB = make_tensor(sX.data() + size(sX), typename T::SmemLayoutKV{});
  Tensor sB2 = make_tensor(sB.data() + size(sB), typename T::SmemLayoutKV{});
  typename T::TiledMma mma; auto thr = mma.get_thread_slice(threadIdx.x);
  auto scA = make_tiled_copy_A(typename T::SmemCopyAtom{}, mma); auto stA = scA.get_thread_slice(threadIdx.x); Tensor tA = stA.partition_S(sA); Tensor rA = thr.partition_fragment_A(sA);
  auto scB = make_tiled_copy_B(typename T::SmemCopyAtom{}, mma); auto stB = scB.get_thread_slice(threadIdx.x); Tensor rB = thr.partition_fragment_B(sB);
  auto scV = make_tiled_copy_B(typename T::SmemCopyAtomTransposed{}, mma); auto stV = scV.get_thread_slice(threadIdx.x);
  auto scC = make_tiled_copy_C(typename T::SmemCopyAtomO{}, mma); auto stC = scC.get_thread_slice(threadIdx.x);
  load_tile<T>(sA, p.up + tok * D, D); load_tile<T>(sX, p.x + at * D, D); load_tile<T>(sB, p.wc, D); cp_async_fence();
  Tensor acc = partition_fragment_C(mma, Shape<Int<M>, Int<D>>{}); clear(acc);
  #pragma unroll 1
  for (int n = 0; n < D / N; ++n) {
    if (n + 1 < D / N) { if (n % 2) load_tile<T>(sB, p.wc + (n + 1) * N * D, D); else load_tile<T>(sB2, p.wc + (n + 1) * N * D, D); }
    cp_async_fence(); cp_async_wait<1>(); __syncthreads();
    auto step = [&](auto& s) {
      Tensor sVt = make_tensor(s.data(), typename T::SmemLayoutVtransposed{}); Tensor sVn = make_tensor(s.data().get(), typename T::SmemLayoutVtransposedNoSwizzle{});
      Tensor rV = thr.partition_fragment_B(sVn); Tensor tV = stV.partition_S(sVt);
      #pragma unroll
      for (int i = 0; i < N / 16; ++i) {
        Tensor va = stA.retile_D(rA); cute::copy(scA, tA(_, _, n * (N / 16) + i), va(_, _, 0));
        Tensor vb_ = stV.retile_D(rV); cute::copy(scV, tV(_, _, i), vb_(_, _, i)); cute::gemm(mma, rA(_, _, 0), rV(_, _, i), acc);
      }
    };
    if (n % 2) step(sB2); else step(sB);
    __syncthreads();
  }
  Tensor a = make_tensor(acc.data(), convert_layout_acc_rowcol(acc.layout()));
  { Tensor rX = make_fragment_like<E>(acc); Tensor d = stC.retile_S(rX); Tensor s = stC.partition_D(sX); cute::copy(scC, s, d);  // residual
    Tensor x = make_tensor(rX.data(), convert_layout_acc_rowcol(rX.layout()));
    #pragma unroll
    for (int m = 0; m < 2; ++m) { float ss = 0;
      #pragma unroll
      for (int c = 0; c < size<1>(a); ++c) { a(m, c) += float(x(m, c)) + p.bc[acol(c)]; x(m, c) = E(a(m, c)); ss += a(m, c) * a(m, c); }
      SumOp<float> op; ss = rsqrtf(Allreduce<4>::run(ss, op) / D + 1e-6f);
      #pragma unroll
      for (int c = 0; c < size<1>(a); ++c) a(m, c) = a(m, c) * ss * p.mod[acol(c)] + p.mod[D + acol(c)];
    }
    __syncthreads(); cute::copy(scC, d, s);
    Tensor rH = vb::convert_type<E>(acc); Tensor dh = stC.retile_S(rH); Tensor sh = stC.partition_D(sA); cute::copy(scC, dh, sh); }
  // q, k, v: twelve 64-wide heads, two weight tiles each
  load_tile<T>(sB, p.wq, D); load_tile<T>(sB2, p.wq + N * D, D); cp_async_fence();
  __syncthreads(); store_tile<T>(sX, p.x + at * D, D);
  float cs[2][8], sn[2][8];
  #pragma unroll
  for (int m = 0; m < 2; ++m) { int row = in + arow(m), h = row / p.W, w = row % p.W;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { int pr = i * 4 + lane % 4; const float* t = pr < 8 ? p.rt + (f * 8 + pr) * 2 : pr < 20 ? p.rh + (h * 12 + pr - 8) * 2 : p.rw + (w * 12 + pr - 20) * 2; cs[m][i] = t[0]; sn[m][i] = t[1]; } }
  const long ring = (long)(f % p.R) * hw + in;
  Tensor sO = make_tensor(sX.data(), typename T::SmemLayoutQ{});  // [64 tokens, 256]: the four heads of q, k or v, in row order
  #pragma unroll 1
  for (int part = 0; part < 3; ++part) {
    #pragma unroll 1
    for (int head = 0; head < 4; ++head) {
      Tensor s0 = partition_fragment_C(mma, Shape<Int<M>, Int<N>>{}); Tensor s1 = partition_fragment_C(mma, Shape<Int<M>, Int<N>>{}); clear(s0); clear(s1);
      cp_async_wait<0>(); __syncthreads();
      Tensor tB = stB.partition_S(sB); Tensor tB2 = stB.partition_S(sB2);
      vb::gemm(s0, rA, rB, tA, tB, mma, scA, scB, stA, stB); vb::gemm(s1, rA, rB, tA, tB2, mma, scA, scB, stA, stB);
      __syncthreads();
      const int t = part * 4 + head + 1; if (t < 12) { load_tile<T>(sB, p.wq + t * 2 * N * D, D); load_tile<T>(sB2, p.wq + (t * 2 + 1) * N * D, D); } cp_async_fence();
      Tensor a0 = make_tensor(s0.data(), convert_layout_acc_rowcol(s0.layout())); Tensor a1 = make_tensor(s1.data(), convert_layout_acc_rowcol(s1.layout()));
      #pragma unroll
      for (int m = 0; m < 2; ++m) { float ss = 0; const float* b = p.bq + (t - 1) * 64;
        #pragma unroll
        for (int c = 0; c < N / 4; ++c) { a0(m, c) += b[acol(c)]; a1(m, c) += b[N + acol(c)]; ss += a0(m, c) * a0(m, c) + a1(m, c) * a1(m, c); }
        if (part < 2) { SumOp<float> op; ss = rsqrtf(Allreduce<4>::run(ss, op) / 64 + 1e-6f); const float* nw = part ? p.kn : p.qn;
          #pragma unroll
          for (int half = 0; half < 2; ++half)
            #pragma unroll
            for (int i = 0; i < 4; ++i) { auto& z = half ? a1 : a0; int col = half * N + acol(2 * i); float u = z(m, 2 * i) * ss * nw[col], w = z(m, 2 * i + 1) * ss * nw[col + 1], co = cs[m][half * 4 + i], si = sn[m][half * 4 + i];
              z(m, 2 * i) = u * co - w * si; z(m, 2 * i + 1) = u * si + w * co; } }
      }
      // write the head's columns of the [M, 256] tile, two values at a time
      #pragma unroll
      for (int half = 0; half < 2; ++half)
        #pragma unroll
        for (int m = 0; m < 2; ++m)
          #pragma unroll
          for (int i = 0; i < 4; ++i) { auto& z = half ? a1 : a0; E e[2] = {E(z(m, 2 * i)), E(z(m, 2 * i + 1))}; *(unsigned*)&sO(arow(m), head * 64 + half * N + acol(2 * i)) = *(unsigned*)e; }
    }
    __syncthreads(); store_tile<T>(sO, (part == 0 ? p.q : part == 1 ? p.k : p.v) + ring * D, D); __syncthreads();
  }
}

struct Post { E* x; const E *a, *wp; const float* bp; const E *wg, *wu, *wd; const float* mod; };
// h = x + a @ wp + bp;  z = norm(h) * scale + shift;  x = h + (silu(z @ wg) * (z @ wu)) @ wd.  wp, wd transposed: [in, out]; wg, wu [1024, 256].
__global__ void post(__grid_constant__ const Post p) {
  constexpr int N = 32; using T = typename Tile<N>::T; extern __shared__ char sm[]; const long tok = (long)blockIdx.x * M;
  Tensor sA = make_tensor(make_smem_ptr((E*)sm), typename T::SmemLayoutQ{});
  Tensor sG = make_tensor(sA.data() + size(sA), typename T::SmemLayoutKV{});
  Tensor sU = make_tensor(sG.data() + size(sG), typename T::SmemLayoutKV{});
  Tensor sD = make_tensor(sU.data() + size(sU), typename T::SmemLayoutKV{});
  Tensor sX = make_tensor(sG.data(), typename T::SmemLayoutQ{});  // the two weight tiles hold x while they are free
  typename T::TiledMma mma; auto thr = mma.get_thread_slice(threadIdx.x);
  auto scA = make_tiled_copy_A(typename T::SmemCopyAtom{}, mma); auto stA = scA.get_thread_slice(threadIdx.x); Tensor tA = stA.partition_S(sA); Tensor rA = thr.partition_fragment_A(sA);
  auto scB = make_tiled_copy_B(typename T::SmemCopyAtom{}, mma); auto stB = scB.get_thread_slice(threadIdx.x); Tensor rB = thr.partition_fragment_B(sG); Tensor tG = stB.partition_S(sG); Tensor tU = stB.partition_S(sU);
  auto scV = make_tiled_copy_B(typename T::SmemCopyAtomTransposed{}, mma); auto stV = scV.get_thread_slice(threadIdx.x);
  Tensor sVt = make_tensor(sD.data(), typename T::SmemLayoutVtransposed{}); Tensor sVn = make_tensor(sD.data().get(), typename T::SmemLayoutVtransposedNoSwizzle{});
  Tensor rV = thr.partition_fragment_B(sVn); Tensor tV = stV.partition_S(sVt);
  auto scC = make_tiled_copy_C(typename T::SmemCopyAtomO{}, mma); auto stC = scC.get_thread_slice(threadIdx.x);
  load_tile<T>(sA, p.a + tok * D, D); load_tile<T>(sX, p.x + tok * D, D); load_tile<T>(sD, p.wp, D); cp_async_fence();
  Tensor acc = partition_fragment_C(mma, Shape<Int<M>, Int<D>>{}); clear(acc);
  #pragma unroll 1
  for (int n = 0; n < D / N; ++n) {
    cp_async_wait<0>(); __syncthreads();
    #pragma unroll
    for (int i = 0; i < N / 16; ++i) {
      Tensor va = stA.retile_D(rA); cute::copy(scA, tA(_, _, n * (N / 16) + i), va(_, _, 0)); Tensor vv = stV.retile_D(rV); cute::copy(scV, tV(_, _, i), vv(_, _, i));
      cute::gemm(mma, rA(_, _, 0), rV(_, _, i), acc);
    }
    __syncthreads(); if (n + 1 < D / N) load_tile<T>(sD, p.wp + (n + 1) * N * D, D); cp_async_fence();
  }
  Tensor a = make_tensor(acc.data(), convert_layout_acc_rowcol(acc.layout()));
  { Tensor r = make_fragment_like<E>(acc); Tensor d = stC.retile_S(r); Tensor s = stC.partition_D(sX); cute::copy(scC, s, d); Tensor x = make_tensor(r.data(), convert_layout_acc_rowcol(r.layout()));
    #pragma unroll
    for (int m = 0; m < 2; ++m) { float ss = 0;
      #pragma unroll
      for (int c = 0; c < size<1>(a); ++c) { a(m, c) += float(x(m, c)) + p.bp[acol(c)]; ss += a(m, c) * a(m, c); }
      SumOp<float> op; ss = rsqrtf(Allreduce<4>::run(ss, op) / D + 1e-6f);
      #pragma unroll
      for (int c = 0; c < size<1>(a); ++c) x(m, c) = E(a(m, c) * ss * p.mod[acol(c)] + p.mod[D + acol(c)]);
    }
    __syncthreads(); Tensor sh = stC.partition_D(sA); cute::copy(scC, d, sh); }
  load_tile<T>(sG, p.wg, D); load_tile<T>(sU, p.wu, D); cp_async_fence();
  #pragma unroll 1
  for (int n = 0; n < 1024 / N; ++n) {
    cp_async_wait<0>(); __syncthreads();
    load_tile<T>(sD, p.wd + n * N * D, D); cp_async_fence();
    Tensor g = partition_fragment_C(mma, Shape<Int<M>, Int<N>>{}); Tensor u = partition_fragment_C(mma, Shape<Int<M>, Int<N>>{}); clear(g); clear(u);
    vb::gemm(g, rA, rB, tA, tG, mma, scA, scB, stA, stB); vb::gemm(u, rA, rB, tA, tU, mma, scA, scB, stA, stB);
    cp_async_wait<0>(); __syncthreads();
    if (n + 1 < 1024 / N) { load_tile<T>(sG, p.wg + (n + 1) * N * D, D); load_tile<T>(sU, p.wu + (n + 1) * N * D, D); } cp_async_fence();
    #pragma unroll
    for (int i = 0; i < size(g); ++i) g(i) = g(i) / (1.f + expf(-g(i))) * u(i);
    Tensor rP = vb::convert_type<E>(g); Tensor tP = make_tensor(rP.data(), convert_layout_acc_Aregs<typename T::TiledMma>(rP.layout()));
    gemm_rs(acc, tP, rV, tV, mma, scV, stV);
  }
  __syncthreads();
  Tensor rO = vb::convert_type<E>(acc); Tensor d = stC.retile_S(rO); Tensor s = stC.partition_D(sA); cute::copy(scC, d, s); __syncthreads();
  store_tile<T>(sA, p.x + tok * D, D);
}
constexpr size_t A = Tile<32>::A, B = Tile<32>::B;
}  // namespace vb
extern "C" int vb_pre(const vb::Pre* p, long tokens, void* stream) { return vb::launch("pre", vb::pre, *p, dim3((unsigned)(tokens / vb::M)), 128, 2 * vb::A + 2 * vb::B, stream); }
extern "C" int vb_post(const vb::Post* p, long tokens, void* stream) { return vb::launch("post", vb::post, *p, dim3((unsigned)(tokens / vb::M)), 128, vb::A + 3 * vb::B, stream); }
