// 3D neighbourhood attention, NATTEN semantics (window of exactly kt x kh x kw, shifted inward at the edges), bf16, head dim 64.
// Queries are taken in blocks of BT x 4 x 4 that share one set of keys; warp a holds the 16 queries of frame a and skips key chunks
// outside its window. Q may be a slab of frames [qt0, qt1) of a clip of T frames, K/V a ring of R frames (frame f lives at f % R).
#define FLASH_NAMESPACE vb
#include "flash_fwd_kernel.h"
#include "launch.h"
namespace vb {
using namespace cute;
struct NaParams { void *q, *k, *v, *o; int T, H, W, NH, qt0, qt1, R, kt, kh, kw; float scale_log2; int Rq; };  // Rq > 0: Q is a ring too
__host__ __device__ __forceinline__ int first(int i, int n, int k) { int s = i - k / 2; s = s < 0 ? 0 : s; return s > n - k ? n - k : s; }
__device__ __forceinline__ void cp16(void* d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((unsigned)__cvta_generic_to_shared(d)), "l"(s)); }

template<class T, int BT> __global__ void na(__grid_constant__ const NaParams p) {
  using E = typename T::Element; constexpr int BH = 4, BW = 4, M = BT * 16, N = T::kBlockN, D = 64; static_assert(T::kNWarps == BT && T::kBlockM == M);
  extern __shared__ char smem_[]; const int tidx = threadIdx.x, warp = tidx / 32, lane = tidx % 32;
  const int nwb = (p.W + BW - 1) / BW, wq = (blockIdx.x % nwb) * BW, hq = (blockIdx.x / nwb) * BH, tq = p.qt0 + blockIdx.z * BT, head = blockIdx.y;
  const int tl = min(tq + BT, p.qt1) - 1, hl = min(hq + BH, p.H) - 1, wl = min(wq + BW, p.W) - 1;  // last real query of the block
  const int rt = first(tq, p.T, p.kt), rh = first(hq, p.H, p.kh), rw = first(wq, p.W, p.kw);
  const int nt = first(tl, p.T, p.kt) + p.kt - rt, nh = first(hl, p.H, p.kh) + p.kh - rh, nw = first(wl, p.W, p.kw) + p.kw - rw;
  const int plane = nh * nw, total = nt * plane, chunks = (total + N - 1) / N;
  const long sw = (long)p.NH * D, sh = sw * p.W, st = sh * p.H;

  Tensor sQ = make_tensor(make_smem_ptr(reinterpret_cast<E*>(smem_)), typename T::SmemLayoutQ{});
  Tensor sK = make_tensor(sQ.data() + size(sQ), typename T::SmemLayoutKV{});
  Tensor sV = make_tensor(sK.data() + size(sK), typename T::SmemLayoutKV{});
  Tensor sVt = make_tensor(sV.data(), typename T::SmemLayoutVtransposed{});
  Tensor sVtN = make_tensor(sV.data().get(), typename T::SmemLayoutVtransposedNoSwizzle{});
  unsigned* tab = (unsigned*)(smem_ + T::kSmemSize);  // key j of the region: visible-to mask over the 4x4 queries << 16 | t << 10 | h << 5 | w

  for (int j = tidx; j < chunks * N; j += T::kNThreads) {
    unsigned e = 0;
    if (j < total) {
      int kt = j / plane, r = j - kt * plane, kh = r / nw, kw = r - kh * nw; unsigned hm = 0, wm = 0;
      for (int b = 0; b < 4; ++b) {
        int s = first(min(hq + b, hl), p.H, p.kh) - rh; if (kh >= s && kh < s + p.kh) hm |= 0xfu << (4 * b);
        s = first(min(wq + b, wl), p.W, p.kw) - rw; if (kw >= s && kw < s + p.kw) wm |= 0x1111u << b;
      }
      e = (hm & wm) << 16 | kt << 10 | kh << 5 | kw;
    }
    tab[j] = e;
  }
  const int ts = first(min(tq + warp, tl), p.T, p.kt) - rt;  // this warp's key frames: [ts, ts + kt)
  const int c0 = ts * plane / N, c1 = ((ts + p.kt) * plane + N - 1) / N;

  typename T::GmemTiledCopyQKV gcp; auto gthr = gcp.get_thread_slice(tidx);
  Tensor tQsQ = gthr.partition_D(sQ);
  Tensor tKsK = gthr.partition_D(sK);
  Tensor tVsV = gthr.partition_D(sV);
  Tensor cQ = make_identity_tensor(make_shape(size<0>(sQ), size<1>(sQ)));
  Tensor cKV = make_identity_tensor(make_shape(size<0>(sK), size<1>(sK)));
  Tensor tQcQ = gthr.partition_S(cQ);
  Tensor tKcK = gthr.partition_S(cKV);
  typename T::TiledMma mma; auto thr = mma.get_thread_slice(tidx);
  Tensor tSrQ = thr.partition_fragment_A(sQ);
  Tensor tSrK = thr.partition_fragment_B(sK);
  Tensor tOrVt = thr.partition_fragment_B(sVtN);
  Tensor acc_o = partition_fragment_C(mma, Shape<Int<M>, Int<D>>{});
  auto scQ = make_tiled_copy_A(typename T::SmemCopyAtom{}, mma); auto stQ = scQ.get_thread_slice(tidx); Tensor tSsQ = stQ.partition_S(sQ);
  auto scK = make_tiled_copy_B(typename T::SmemCopyAtom{}, mma); auto stK = scK.get_thread_slice(tidx); Tensor tSsK = stK.partition_S(sK);
  auto scV = make_tiled_copy_B(typename T::SmemCopyAtomTransposed{}, mma); auto stV = scV.get_thread_slice(tidx); Tensor tOsVt = stV.partition_S(sVt);

  const E *gq = (const E*)p.q + head * D, *gk = (const E*)p.k + head * D, *gv = (const E*)p.v + head * D;
  auto q_off = [&](int row, int ring) { int f = min(tq + row / 16, tl); return (ring ? f % ring : f - p.qt0) * st + min(hq + row / 4 % 4, hl) * sh + min(wq + row % 4, wl) * sw; };
  #pragma unroll
  for (int k = 0; k < size<2>(tQsQ); ++k)
    #pragma unroll
    for (int m = 0; m < size<1>(tQsQ); ++m) { auto c = tQcQ(0, m, k); cp16(&tQsQ(0, m, k), gq + q_off(get<0>(c), p.Rq) + get<1>(c)); }
  auto load = [&](auto& dst, const E* base, int chunk) {
    #pragma unroll
    for (int m = 0; m < size<1>(dst); ++m) {
      unsigned e = tab[chunk * N + get<0>(tKcK(0, m, 0))]; long off = (long)((rt + (e >> 10 & 31)) % p.R) * st + (long)(rh + (e >> 5 & 31)) * sh + (long)(rw + (e & 31)) * sw;
      #pragma unroll
      for (int k = 0; k < size<2>(dst); ++k) cp16(&dst(0, m, k), base + off + get<1>(tKcK(0, m, k)));
    }
  };
  __syncthreads();
  cp_async_fence(); load(tKsK, gk, 0); cp_async_fence();
  cp_async_wait<1>(); __syncthreads();
  { Tensor view = stQ.retile_D(tSrQ); cute::copy(scQ, tSsQ, view); }
  clear(acc_o);
  Softmax<2 * size<1>(acc_o)> soft;
  #pragma unroll
  for (int i = 0; i < 2 * size<1>(acc_o); ++i) { soft.row_max(i) = -INFINITY; soft.row_sum(i) = 0; }
  Tensor acc_s = partition_fragment_C(mma, Shape<Int<M>, Int<N>>{});
  for (int n = 0; n < chunks; ++n) {
    const bool mine = n >= c0 && n < c1;
    cp_async_wait<0>(); __syncthreads();
    load(tVsV, gv, n); cp_async_fence();
    if (mine) {
      clear(acc_s);
      vb::gemm</*A_in_regs=*/true>(acc_s, tSrQ, tSrK, tSsQ, tSsK, mma, scQ, scK, stQ, stK);
      Tensor s = make_tensor(acc_s.data(), convert_layout_acc_rowcol(acc_s.layout()));
      #pragma unroll
      for (int c = 0; c < size<1>(s); ++c) {
        unsigned e = tab[n * N + c / 2 * 8 + lane % 4 * 2 + c % 2]; int kt = e >> 10 & 31; if (kt < ts || kt >= ts + p.kt) e = 0;
        #pragma unroll
        for (int m = 0; m < 2; ++m) if (!(e >> (16 + lane / 4 + 8 * m) & 1)) s(m, c) = -INFINITY;
      }
    }
    cp_async_wait<0>(); __syncthreads();
    if (n + 1 < chunks) { load(tKsK, gk, n + 1); cp_async_fence(); }
    if (mine) {
      soft.template softmax_rescale_o<false, true>(acc_s, acc_o, p.scale_log2);
      Tensor rP = vb::convert_type<E>(acc_s);
      Tensor tOrP = make_tensor(rP.data(), convert_layout_acc_Aregs<typename T::TiledMma>(rP.layout()));
      gemm_rs(acc_o, tOrP, tOrVt, tOsVt, mma, scV, stV);
    }
  }
  soft.template normalize_softmax_lse<>(acc_o, 1.f);
  Tensor rO = vb::convert_type<E>(acc_o);
  __syncthreads();
  Tensor sO = make_tensor(sQ.data(), typename T::SmemLayoutO{});
  auto scO = make_tiled_copy_C(typename T::SmemCopyAtomO{}, mma); auto stO = scO.get_thread_slice(tidx);
  Tensor a = stO.retile_S(rO);
  Tensor b = stO.partition_D(sO); cute::copy(scO, a, b);
  __syncthreads();
  Tensor tOsO = gthr.partition_S(sO); E* go = (E*)p.o + head * D;
  #pragma unroll
  for (int m = 0; m < size<1>(tOsO); ++m)
    #pragma unroll
    for (int k = 0; k < size<2>(tOsO); ++k) {
      auto c = tQcQ(0, m, k); int row = get<0>(c);
      if (tq + row / 16 <= tl && hq + row / 4 % 4 <= hl && wq + row % 4 <= wl) *(uint4*)(go + q_off(row, 0) + get<1>(c)) = *(uint4*)&tOsO(0, m, k);
    }
}

}  // namespace vb
// Queries of frames qt0 to qt1 of a [T, H, W] clip with NH heads of 64; windows kt x kh x kw up to 11.  k and v hold R frames (frame t at t % R), q holds Rq (0: qt0 to T).
extern "C" int vb_na(void* q, void* k, void* v, void* o, int T, int H, int W, int NH, int qt0, int qt1, int R, int kt, int kh, int kw, float scale, int Rq, void* stream) {
  if (max(kt, max(kh, kw)) > 11) return cudaErrorInvalidValue;
  using namespace vb; constexpr int BT = 4, N = 32; using X = Flash_fwd_kernel_traits<64, BT * 16, N, BT, true, false, cutlass::bfloat16_t>;
  const NaParams p{q, k, v, o, T, H, W, NH, qt0, qt1, R, min(kt, T), min(kh, H), min(kw, W), scale * (float)M_LOG2E, Rq};
  return launch("na", &na<X, BT>, p, dim3((W + 3) / 4 * ((H + 3) / 4), NH, (qt1 - qt0 + BT - 1) / BT), X::kNThreads, X::kSmemSize + (((BT + 10) * 196 + N - 1) / N) * N * 4, stream);
}
