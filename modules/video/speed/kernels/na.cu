// 3D neighbourhood attention, NATTEN semantics (window of exactly kt x kh x kw, shifted inward at the edges), bf16, head dim 64.
// Queries are taken in blocks of BT x 4 x 4 that share one set of keys; warp a holds the 16 queries of frame a and skips key chunks
// outside its window. The softmax runs as in att.cu: the products start from the negative of the maximum so far. Q may be a slab of frames [qt0, qt1) of a clip of T frames, K/V a ring of R frames (frame f lives at f % R).
#define FLASH_NAMESPACE vb
#include "flash_fwd_kernel.h"
#include "launch.h"
#include "tile.h"
namespace vb {
using namespace cute;
struct NaParams { void *q, *k, *v, *o; int T, H, W, NH, qt0, qt1, R, kt, kh, kw; float scale_log2; int Rq, wide; };  // Rq > 0: Q is a ring too; wide: elements from token to token in Q, K and V
__host__ __device__ __forceinline__ int first(int i, int n, int k) { int s = i - k / 2; s = s < 0 ? 0 : s; return s > n - k ? n - k : s; }

template<class T, int BT, bool SCALED> __global__ __maxnreg__(168) void na(__grid_constant__ const NaParams p) {
  using E = typename T::Element; constexpr int BH = 4, BW = 4, STRIP = 16 /* blocks */, M = BT * 16, N = T::kBlockN, D = 64; static_assert(T::kNWarps == BT && T::kBlockM == M);
  extern __shared__ char smem_[]; const int tidx = threadIdx.x, warp = tidx / 32, lane = tidx % 32;
  // Blocks that run at the same time should want the same keys: those of one place for all times come together, and places in strips down the plane.
  const int nwb = (p.W + BW - 1) / BW, nhb = (p.H + BH - 1) / BH, ntb = (p.qt1 - p.qt0 + BT - 1) / BT, spot = blockIdx.x / ntb, strip = spot / (STRIP * nhb), at_strip = spot - strip * STRIP * nhb;
  const int across = min(STRIP, nwb - strip * STRIP), wq = (strip * STRIP + at_strip % across) * BW, hq = at_strip / across * BH, tq = p.qt0 + blockIdx.x % ntb * BT, head = blockIdx.y;
  const int tl = min(tq + BT, p.qt1) - 1, hl = min(hq + BH, p.H) - 1, wl = min(wq + BW, p.W) - 1;  // last real query of the block
  const int rt = first(tq, p.T, p.kt), rh = first(hq, p.H, p.kh), rw = first(wq, p.W, p.kw);
  const int nt = first(tl, p.T, p.kt) + p.kt - rt, nh = first(hl, p.H, p.kh) + p.kh - rh, nw = first(wl, p.W, p.kw) + p.kw - rw;
  const int plane = nh * nw, total = nt * plane, chunks = (total + N - 1) / N;
  const long sw = p.wide, sh = sw * p.W, st = sh * p.H;

  Tensor sQ = make_tensor(make_smem_ptr(reinterpret_cast<E*>(smem_)), typename T::SmemLayoutQ{});
  Tensor sK = make_tensor(make_smem_ptr(reinterpret_cast<E*>(smem_ + max(M * D * 2, chunks * (N * 4 + 64)))), typename T::SmemLayoutKV{});  // behind the tables, which take the queries' place
  Tensor sV = make_tensor(sK.data() + size(sK), typename T::SmemLayoutKV{});
  Tensor sVt = make_tensor(sV.data(), typename T::SmemLayoutVtransposed{});
  Tensor sVtN = make_tensor(sV.data().get(), typename T::SmemLayoutVtransposedNoSwizzle{});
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
  auto place = [&](int row, int ring) { const int f = min(tq + row / 16, tl); return ((long)(ring ? f % ring : f - p.qt0) * p.H + min(hq + row / 4 % 4, hl)) * p.W + min(wq + row % 4, wl); };
  #pragma unroll
  for (int k = 0; k < size<2>(tQsQ); ++k)
    #pragma unroll
    for (int m = 0; m < size<1>(tQsQ); ++m) { auto c = tQcQ(0, m, k); cp16(&tQsQ(0, m, k), gq + place(get<0>(c), p.Rq) * sw + get<1>(c)); }
  // The frames' share of the masks: keys before this warp's first frame, and from its last one on.
  unsigned low = 0, high = 0;
  #pragma unroll
  for (int c = 0; c < N / 4; ++c) { const int j = c / 2 * 8 + lane % 4 * 2 + c % 2; if (c0 * N + j >= ts * plane) low |= 0x101u << c; if ((c1 - 1) * N + j < (ts + p.kt) * plane) high |= 0x101u << c; }
  cp_async_fence(); cp_async_wait<0>(); __syncthreads();
  { Tensor view = stQ.retile_D(tSrQ); cute::copy(scQ, tSsQ, view); }
  __syncthreads();
  // Settled once per block.  tab: first the masks of one frame's keys, then where key j of the region starts, in 16 bytes.  seen[chunk][lane]: which of the
  // lane's 2 x 8 scores of a chunk lie in the windows of their queries, as far as rows and columns go; the frames only cut a warp's first and last chunk.
  unsigned* tab = (unsigned*)smem_; unsigned short* seen = (unsigned short*)(tab + chunks * N);
  for (int j = tidx; j < plane; j += T::kNThreads) { const int kh = j / nw, kw = j - kh * nw; unsigned hm = 0, wm = 0;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      int s = first(min(hq + b, hl), p.H, p.kh) - rh; if (kh >= s && kh < s + p.kh) hm |= 0xfu << (4 * b);
      s = first(min(wq + b, wl), p.W, p.kw) - rw; if (kw >= s && kw < s + p.kw) wm |= 0x1111u << b; }
    tab[j] = hm & wm; }
  __syncthreads();
  for (int i = tidx; i < chunks * 32; i += T::kNThreads) { const int l = i % 32; unsigned bits = 0;
    #pragma unroll
    for (int c = 0; c < N / 4; ++c) { const int j = i / 32 * N + c / 2 * 8 + l % 4 * 2 + c % 2; const unsigned e = j < total ? tab[j % plane] : 0; bits |= (e >> (l / 4) & 1) << c | (e >> (l / 4 + 8) & 1) << (8 + c); }
    seen[i] = bits; }
  __syncthreads();
  for (int j = tidx; j < chunks * N; j += T::kNThreads) { const int i = min(j, total - 1), kt = i / plane, r = i - kt * plane, kh = r / nw, kw = r - kh * nw;
    tab[j] = (unsigned)(((long)((rt + kt) % p.R) * st + (long)(rh + kh) * sh + (long)(rw + kw) * sw) / 8); }
  int at[2]; static_assert(decltype(size<1>(tKsK))::value == 2 && decltype(size<2>(tKsK))::value == 1);
  auto find = [&](int chunk) { at[0] = tab[chunk * N + get<0>(tKcK(0, 0, 0))]; at[1] = tab[chunk * N + get<0>(tKcK(0, 1, 0))]; };
  // Keys and values of the next chunk arrive in one half of the buffer while the other half is in use.
  constexpr int SLOT = 2 * N * D; E *const dk0 = &tKsK(0, 0, 0), *const dk1 = &tKsK(0, 1, 0), *const dv0 = &tVsV(0, 0, 0), *const dv1 = &tVsV(0, 1, 0); const int col0 = get<1>(tKcK(0, 0, 0)), col1 = get<1>(tKcK(0, 1, 0));
  auto fetch = [&](int chunk) { find(chunk); const int to = chunk % 2 * SLOT; const long a0 = (long)(unsigned)at[0] * 8 + col0, a1 = (long)(unsigned)at[1] * 8 + col1;
    cp16(dk0 + to, gk + a0); cp16(dk1 + to, gk + a1); cp16(dv0 + to, gv + a0); cp16(dv1 + to, gv + a1); cp_async_fence(); };
  __syncthreads(); fetch(0);
  clear(acc_o); Tensor a = make_tensor(acc_o.data(), convert_layout_acc_rowcol(acc_o.layout()));
  float ref[2] = {0, 0}, sum[2] = {0, 0}; bool some[2] = {false, false};  // a row's maximum so far in the unit of q k, the sum of its weights, whether it has met a key
  constexpr int STEPS = D / 16; MaxOp<float> larger; SumOp<float> plus;
  for (int n = 0; n < chunks; ++n) {
    cp_async_wait<0>(); __syncthreads(); if (n + 1 < chunks) fetch(n + 1);  // this chunk is here, and no warp reads the one before any more
    if (n < c0 || n >= c1) continue;
    const int from = n % 2 * SLOT; Tensor acc_s = partition_fragment_C(mma, Shape<Int<M>, Int<N>>{}); Tensor s = make_tensor(acc_s.data(), convert_layout_acc_rowcol(acc_s.layout()));
    { Tensor k = stK.retile_D(tSrK);
      #pragma unroll
      for (int i = 0; i < STEPS; ++i) { Tensor there = make_tensor(tSsK.data() + from, tSsK.layout()); cute::copy(scK, there(_, _, i), k(_, _, i));
        if (i) cute::gemm(mma, tSrQ(_, _, i), tSrK(_, _, i), acc_s);
        else
          #pragma unroll
          for (int c = 0; c < N / 8; ++c) { const unsigned a4[4] = {pair(tSrQ, 0, 0), pair(tSrQ, 2, 0), pair(tSrQ, 4, 0), pair(tSrQ, 6, 0)}, b2[2] = {pair(tSrK, 0, c), pair(tSrK, 2, c)}; float d[4]; vb::mma(d, a4, b2, -ref[0], -ref[1]);
            #pragma unroll
            for (int x = 0; x < 4; ++x) acc_s(x, 0, c) = d[x]; } } }
    unsigned bits = seen[n * 32 + lane], below = n < c0 + 4 ? 0u : 0x80000000u; if (n == c0) bits &= low; if (n == c1 - 1) bits &= high;
    #pragma unroll
    for (int m = 0; m < 2; ++m)
      #pragma unroll
      for (int c = 0; c < N / 4; ++c) { if (!(bits >> (8 * m + c) & 1)) s(m, c) = -INFINITY; below &= __float_as_uint(s(m, c)); }
    if (__any_sync(0xffffffffu, !below)) {  // a maximum rises, or a row may meet its first keys: bring what was gathered to the new scale
      #pragma unroll
      for (int m = 0; m < 2; ++m) { float up = s(m, 0);
        #pragma unroll
        for (int c = 1; c < N / 4; ++c) up = fmaxf(up, s(m, c));
        up = Allreduce<4>::run(up, larger); const bool any = up > -INFINITY; if (some[m] || !any) up = fmaxf(up, 0.f); some[m] |= any;
        const float f = fminf(exp2f(SCALED ? -up * p.scale_log2 : -up), 1.f);  // a first maximum may be far below 0, but then there is nothing to scale
        ref[m] += up; sum[m] *= f;
        #pragma unroll
        for (int c = 0; c < D / 4; ++c) a(m, c) *= f;
        #pragma unroll
        for (int c = 0; c < N / 4; ++c) s(m, c) -= up; } }
    #pragma unroll
    for (int m = 0; m < 2; ++m)
      #pragma unroll
      for (int c = 0; c < N / 4; ++c) { s(m, c) = exp2f(SCALED ? s(m, c) * p.scale_log2 : s(m, c)); sum[m] += s(m, c); }
    Tensor rP = vb::convert_type<E>(acc_s);
    Tensor tOrP = make_tensor(rP.data(), convert_layout_acc_Aregs<typename T::TiledMma>(rP.layout()));
    Tensor there = make_tensor(tOsVt.data() + from, tOsVt.layout()); gemm_rs(acc_o, tOrP, tOrVt, there, mma, scV, stV);
  }
  #pragma unroll
  for (int m = 0; m < 2; ++m) { const float f = 1.f / Allreduce<4>::run(sum[m], plus);
    #pragma unroll
    for (int c = 0; c < D / 4; ++c) a(m, c) *= f; }
  Tensor rO = vb::convert_type<E>(acc_o);
  __syncthreads();
  Tensor sO = make_tensor(sQ.data(), typename T::SmemLayoutO{});
  auto scO = make_tiled_copy_C(typename T::SmemCopyAtomO{}, mma); auto stO = scO.get_thread_slice(tidx);
  { Tensor from = stO.retile_S(rO); Tensor to = stO.partition_D(sO); cute::copy(scO, from, to); }
  __syncthreads();
  Tensor tOsO = gthr.partition_S(sO); E* go = (E*)p.o + head * D;
  #pragma unroll
  for (int m = 0; m < size<1>(tOsO); ++m)
    #pragma unroll
    for (int k = 0; k < size<2>(tOsO); ++k) {
      auto c = tQcQ(0, m, k); int row = get<0>(c);
      if (tq + row / 16 <= tl && hq + row / 4 % 4 <= hl && wq + row % 4 <= wl) *(uint4*)(go + place(row, 0) * p.NH * D + get<1>(c)) = *(uint4*)&tOsO(0, m, k);
    }
}

}  // namespace vb
// Queries of frames qt0 to qt1 of a [T, H, W] clip with NH heads of 64; windows kt x kh x kw up to 11.  k and v hold R frames (frame t at t % R), q holds Rq (0: qt0 to T).  wide: elements from one token to the next in q, k and v (0: NH * 64).
extern "C" int vb_na(void* q, void* k, void* v, void* o, int T, int H, int W, int NH, int qt0, int qt1, int R, int kt, int kh, int kw, float scale_log2, int Rq, int wide, void* stream) {
  if (max(kt, max(kh, kw)) > 11) return cudaErrorInvalidValue;
  using namespace vb; constexpr int BT = 4, N = 32; using X = Flash_fwd_kernel_traits<64, BT * 16, N, BT, true, false, cutlass::bfloat16_t>;
  const NaParams p{q, k, v, o, T, H, W, NH, qt0, qt1, R, min(kt, T), min(kh, H), min(kw, W), scale_log2, Rq, wide ? wide : NH * 64};
  const int chunks = ((p.kt + BT - 1) * (p.kh + 3) * (p.kw + 3) + N - 1) / N, tables = max(BT * 16 * 128, chunks * (N * 4 + 64));
  return launch("na", scale_log2 == 1.f ? &na<X, BT, false> : &na<X, BT, true>, p, dim3((W + 3) / 4 * ((H + 3) / 4) * ((qt1 - qt0 + BT - 1) / BT), NH), X::kNThreads, tables + 4 * N * 128, stream);
}
