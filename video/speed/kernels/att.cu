// Dense attention, bf16, head dim D, no mask. FlashAttention's running softmax, but a chunk that raises no row's maximum skips the
// rescale (its factor would be exactly 1). In a long sequence that is most chunks.
#define FLASH_NAMESPACE vb
#include "flash_fwd_kernel.h"
#include "launch.h"
namespace vb {
using namespace cute;
using E = cutlass::bfloat16_t;
struct Att { const E *q, *k, *v; E* o; int Sq, Sk, H; long qr, kr, vr, orr, hs; float scale_log2; };  // row strides, head stride (elements)
__device__ __forceinline__ void cp16(void* d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((unsigned)__cvta_generic_to_shared(d)), "l"(s)); }

template<class T, class Tile, class Id> __device__ __forceinline__ void load(Tile& d, Id& c, const E* g, long stride, int left) {
  #pragma unroll
  for (int m = 0; m < size<1>(d); ++m) { const E* r = g + min(get<0>(c(0, m, 0)), left - 1) * stride;
    #pragma unroll
    for (int k = 0; k < size<2>(d); ++k) cp16(&d(0, m, k), r + get<1>(c(0, m, k))); }
}
template<class T, int R> __global__ __maxnreg__(R) void att(__grid_constant__ const Att p) {
  constexpr int M = T::kBlockM, N = T::kBlockN, D = T::kHeadDim, W = T::kNWarps, RW = M / (16 * W); extern __shared__ char sm[];
  const int tidx = threadIdx.x, lane = tidx % 32, row0 = blockIdx.x * M, ql = p.Sq - row0; const long head = blockIdx.y * p.hs;
  Tensor sQ = make_tensor(make_smem_ptr((E*)sm), typename T::SmemLayoutQ{});
  Tensor sK = make_tensor(sQ.data() + size(sQ), typename T::SmemLayoutKV{});
  Tensor sV = make_tensor(sK.data() + size(sK), typename T::SmemLayoutKV{});
  Tensor sVt = make_tensor(sV.data(), typename T::SmemLayoutVtransposed{}); Tensor sVn = make_tensor(sV.data().get(), typename T::SmemLayoutVtransposedNoSwizzle{});
  typename T::GmemTiledCopyQKV gcp; auto gt = gcp.get_thread_slice(tidx);
  Tensor tQ = gt.partition_D(sQ); Tensor tK = gt.partition_D(sK); Tensor tV = gt.partition_D(sV);
  Tensor iQ = make_identity_tensor(make_shape(size<0>(sQ), size<1>(sQ))); Tensor iK = make_identity_tensor(make_shape(size<0>(sK), size<1>(sK)));
  Tensor cQ = gt.partition_S(iQ); Tensor cK = gt.partition_S(iK);
  typename T::TiledMma mma; auto thr = mma.get_thread_slice(tidx);
  Tensor rQ = thr.partition_fragment_A(sQ); Tensor rK = thr.partition_fragment_B(sK); Tensor rV = thr.partition_fragment_B(sVn);
  auto scQ = make_tiled_copy_A(typename T::SmemCopyAtom{}, mma); auto stQ = scQ.get_thread_slice(tidx); Tensor sqQ = stQ.partition_S(sQ);
  auto scK = make_tiled_copy_B(typename T::SmemCopyAtom{}, mma); auto stK = scK.get_thread_slice(tidx); Tensor sqK = stK.partition_S(sK);
  auto scV = make_tiled_copy_B(typename T::SmemCopyAtomTransposed{}, mma); auto stV = scV.get_thread_slice(tidx); Tensor sqV = stV.partition_S(sVt);
  load<T>(tQ, cQ, p.q + head + row0 * p.qr, p.qr, ql); cp_async_fence();
  // Where this thread's part of a key and value tile starts, settled once: a chunk later is N rows further on.
  constexpr int LR = decltype(size<1>(tK))::value; const E *kg = p.k + head, *vg = p.v + head; long kat[LR], vat[LR];
  #pragma unroll
  for (int m = 0; m < LR; ++m) { kat[m] = get<0>(cK(0, m, 0)) * p.kr; vat[m] = get<0>(cK(0, m, 0)) * p.vr; }
  auto fetch = [&](auto& tile, const E* g, const long* at, long stride, int left) {
    if (left < N) load<T>(tile, cK, g, stride, left);
    else
      #pragma unroll
      for (int m = 0; m < LR; ++m)
        #pragma unroll
        for (int k = 0; k < size<2>(tile); ++k) cp16(&tile(0, m, k), g + at[m] + get<1>(cK(0, m, k)));
    cp_async_fence(); };
  fetch(tK, kg, kat, p.kr, p.Sk);
  Tensor acc = partition_fragment_C(mma, Shape<Int<M>, Int<D>>{}); clear(acc);
  float ref[2 * RW], sum[2 * RW];
  #pragma unroll
  for (int i = 0; i < 2 * RW; ++i) { ref[i] = 0; sum[i] = 0; }
  Tensor a = make_tensor(acc.data(), convert_layout_acc_rowcol(acc.layout()));
  bool first = true;
  auto chunk = [&](auto part, int left) {  // part: whether the tile holds fewer than N keys
    Tensor accs = partition_fragment_C(mma, Shape<Int<M>, Int<N>>{}); clear(accs);
    cp_async_wait<0>(); __syncthreads(); fetch(tV, vg, vat, p.vr, left); vg += N * p.vr; kg += N * p.kr;
    vb::gemm</*A_in_regs=*/false>(accs, rQ, rK, sqQ, sqK, mma, scQ, scK, stQ, stK);
    cp_async_wait<0>(); __syncthreads(); if (left > N) fetch(tK, kg, kat, p.kr, left - N);
    Tensor s = make_tensor(accs.data(), convert_layout_acc_rowcol(accs.layout()));
    if constexpr (decltype(part)::value) {
      #pragma unroll
      for (int c = 0; c < size<1>(s); ++c) if (c / 2 * 8 + lane % 4 * 2 + c % 2 >= left)
        #pragma unroll
        for (int m = 0; m < size<0>(s); ++m) s(m, c) = -INFINITY;
    }
    // Exponents against the maximum so far.  All of them negative, by their sign bits, means that no row's maximum rises: then nothing is rescaled.
    unsigned below = first ? 0u : 0x80000000u;
    #pragma unroll
    for (int m = 0; m < 2 * RW; ++m)
      #pragma unroll
      for (int c = 0; c < size<1>(s); ++c) { s(m, c) = s(m, c) * p.scale_log2 - ref[m]; below &= __float_as_uint(s(m, c)); }
    if (__any_sync(0xffffffffu, !below)) {
      MaxOp<float> op;
      #pragma unroll
      for (int m = 0; m < 2 * RW; ++m) { float up = s(m, 0);
        #pragma unroll
        for (int c = 1; c < size<1>(s); ++c) up = fmaxf(up, s(m, c));
        up = Allreduce<4>::run(up, op); if (!first) up = fmaxf(up, 0.f);
        const float f = exp2f(-up); ref[m] += up; sum[m] *= f;
        #pragma unroll
        for (int c = 0; c < size<1>(a); ++c) a(m, c) *= f;
        #pragma unroll
        for (int c = 0; c < size<1>(s); ++c) s(m, c) -= up; }
      first = false;
    }
    #pragma unroll
    for (int m = 0; m < 2 * RW; ++m)
      #pragma unroll
      for (int c = 0; c < size<1>(s); ++c) { s(m, c) = exp2f(s(m, c)); sum[m] += s(m, c); }
    Tensor rP = vb::convert_type<E>(accs);
    Tensor tP = make_tensor(rP.data(), convert_layout_acc_Aregs<typename T::TiledMma>(rP.layout()));
    gemm_rs(acc, tP, rV, sqV, mma, scV, stV);
  };
  int left = p.Sk;
  for (; left >= N; left -= N) chunk(false_type{}, left);
  if (left > 0) chunk(true_type{}, left);
  SumOp<float> op;
  #pragma unroll
  for (int m = 0; m < 2 * RW; ++m) { float f = 1.f / Allreduce<4>::run(sum[m], op);
    #pragma unroll
    for (int c = 0; c < size<1>(a); ++c) a(m, c) *= f; }
  Tensor rO = vb::convert_type<E>(acc); __syncthreads();
  Tensor sO = make_tensor(sQ.data(), typename T::SmemLayoutO{});
  auto scO = make_tiled_copy_C(typename T::SmemCopyAtomO{}, mma); auto stO = scO.get_thread_slice(tidx); Tensor x = stO.retile_S(rO); Tensor y = stO.partition_D(sO); cute::copy(scO, x, y);
  __syncthreads(); Tensor z = gt.partition_S(sO); E* go = p.o + head + row0 * p.orr;
  #pragma unroll
  for (int m = 0; m < size<1>(z); ++m) { int r = get<0>(cQ(0, m, 0));
    if (r < ql)
      #pragma unroll
      for (int k = 0; k < size<2>(z); ++k) *(uint4*)(go + r * p.orr + get<1>(cQ(0, m, k))) = *(uint4*)&z(0, m, k); }
}
}  // namespace vb
extern "C" int vb_att(const vb::Att* p, void* stream) {
  using namespace vb; using T = Flash_fwd_kernel_traits<128, 128, 32, 4, false, false, vb::E>;
  return launch("att", &att<T, 255>, *p, dim3((p->Sq + 127) / 128, p->H), T::kNThreads, T::kSmemSize, stream);
}
