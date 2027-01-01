// Dense attention, no mask: bf16 with heads of 128, or, where lists of rows are given (LIST), fp16 with heads of 64.  FlashAttention's running softmax with these differences.  A chunk that raises no row's maximum skips the
// rescale (its factor would be exactly 1); in a long sequence that is most chunks.  The maximum so far is subtracted by the matrix products themselves,
// which start from its negative instead of zero: the weights are 2^score, so where the caller has put the scale and log2(e) into the queries, nothing is
// left to compute between a product and its exponential.  And for long sequences (RING) one tile of 256 queries has a processor to itself, with the next
// chunk of keys and values arriving in one half of a ring while the other half is in use, so that its eight warps have to meet only once per chunk, and
// meet through a Pace instead of a barrier.  Short sequences are faster with two tiles of 128 queries, for which a ring would not leave room.
#define FLASH_NAMESPACE vb
#include "flash_fwd_kernel.h"
#include "launch.h"
#include "rope.h"
#include "tile.h"
namespace vb {
using namespace cute;
struct Att { const void *q, *k, *v; void* o; int Sq, Sk, H; long qr, kr, vr, orr, hs; float scale_log2; const float* sums; Turn turn; const int* rows; int tiles; long ho; const int *asks, *whose; };  // row strides, head stride (elements)
// rows [tiles, Sk], if any: the rows of k and v that each tile looks at.  asks [Sq], whose [Sq / M]: the rows of q, in groups of M for one tile each, and that tile; without them every tile asks for all of its rows.
// sums [Sq, 32], if any: the queries are as the matrix product left them, with the sums of the squares of 128 columns each, and are normalised and turned here.

template<class T, class E, bool RING, bool SCALED, bool LIST> __global__ __maxnreg__(255) void att(__grid_constant__ const Att p) {
  const E *p_q = (const E*)p.q, *p_k = (const E*)p.k, *p_v = (const E*)p.v;
  constexpr int M = T::kBlockM, N = T::kBlockN, D = T::kHeadDim, W = T::kNWarps, RW = M / (16 * W), SLOT = N * D * 2; extern __shared__ char sm[];
  const int tidx = threadIdx.x, lane = tidx % 32, each = (p.Sq + M - 1) / M, tile = !LIST ? 0 : p.asks ? p.whose[blockIdx.x] : blockIdx.x / each, row0 = (LIST && !p.asks ? blockIdx.x % each : blockIdx.x) * M, ql = p.Sq - row0; const long head = blockIdx.y * p.hs;
  int* list = (int*)(sm + T::kSmemQSize + (RING ? 2 : 1) * 2 * SLOT + 16);  // where this tile's rows lie in q, k and v
  if constexpr (LIST) { for (int i = tidx; i < p.Sk; i += 32 * W) list[i] = p.rows[tile * p.Sk + i]; __syncthreads(); }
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
  if (p.sums) { constexpr int JOBS = D / 16, EACH = M * JOBS / (32 * W);  // 8 pairs of a row each.  All reading comes first: one memory latency for a block, not one per job.
    const int j = tidx % JOBS * 8, a = blockIdx.y * D + j; uint4 X[EACH], Y[EACH]; float sum[EACH]; Angles angles[EACH];
    #pragma unroll
    for (int i = 0; i < EACH; ++i) { const long row = row0 + min(tidx / JOBS + i * 32 * W / JOBS, ql - 1); const E* x = p_q + head + row * p.qr + j; X[i] = *(const uint4*)x; Y[i] = *(const uint4*)(x + D / 2);
      const float4 s = *(const float4*)(p.sums + row * 4 * JOBS + j / 2); sum[i] = (s.x + s.y) + (s.z + s.w); angles[i].read(p.turn, row, blockIdx.y * (D / 2) + j); }
    #pragma unroll
    for (int i = 0; i < EACH; ++i) { float l[8], r[8];
      #pragma unroll
      for (int d = JOBS / 2; d; d >>= 1) sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], d);
      #pragma unroll
      for (int e = 0; e < 8; ++e) { l[e] = float(((const E*)&X[i])[e]); r[e] = float(((const E*)&Y[i])[e]); }
      const int m = tidx / JOBS + i * 32 * W / JOBS; uint4 A, B; turn8(A, B, l, r, p.turn, angles[i], a, D / 2, rsqrtf(sum[i] / p.turn.K + p.turn.eps) * p.turn.gain); *(uint4*)&sQ(m, j) = A; *(uint4*)&sQ(m, j + D / 2) = B; }
  } else
  #pragma unroll
  for (int m = 0; m < size<1>(tQ); ++m) { const int at = row0 + min(get<0>(cQ(0, m, 0)), ql - 1); const E* r = p_q + head + (!LIST ? at : p.asks ? p.asks[at] : list[at]) * p.qr;
    #pragma unroll
    for (int k = 0; k < size<2>(tQ); ++k) cp16(&tQ(0, m, k), r + get<1>(cQ(0, m, k))); }
  cp_async_fence();
  // A thread's part of the keys or of the values, chunk after chunk.  Its addresses are settled once: a chunk later is N rows further on.
  constexpr int LR = decltype(size<1>(tK))::value;
  struct Source { const E* at[LR]; long stride; int row[LR]; }; Source keys{{}, p.kr}, values{{}, p.vr};  // LIST: at = the head's first value
  #pragma unroll
  for (int m = 0; m < LR; ++m) { const int r = keys.row[m] = values.row[m] = get<0>(cK(0, m, 0)); keys.at[m] = p_k + head + (LIST ? 0 : r * p.kr); values.at[m] = p_v + head + (LIST ? 0 : r * p.vr); }
  auto fetch = [&](auto& tile, Source& s, int slot, int left) {  // of the last chunk, rows that do not exist are read as copies of the last one
    #pragma unroll
    for (int m = 0; m < LR; ++m) { const E* r = LIST ? s.at[m] + list[p.Sk - left + min(s.row[m], left - 1)] * s.stride : left < N ? s.at[m] - max(s.row[m] - (left - 1), 0) * s.stride : s.at[m];
      #pragma unroll
      for (int k = 0; k < size<2>(tile); ++k) cp16((char*)&tile(0, m, k) + slot * 2 * SLOT, r + get<1>(cK(0, m, k)));
      if (!LIST) s.at[m] += N * s.stride; } };
  auto in_slot = [&](auto& t, int slot) { return make_tensor(t.data() + slot * SLOT, t.layout()); };  // in elements: a slot is a tile of keys and one of values
  Tensor acc = partition_fragment_C(mma, Shape<Int<M>, Int<D>>{}); clear(acc); Tensor a = make_tensor(acc.data(), convert_layout_acc_rowcol(acc.layout()));
  float ref[2 * RW], sum[2 * RW];  // the maxima so far, in the unit of q k, and the sums of the weights
  #pragma unroll
  for (int i = 0; i < 2 * RW; ++i) ref[i] = sum[i] = 0;
  Pace<W> pace(sm + T::kSmemQSize + (RING ? 2 : 1) * 2 * SLOT); if (RING) pace.start(); bool first = true;
  fetch(tK, keys, 0, p.Sk); if (RING) fetch(tV, values, 0, p.Sk); cp_async_fence(); cp_async_wait<0>(); if (RING) pace.tell();
  auto chunk = [&](auto part, int slot, int left) {  // part: whether the tile holds fewer than N keys
    Tensor accs = partition_fragment_C(mma, Shape<Int<M>, Int<N>>{}); Tensor s = make_tensor(accs.data(), convert_layout_acc_rowcol(accs.layout()));
    // This chunk's keys are here (RING: and its values), and nobody reads any more what is overwritten now.
    if constexpr (RING) { pace.wait(); if (left > N) { fetch(tK, keys, 1 - slot, left - N); fetch(tV, values, 1 - slot, left - N); } }
    else { cp_async_wait<0>(); __syncthreads(); fetch(tV, values, 0, left); }
    cp_async_fence();
    { Tensor q = stQ.retile_D(rQ); Tensor k = stK.retile_D(rK); Tensor mK = in_slot(sqK, slot); constexpr int STEPS = D / 16;
      cute::copy(scQ, sqQ(_, _, _0{}), q(_, _, _0{})); cute::copy(scK, mK(_, _, _0{}), k(_, _, _0{}));
      #pragma unroll
      for (int i = 0; i < STEPS; ++i) {
        if (i + 1 < STEPS) { cute::copy(scQ, sqQ(_, _, i + 1), q(_, _, (i + 1) % 2)); cute::copy(scK, mK(_, _, i + 1), k(_, _, (i + 1) % 2)); }
        if (i) cute::gemm(mma, rQ(_, _, i % 2), rK(_, _, i % 2), accs);
        else
          #pragma unroll
          for (int n = 0; n < N / 8; ++n)
            #pragma unroll
            for (int m = 0; m < RW; ++m) { const unsigned a4[4] = {pair(rQ, 0, m), pair(rQ, 2, m), pair(rQ, 4, m), pair(rQ, 6, m)}, b2[2] = {pair(rK, 0, n), pair(rK, 2, n)}; float d[4];
              vb::mma<std::is_same_v<E, cutlass::half_t>>(d, a4, b2, -ref[2 * m], -ref[2 * m + 1]);
              #pragma unroll
              for (int x = 0; x < 4; ++x) accs(x, m, n) = d[x]; } } }
    if constexpr (!RING) { cp_async_wait<0>(); __syncthreads(); if (left > N) fetch(tK, keys, 0, left - N); cp_async_fence(); }
    if constexpr (decltype(part)::value) {
      #pragma unroll
      for (int c = 0; c < N / 4; ++c) if (c / 2 * 8 + lane % 4 * 2 + c % 2 >= left)
        #pragma unroll
        for (int m = 0; m < 2 * RW; ++m) s(m, c) = -INFINITY;
    }
    // Scores against the maximum so far.  All of them negative, by their sign bits, means that no row's maximum rises: then nothing is rescaled.
    unsigned below = first ? 0u : 0x80000000u;
    #pragma unroll
    for (int m = 0; m < 2 * RW; ++m)
      #pragma unroll
      for (int c = 0; c < N / 4; ++c) below &= __float_as_uint(s(m, c));
    if (__any_sync(0xffffffffu, !below)) { MaxOp<float> op;
      #pragma unroll
      for (int m = 0; m < 2 * RW; ++m) { float up = s(m, 0);
        #pragma unroll
        for (int c = 1; c < N / 4; ++c) up = fmaxf(up, s(m, c));
        up = Allreduce<4>::run(up, op); if (!first) up = fmaxf(up, 0.f);
        const float f = fminf(exp2f(SCALED ? -up * p.scale_log2 : -up), 1.f);  // a first maximum may be far below 0, but then there is nothing to scale
        ref[m] += up; sum[m] *= f;
        #pragma unroll
        for (int c = 0; c < D / 4; ++c) a(m, c) *= f;
        #pragma unroll
        for (int c = 0; c < N / 4; ++c) s(m, c) -= up; }
      first = false;
    }
    #pragma unroll
    for (int m = 0; m < 2 * RW; ++m)
      #pragma unroll
      for (int c = 0; c < N / 4; ++c) { s(m, c) = exp2f(SCALED ? s(m, c) * p.scale_log2 : s(m, c)); sum[m] += s(m, c); }
    Tensor rP = vb::convert_type<E>(accs); Tensor tP = make_tensor(rP.data(), convert_layout_acc_Aregs<typename T::TiledMma>(rP.layout()));
    { Tensor v = stV.retile_D(rV); Tensor mV = in_slot(sqV, slot); constexpr int STEPS = decltype(size<2>(rV))::value; cute::copy(scV, mV(_, _, _0{}), v(_, _, _0{}));
      #pragma unroll
      for (int i = 0; i < STEPS; ++i) {
        if (i + 1 < STEPS) cute::copy(scV, mV(_, _, i + 1), v(_, _, i + 1));
        if (RING && i + 1 == STEPS) { cp_async_wait<0>(); pace.tell(); }  // done with this slot, and this warp's part of the next one is here
        cute::gemm(mma, tP(_, _, i), rV(_, _, i), acc); } }
  };
  int left = p.Sk, slot = 0;
  for (; left >= N; left -= N) { chunk(false_type{}, slot, left); if (RING) slot = 1 - slot; }
  if (left > 0) chunk(true_type{}, slot, left);
  SumOp<float> op;
  #pragma unroll
  for (int m = 0; m < 2 * RW; ++m) { const float f = 1.f / Allreduce<4>::run(sum[m], op);
    #pragma unroll
    for (int c = 0; c < D / 4; ++c) a(m, c) *= f; }
  Tensor rO = vb::convert_type<E>(acc); __syncthreads();
  Tensor sO = make_tensor(sQ.data(), typename T::SmemLayoutO{});
  auto scO = make_tiled_copy_C(typename T::SmemCopyAtomO{}, mma); auto stO = scO.get_thread_slice(tidx); Tensor x = stO.retile_S(rO); Tensor y = stO.partition_D(sO); cute::copy(scO, x, y);
  __syncthreads(); Tensor z = gt.partition_S(sO); E* go = (E*)p.o + blockIdx.y * p.ho + ((LIST && !p.asks ? tile * (long)p.Sq : 0) + row0) * p.orr;
  #pragma unroll
  for (int m = 0; m < size<1>(z); ++m) { int r = get<0>(cQ(0, m, 0));
    if (r < ql)
      #pragma unroll
      for (int k = 0; k < size<2>(z); ++k) *(uint4*)(go + r * p.orr + get<1>(cQ(0, m, k))) = *(uint4*)&z(0, m, k); }
}
template<class E, int D, int M, int N, int W, bool RING, bool LIST> int start(const Att& p, void* stream) {
  using T = Flash_fwd_kernel_traits<D, M, N, W, false, false, E>;
  return launch("att", p.scale_log2 == 1.f ? &att<T, E, RING, false, LIST> : &att<T, E, RING, true, LIST>, p, dim3((p.Sq + M - 1) / M * (LIST && !p.asks ? p.tiles : 1), p.H), T::kNThreads, T::kSmemQSize + (RING ? 2 : 1) * T::kSmemKVSize + 16 + (LIST ? 4 * p.Sk : 0), stream);
}
}  // namespace vb
extern "C" int vb_att(const vb::Att* p, void* stream) { using BF = cutlass::bfloat16_t;
  if (p->rows) return p->sums ? cudaErrorInvalidValue : vb::start<cutlass::half_t, 64, 128, 32, 4, false, true>(*p, stream);
  if (p->sums && p->turn.K != 4096) return cudaErrorInvalidValue; return p->Sk >= 4096 ? vb::start<BF, 128, 256, 32, 8, true, false>(*p, stream) : vb::start<BF, 128, 128, 32, 4, false, false>(*p, stream); }
