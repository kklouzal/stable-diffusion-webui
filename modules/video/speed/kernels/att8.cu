// Attention on int8 queries, keys and values, dense or sparse, head dim 128, no mask, for long sequences.  The chip multiplies int8 at twice the rate of bf16 and with less energy, and
// energy is what limits these kernels.  The rounding has a scale per query and one for 64 keys or values of a head.
#include "launch.h"
#include "packed.h"
#include "tile.h"
#include <cuda_fp16.h>
#include <type_traits>
#include <utility>
namespace vb {
// Scores and sums are int32 and never converted: an accumulator that starts from the bits of 1.5 * 2^23 is, read as a float, BIAS + sum.
constexpr int MAGIC = 0x4B400000; constexpr float BIAS = 12582912.f;
#define PRODUCT(types) "mma.sync.aligned.m16n8k32.row.col.s32." types ".s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
#define TILE_IN "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])
__device__ __forceinline__ void scores0(int* d, const unsigned* a, const unsigned* b) { asm volatile(PRODUCT("s8.s8") "{%10,%10,%10,%10};\n" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : TILE_IN, "r"(MAGIC)); }
__device__ __forceinline__ void scores(int* d, const unsigned* a, const unsigned* b) { asm volatile(PRODUCT("s8.s8") "{%0,%1,%2,%3};\n" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : TILE_IN); }
__device__ __forceinline__ void values0(int* d, const unsigned* a, const unsigned* b) { asm volatile(PRODUCT("u8.s8") "{%10,%10,%10,%10};\n" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : TILE_IN, "r"(MAGIC)); }
__device__ __forceinline__ void values(int* d, const unsigned* a, const unsigned* b) { asm volatile(PRODUCT("u8.s8") "{%0,%1,%2,%3};\n" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : TILE_IN); }
__device__ __forceinline__ void ld4(unsigned* r, unsigned at) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at)); }
__device__ __forceinline__ void ld4t(unsigned* r, unsigned at) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at)); }
__device__ __forceinline__ float2 ld2(unsigned at) { float2 x; asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(x.x), "=f"(x.y) : "r"(at)); return x; }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ unsigned swizzled(unsigned block, unsigned row) { return (block ^ (row & 7)) * 16; }  // the same place 32 columns on: address ^ 32

// tile.h's Pace, for warps that may be two steps apart: a counter each, which the lanes of a waiting warp read together.
template<int W> struct Steps { unsigned at, mine; int lane; unsigned told = 0, due = 0;
  __device__ __forceinline__ Steps(unsigned at) : at(at + threadIdx.x % 32 % W * 4), mine(at + threadIdx.x / 32 * 4), lane(threadIdx.x % 32) {}
  __device__ __forceinline__ void start() { if (threadIdx.x < W) asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(at) : "memory"); __syncthreads(); }
  __device__ __forceinline__ void tell() { ++told; __syncwarp(); if (lane == 0) asm volatile("st.release.cta.shared.u32 [%0], %1;\n" :: "r"(mine), "r"(told) : "memory"); }
  __device__ __forceinline__ void wait() { ++due; unsigned seen; do asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(seen) : "r"(at) : "memory"); while (!__all_sync(0xffffffffu, seen >= due)); }
};

// in.q, in.sq and o [Sq, H, 128] from the first query that is asked for; hs: from head to head in in.sq.
// Sparse: a tile looks at `near` chunks, listed in ascending order in list [H, tiles, near], the last one always among them, and sees each of the others as one mean key and value that
// counts 64 times.  mean holds those of all chunks like any other keys and values, 64 to one of `far` chunks; which of them count is a bit in open [H, tiles, far].
struct Att8 { Packed in; __half* o; int Sq, Sk, H; long hs; Packed mean; const unsigned short* list; const unsigned long long* open; int near, far; };
// 12 warps with 16 queries each share a tile; a ring of four slots holds chunks of keys and values.  A warp may be a chunk ahead of the slowest one: it reads chunk c while c + 1 is
// there or on its way, and c + 2 is written over c - 2, which all have told to be done with.  While the last sums of a chunk's values are added up, the products of the next chunk's scores
// already run, so the matrix units wait for nothing but the step from scores to weights.
constexpr int W8 = 12, SLOTS = 4, SLOT = CHUNK * 256 + 128;
template<bool SPARSE> __global__ __maxnreg__(168) void att8(__grid_constant__ const Att8 p) {
  constexpr int M = 16 * W8, R = 2, TQ = M * 128; extern __shared__ char sm[];
  const int tidx = threadIdx.x, lane = tidx & 31, warp = tidx >> 5, t = lane & 3, row0 = blockIdx.x * M, ql = min(M, p.Sq - row0), all_chunks = (p.Sk + CHUNK - 1) / CHUNK, chunks = SPARSE ? p.far + p.near : all_chunks; const long h = blockIdx.y, next = p.H * 128l, tile = h * gridDim.x + blockIdx.x;
  // Where a lane's matrix loads begin: the queries' and the keys' rows as they are, the values' pairs of rows transposed.
  unsigned aQ, aK, aV; { const unsigned r = lane & 15, n = (lane & 7) + (lane >> 4) * 8, m = (r >> 3) * 8 + (r & 1) * 4 + ((r & 7) >> 1);
    aQ = (16 * warp + r) * 128 + swizzled(lane >> 4, r); aK = TQ + n * 128 + swizzled(lane >> 3 & 1, n); aV = TQ + CHUNK * 128 + m * 256 + swizzled(lane >> 4, m); }
  UR for (int i = 0; i < M * 8 / (32 * W8); ++i) { const int u = tidx + i * 32 * W8, r = u >> 3, b = u & 7; cp16((unsigned)(r * 128 + swizzled(b, r)), p.in.q + h * 128 + (row0 + min(r, ql - 1)) * next + b * 16); }
  asm volatile("cp.async.commit_group;\n");
  const int m2 = (tidx >> 4) & 15, b16 = tidx & 15, rk = 2 * m2 + (b16 >> 3); const long piece = h * 512 + m2 * 4 * next + b16 * 16; const signed char* from = p.in.kv + piece;
  constexpr unsigned TABLE = TQ + SLOTS * SLOT + 4 * W8;  // sparse: the chunks in the order in which they are read
  if constexpr (SPARSE) { const unsigned short* list = p.list + tile * p.near; for (int c = tidx; c < p.near; c += 32 * W8) ((unsigned short*)(sm + TABLE))[c] = list[c]; }  // Steps::start() waits for it
  const unsigned dk = TQ + rk * 128 + swizzled(b16 & 7, rk), dv = TQ + CHUNK * 128 + m2 * 256 + swizzled(b16, m2);
  auto fetch = [&](int c) { if (c < chunks && tidx < 256) { const unsigned at = c % SLOTS * SLOT; const float4* scales = p.in.s + h * all_chunks + c;
      if constexpr (SPARSE) { const bool m = c < p.far; const int j = m ? c : ((const unsigned short*)(sm + TABLE))[c - p.far]; const long n = p.H * 128l, hh = blockIdx.y; const int w = (threadIdx.x >> 4) & 15, b = threadIdx.x & 15;
        from = (m ? p.mean.kv : p.in.kv) + hh * 512 + (w * 4 + j * 128l) * n + b * 16; scales = (m ? p.mean.s + hh * p.far : p.in.s + hh * ((p.Sk + CHUNK - 1) / CHUNK)) + j; }
      UR for (int z = 0; z < 2; ++z) { cp16(dk + at + z * 4096, from); cp16(dv + at + z * 4096, from + 256); from += 64 * next; }
      if (tidx == 0) cp16(TQ + CHUNK * 256 + at, scales); } asm volatile("cp.async.commit_group;\n"); };
  // A thread's two rows: the scale of the query, the exponent of the sums' unit, the sum of the weights, what the biases have added to the sums, and the sums.
  float sq[R], ref[R], sum[R], owed[R], acc[R][32];
  UR for (int i = 0; i < R; ++i) { const int r = 16 * warp + 8 * i + (lane >> 2); sq[i] = p.in.sq[h * p.hs + row0 + min(r, ql - 1)]; ref[i] = sum[i] = owed[i] = 0; UR for (int k = 0; k < 32; ++k) acc[i][k] = 0; }
  Steps<W8> pace(TQ + SLOTS * SLOT); pace.start(); fetch(0); fetch(1); asm volatile("cp.async.wait_group 0;\n"); pace.tell(); pace.wait();
  // The products of a chunk's scores, one by one: 4 steps of 32 columns with eight of 8 keys.  Loads go out four products before their use; queries take turns in two places, pairs of keys in three.
#define NTH(i) std::integral_constant<int, (i)>{}
  unsigned a[2][4], b[3][4]; int x[8][4]; auto open = [&](unsigned at) { ld4(a[0], aQ); UR for (int q = 0; q < 2; ++q) ld4(b[q], aK + at + q * 2048); };
  auto product = [&](auto I, unsigned at) { constexpr int i = decltype(I)::value, k = i / 8, n = i % 8, j = i / 2;
    if constexpr (n == 4 && k < 3) ld4(a[(k + 1) & 1], aQ ^ ((k + 1) * 32)); if constexpr (n % 2 == 0 && j + 2 < 16) ld4(b[(j + 2) % 3], ((aK + at) ^ ((j + 2) / 4 * 32)) + (j + 2) % 4 * 2048);
    if constexpr (k) scores(x[n], a[k & 1], b[j % 3] + n % 2 * 2); else scores0(x[n], a[0], b[j % 3] + n % 2 * 2); };
  auto rest = [&]<int... I>(std::integer_sequence<int, I...>, unsigned at) { (product(NTH(8 + I), at), ...); };
  auto score = [&](int i, int n) { return __int_as_float(x[n / 2][i * 2 + n % 2]); };  // the 16 of 64 keys that a thread has for its row i
  fetch(2); open(0); product(NTH(0), 0u); product(NTH(1), 0u); product(NTH(2), 0u); product(NTH(3), 0u); product(NTH(4), 0u); product(NTH(5), 0u); product(NTH(6), 0u); product(NTH(7), 0u);
  auto step = [&](auto More, auto Mean, int c) { constexpr bool more = decltype(More)::value, mean = decltype(Mean)::value; const unsigned at = c % SLOTS * SLOT, to = (c + 1) % SLOTS * SLOT;
    asm volatile("" : "+r"(aQ), "+r"(aK), "+r"(aV));  // keeps the compiler from working out all addresses ahead: there are no registers for them
    rest(std::make_integer_sequence<int, 24>{}, at);
    if constexpr (!more) { const int left = p.Sk - (all_chunks - 1) * CHUNK; if (left < CHUNK) UR for (int i = 0; i < R; ++i) UR for (int n = 0; n < 16; ++n) if (n / 2 * 8 + t * 2 + n % 2 >= left) x[n / 2][i * 2 + n % 2] = 0; }  // as a float far below any score
    if constexpr (mean) { const unsigned long long open = p.open[tile * p.far + c] >> (t * 2); UR for (int n = 0; n < 16; ++n) if (!(open >> (n / 2 * 8 + n % 2) & 1)) UR for (int i = 0; i < R; ++i) x[n / 2][i * 2 + n % 2] = 0; }
    // Weights: 255 for the best key of a row and chunk.  The exponent of the best is rounded down, or the weight of a row with very large scores could come out as 256, which is 0 in a byte.
    float top[R], T[R], f[R], g[R]; unsigned w[2][4], all[R];
    UR for (int i = 0; i < R; ++i) top[i] = fmaxf(score(i, 0), score(i, 1));
    UR for (int n = 2; n < 16; ++n) UR for (int i = 0; i < R; ++i) top[i] = fmaxf(top[i], score(i, n));
    UR for (int z = 1; z < 4; z *= 2) { float o[R]; UR for (int i = 0; i < R; ++i) o[i] = __shfl_xor_sync(0xffffffffu, top[i], z); UR for (int i = 0; i < R; ++i) top[i] = fmaxf(top[i], o[i]); }
    const float2 s = ld2(TQ + CHUNK * 256 + at);
    UR for (int i = 0; i < R; ++i) { f[i] = sq[i] * s.x; g[i] = __fmul_rd(-f[i], top[i]); T[i] = fmaf(-f[i], BIAS, -g[i]); if constexpr (mean) T[i] += 6; if (c == 0) ref[i] = T[i]; T[i] -= ref[i]; }  // 6: a mean stands for 2^6 keys
    UR for (int i = 0; i < R; ++i) all[i] = 0x4B400000u - 16u * 0x4B000000u;
    UR for (int i = 0; i < R; ++i) UR for (int z = 0; z < 2; ++z) UR for (int e = 0; e < 2; ++e) { unsigned u[4];
      UR for (int n = 0; n < 4; ++n) u[n] = __float_as_uint(fmaf(ex2(fmaf(score(i, z * 8 + e * 4 + n), f[i], g[i])), 255.f, 8388608.f));
      UR for (int n = 0; n < 4; ++n) all[i] += u[n];
      w[z][e * 2 + i] = bytes(u[0], u[1], u[2], u[3]); }
    // The sums stay in the unit of 2^ref.  It is raised only when a row's scores leave the range of a float.
    if (__any_sync(0xffffffffu, fmaxf(T[0], T[1]) > 60.f)) UR for (int i = 0; i < R; ++i) if (T[i] > 0) { const float f = ex2(-T[i]); ref[i] += T[i]; T[i] = 0; sum[i] *= f; owed[i] *= f; UR for (int k = 0; k < 32; ++k) acc[i][k] *= f; }
    UR for (int i = 0; i < R; ++i) { T[i] = ex2(T[i]); sum[i] = fmaf(T[i], __uint_as_float(all[i]) - BIAS, sum[i]); T[i] *= s.y; owed[i] += T[i] * BIAS; }
    // Sums: 16 columns at a time, the two halves of the keys one after the other.
    unsigned v[3][2][4]; int d[2][2][4]; auto load = [&](int g) { UR for (int z = 0; z < 2; ++z) ld4t(v[g % 3][z], ((aV + at) ^ (g % 4 * 32)) + g / 4 * 128 + z * 4096); };
    auto add = [&](int g) { UR for (int n = 0; n < 2; ++n) UR for (int i = 0; i < R; ++i) UR for (int e = 0; e < 2; ++e) { float& z = acc[i][(g * 2 + n) * 2 + e]; z = fmaf(__int_as_float(d[g % 2][n][i * 2 + e]), T[i], z); } };
    load(0); load(1);
    UR for (int g = 0; g < 8; ++g) { if (g < 6) load(g + 2);
      if (g == 6) { asm volatile("cp.async.wait_group 0;\n"); pace.tell(); if (more) { if (c) pace.wait(); open(to); } }  // done with this slot, and what this warp has fetched is here
      UR for (int n = 0; n < 2; ++n) values0(d[g % 2][n], w[0], v[g % 3][0] + 2 * n);
      UR for (int n = 0; n < 2; ++n) values(d[g % 2][n], w[1], v[g % 3][1] + 2 * n);
      if (g) add(g - 1); }
    if constexpr (more) { product(NTH(0), to); product(NTH(1), to); product(NTH(2), to); product(NTH(3), to); }
    add(7);
    if constexpr (more) { product(NTH(4), to); product(NTH(5), to); product(NTH(6), to); product(NTH(7), to); fetch(c + 3); }
    if (c % 4 == 3 || !more) UR for (int i = 0; i < R; ++i) { UR for (int k = 0; k < 32; ++k) acc[i][k] -= owed[i]; owed[i] = 0; } };
  int c = 0; if constexpr (SPARSE) for (; c < p.far; ++c) step(std::true_type{}, std::true_type{}, c);
  for (; c + 1 < chunks; ++c) step(std::true_type{}, std::false_type{}, c); step(std::false_type{}, std::false_type{}, c);
  UR for (int i = 0; i < R; ++i) { const int r = 16 * warp + 8 * i + (lane >> 2); float all = sum[i]; UR for (int z = 1; z < 4; z *= 2) all += __shfl_xor_sync(0xffffffffu, all, z); const float f = 1.f / all;
    if (r < ql) UR for (int k = 0; k < 16; ++k) *(__half2*)(p.o + h * 128 + (row0 + r) * next + k * 8 + t * 2) = __floats2half2_rn(acc[i][2 * k] * f, acc[i][2 * k + 1] * f); }
}
}  // namespace vb
extern "C" int vb_att8(const vb::Att8* p, void* stream) { constexpr int M = 16 * vb::W8; return vb::launch(p->list ? "att8 sparse" : "att8", p->list ? vb::att8<true> : vb::att8<false>, *p, dim3((p->Sq + M - 1) / M, p->H), 32 * vb::W8, M * 128 + vb::SLOTS * vb::SLOT + 4 * vb::W8 + (p->list ? 2 * p->near : 0), stream); }
