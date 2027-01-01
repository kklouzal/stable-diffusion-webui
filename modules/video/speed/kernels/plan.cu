// What a sparse attention (att8.cu) looks at closely: from packed queries, keys and values to a list of chunks for every tile of 192 queries, and the means of all chunks.
//
// A tile speaks through 8 mean queries.  To each of them a chunk is worth what its 64 keys would weigh if they were scattered evenly around their mean: 2^(q mean + ln2/2 q^2 variance).
// The chunks with the largest sums of squares of these weights are on the tile's list, after those that are on every list: all_from to all_to (not included) and the last one.  `near` counts them too
// and must leave room for them.
#include "launch.h"
#include "packed.h"
#include <cuda_fp16.h>
namespace vb {
constexpr int TILE = 192, SPEAKERS = 8, MOST = 4096;  // MOST: chunks that a tile can tell apart; the longest clip allowed has about 3100
// keys [H, C, 256]: means and variances.  values [H, C, 128]: means.  queries [H, tiles * 8, 256]: means and ln2 / 2 of their squares.  worth [H, tiles * 8, C]: queries times keys, exponents of two.
struct Plan { Packed in; __half *keys, *values, *queries; Packed mean; const __half* worth; unsigned short* list; unsigned long long* open; int S, H, C, tiles, near, far, all_from, all_to; };

__global__ void means(__grid_constant__ const Plan p) {
  extern __shared__ char sm[]; int (*const part)[4][128] = (int (*)[4][128])sm;  // sums of the keys, of their squares and of the values
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, quarter = warp % 4; const long at = long(blockIdx.y) * p.C + blockIdx.x, next = p.H * 512l; const signed char* from = p.in.kv + blockIdx.x * 32l * next + blockIdx.y * 512l;
  auto byte = [](unsigned u, int b) { return (int)(u << (24 - 8 * b)) >> 24; };
  if (warp < 4) { int s[4] = {}, s2[4] = {};
    UR for (int i = 0; i < 8; ++i) UR for (int z = 0; z < 2; ++z) { const unsigned u = *(const unsigned*)(from + (quarter * 8 + i) * next + z * 128 + lane * 4); UR for (int b = 0; b < 4; ++b) { const int x = byte(u, b); s[b] += x; s2[b] += x * x; } }
    UR for (int b = 0; b < 4; ++b) { part[0][quarter][lane * 4 + b] = s[b]; part[1][quarter][lane * 4 + b] = s2[b]; }
  } else UR for (int z = 0; z < 2; ++z) { int s[2] = {}; const int word = lane + 32 * z;
    UR for (int i = 0; i < 8; ++i) { const unsigned u = *(const unsigned*)(from + (quarter * 8 + i) * next + 256 + word * 4); s[0] += byte(u, 0) + byte(u, 1); s[1] += byte(u, 2) + byte(u, 3); }
    part[2][quarter][word * 2] = s[0]; part[2][quarter][word * 2 + 1] = s[1]; }
  __syncthreads(); if (threadIdx.x >= 128) return;
  const int d = threadIdx.x; int s[3]; UR for (int n = 0; n < 3; ++n) s[n] = part[n][0][d] + part[n][1][d] + part[n][2][d] + part[n][3][d];
  const float4 scale = p.in.s[at]; const float m = s[0] * (1.f / CHUNK);
  p.keys[at * 256 + d] = __float2half(m * scale.x); p.keys[at * 256 + 128 + d] = __float2half((s[1] * (1.f / CHUNK) - m * m) * scale.x * scale.x); p.values[at * 128 + d] = __float2half(s[2] * (1.f / CHUNK) * scale.y);
}

__global__ void speakers(__grid_constant__ const Plan p) {  // each the mean of every fourth of 24 neighbours
  const int lane = threadIdx.x % 32, who = threadIdx.x / 32; const long h = blockIdx.y; float s[4] = {};
  UR for (int i = 0; i < 6; ++i) { const long r = min(int(blockIdx.x * TILE + who * (TILE / SPEAKERS) + i * 4 + 1), p.S - 1); const unsigned u = *(const unsigned*)(p.in.q + (r * p.H + h) * 128 + lane * 4); const float f = p.in.sq[h * p.S + r];
    UR for (int b = 0; b < 4; ++b) s[b] += f * ((int)(u << (24 - 8 * b)) >> 24); }
  __half* to = p.queries + ((h * p.tiles + blockIdx.x) * SPEAKERS + who) * 256 + lane * 4; UR for (int b = 0; b < 4; ++b) { const float m = s[b] * (1.f / 6); to[b] = __float2half(m); to[128 + b] = __float2half(.34657359f * m * m); }
}

__global__ void far(__grid_constant__ const Plan p) {  // the means as keys and values like any others, 64 to a chunk
  extern __shared__ char sm[]; float2* const tops = (float2*)sm; const int tidx = threadIdx.x, first = blockIdx.x * CHUNK; const long h = blockIdx.y; float k[8][4], v[8][4]; float2 t = {1e-30f, 1e-30f};
  auto read = [&](const __half* x, int width, int row, int d) { return first + row < p.C ? __half2float(x[((h * p.C) + first + row) * width + d]) : 0.f; };
  UR for (int j = 0; j < 8; ++j) { const int u = tidx + 256 * j, pair = u >> 6, word = u & 63; UR for (int b = 0; b < 4; ++b) { k[j][b] = read(p.keys, 256, pair * 2 + (word >> 5), (word & 31) * 4 + b); v[j][b] = read(p.values, 128, pair * 2 + b % 2, word * 2 + b / 2); } t.x = fmaxf(t.x, largest(k[j], 4)); t.y = fmaxf(t.y, largest(v[j], 4)); }
  UR for (int z = 1; z < 32; z *= 2) { t.x = fmaxf(t.x, __shfl_xor_sync(0xffffffffu, t.x, z)); t.y = fmaxf(t.y, __shfl_xor_sync(0xffffffffu, t.y, z)); }
  if (tidx % 32 == 0) tops[tidx / 32] = t; __syncthreads(); UR for (int w = 0; w < 8; ++w) { t.x = fmaxf(t.x, tops[w].x); t.y = fmaxf(t.y, tops[w].y); }
  if (tidx == 0) p.mean.s[h * p.far + blockIdx.x] = make_float4(t.x / 127.f, t.y / 127.f, 0, 0);
  UR for (int j = 0; j < 8; ++j) { const int u = tidx + 256 * j, pair = u >> 6, word = u & 63; signed char* to = p.mean.kv + ((first / 2 + pair) * long(p.H) + h) * 512 + word * 4; *(unsigned*)to = round4(k[j], 127.f / t.x); *(unsigned*)(to + 256) = round4(v[j], 127.f / t.y); }
}

__global__ void choose(__grid_constant__ const Plan p) {
  extern __shared__ char sm[]; const int tidx = threadIdx.x, lane = tidx % 32, warp = tidx / 32, C = p.C, groups = (C + 31) / 32; const long tile = long(blockIdx.y) * p.tiles + blockIdx.x; const __half* worth = p.worth + tile * SPEAKERS * C;
  float (*const all)[SPEAKERS] = (float (*)[SPEAKERS])sm; unsigned *const key = (unsigned*)(sm + 256), *const chosen = key + MOST; int* const counts = (int*)sm;
  auto joined = [&](float* x, auto op) { UR for (int z = 1; z < 32; z *= 2) UR for (int i = 0; i < SPEAKERS; ++i) x[i] = op(x[i], __shfl_xor_sync(0xffffffffu, x[i], z));
    if (lane < SPEAKERS) all[warp][lane] = x[lane]; __syncthreads(); UR for (int i = 0; i < SPEAKERS; ++i) { float y = all[0][i]; UR for (int w = 1; w < 8; ++w) y = op(y, all[w][i]); x[i] = y; } __syncthreads(); };
  float top[SPEAKERS], sum[SPEAKERS]; UR for (int i = 0; i < SPEAKERS; ++i) { top[i] = -1e30f; sum[i] = 0; }
  for (int c = tidx; c < C; c += 256) UR for (int i = 0; i < SPEAKERS; ++i) top[i] = fmaxf(top[i], __half2float(worth[i * C + c]));
  joined(top, [](float a, float b) { return fmaxf(a, b); });
  for (int c = tidx; c < C; c += 256) UR for (int i = 0; i < SPEAKERS; ++i) sum[i] += exp2f(__half2float(worth[i * C + c]) - top[i]);
  joined(sum, [](float a, float b) { return a + b; });
  // The keys to sort by are the values' bits with the chunk's number in the last ones, so no two are alike and exactly `near` lie above some threshold.
  for (int c = tidx; c < C; c += 256) { float s = 0; UR for (int i = 0; i < SPEAKERS; ++i) { const float w = exp2f(__half2float(worth[i * C + c]) - top[i]) / sum[i]; s += w * w; } key[c] = c == C - 1 || c >= p.all_from && c < p.all_to ? 0x7fffffffu - (C - 1 - c) : (__float_as_uint(s) & ~unsigned(MOST - 1)) | (MOST - 1 - c); }
  __syncthreads(); unsigned low = 0, high = 0x80000000u;  // at least `near` keys from low on, fewer from high on
  while (high - low > 1) { const unsigned middle = low + (high - low) / 2; int n = 0; for (int c = tidx; c < C; c += 256) n += key[c] >= middle; UR for (int z = 1; z < 32; z *= 2) n += __shfl_xor_sync(0xffffffffu, n, z);
    if (lane == 0) counts[warp] = n; __syncthreads(); n = 0; UR for (int w = 0; w < 8; ++w) n += counts[w]; __syncthreads(); if (n >= p.near) low = middle; else high = middle; }
  for (int g = warp; g < 2 * p.far; g += 8) { const int c = g * 32 + lane; const unsigned bits = __ballot_sync(0xffffffffu, c < C && key[c] >= low); if (lane == 0) chosen[g] = bits; }
  __syncthreads(); int before = 0, done = 0;
  for (int g = warp; g < groups; g += 8) { for (; done < g; ++done) before += __popc(chosen[done]); const unsigned bits = chosen[g]; if (bits >> lane & 1) p.list[tile * p.near + before + __popc(bits & ((1u << lane) - 1))] = g * 32 + lane; }
  if (tidx < p.far) { const int left = C - tidx * 64; const unsigned long long there = left >= 64 ? ~0ull : (1ull << left) - 1; p.open[tile * p.far + tidx] = ~(chosen[2 * tidx] | (unsigned long long)chosen[2 * tidx + 1] << 32) & there; }
}
}  // namespace vb
// The means of keys, values and queries; then, once worth = queries times keys is there, the lists.
extern "C" int vb_means(const vb::Plan* p, void* stream) {
  if (p->C > vb::MOST) return cudaErrorInvalidValue;
  if (auto e = vb::launch("means", vb::means, *p, dim3(p->C, p->H), 256, 3 * 4 * 128 * 4, stream)) return e;
  if (auto e = vb::launch("speakers", vb::speakers, *p, dim3(p->tiles, p->H), 256, 0, stream)) return e;
  return vb::launch("far", vb::far, *p, dim3(p->far, p->H), 256, 64, stream);
}
extern "C" int vb_choose(const vb::Plan* p, void* stream) { return vb::launch("choose", vb::choose, *p, dim3(p->tiles, p->H), 256, 256 + 4 * vb::MOST + vb::MOST / 8, stream); }
