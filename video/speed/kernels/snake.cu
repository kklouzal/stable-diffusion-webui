// The sound decoder's activation in one pass (sound.py): each channel is sampled up to twice the rate, x + sin^2(a x) / b, and down again, fp32.
#include <cuda_runtime.h>
#include "launch.h"
namespace vb {
constexpr int TH = 256, N = 512, TAPS = 12;  // a block makes N values of one channel
struct Snake { const float *x; float* out; const float *alpha, *beta, *up, *down; int rows, channels, length, log; float eps; };
// Both filters have 12 taps, and both ends of a channel are continued with their last value.
__global__ void snake(const __grid_constant__ Snake p) {
  __shared__ float in[N + TAPS - 2], twice[2 * N + TAPS - 2]; const int t = threadIdx.x, from = blockIdx.x * N, c = blockIdx.y % p.channels; const long row = (long)blockIdx.y * p.length;
  const float a = p.log ? expf(p.alpha[c]) : p.alpha[c], r = 1.f / ((p.log ? expf(p.beta[c]) : p.beta[c]) + p.eps);
  for (int i = t; i < N + TAPS - 2; i += TH) in[i] = p.x[row + min(max(from - 5 + i, 0), p.length - 1)];
  __syncthreads();
  for (int i = t; i < 2 * N + TAPS - 2; i += TH) { const int n = min(max(2 * from - 5 + i, 0), 2 * p.length - 1) + 15, odd = n % 2; const float* at = in + n / 2 - from; float s = 0;
    #pragma unroll
    for (int k = 0; k < TAPS / 2; ++k) s += p.up[2 * k + odd] * at[-k];
    s *= 2; const float w = sinf(s * a); twice[i] = s + r * (w * w); }
  __syncthreads();
  for (int i = t; i < min(N, p.length - from); i += TH) { float s = 0;
    #pragma unroll
    for (int k = 0; k < TAPS; ++k) s += p.down[k] * twice[2 * i + k];
    p.out[row + from + i] = s; }
}
}  // namespace vb
extern "C" int vb_snake(const vb::Snake* p, void* stream) { return vb::launch("snake", vb::snake, *p, dim3((unsigned)((p->length + vb::N - 1) / vb::N), (unsigned)p->rows), vb::TH, 0, stream); }
