// What the attention kernels share: 16-byte copies into shared memory, matrix products that start from given values, and a barrier in two halves.
#pragma once
#include <cuda_bf16.h>
namespace vb {
__device__ __forceinline__ void cp16(unsigned d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(s)); }
__device__ __forceinline__ void cp16(void* d, const void* s) { cp16((unsigned)__cvta_generic_to_shared(d), s); }

// d = c + a b for a 16 x 8 x 16 piece of bf16, or fp16; c: one value for each of a thread's two rows.
template<bool FP16 = false> __device__ __forceinline__ void mma(float* d, const unsigned* a, const unsigned* b, float c0, float c1) {
#define VB_MMA(TYPE) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." TYPE "." TYPE ".f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n" : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) \
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c0), "f"(c0), "f"(c1), "f"(c1))
  if constexpr (FP16) VB_MMA("f16"); else VB_MMA("bf16");
#undef VB_MMA
}
template<class R> __device__ __forceinline__ unsigned pair(R& t, int i, int m) { return *(const unsigned*)&t(i, m, 0); }  // two neighbouring values of a first step's fragment

// A barrier in two halves.  A warp tells the others that it has come this far, goes on working, and looks later whether all have; that costs less than
// a barrier, where every step waits for the slowest warp.  One counter in shared memory is enough: nobody can be a step ahead, because telling step n + 1
// comes after having seen that all told n, so the count reaches WARPS * n exactly when the last one has.  The release and the acquire order all that was
// read and written before telling against all that follows the wait.
template<int WARPS> struct Pace { unsigned at, due = 0; int lane;
  __device__ __forceinline__ Pace(void* counter) : at((unsigned)__cvta_generic_to_shared(counter)), lane(threadIdx.x % 32) {}
  __device__ __forceinline__ void start() { if (threadIdx.x == 0) asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(at) : "memory"); __syncthreads(); }
  __device__ __forceinline__ void tell() { __syncwarp(); if (lane == 0) { unsigned old; asm volatile("atom.release.cta.shared.add.u32 %0, [%1], 1;\n" : "=r"(old) : "r"(at) : "memory"); } }
  __device__ __forceinline__ void wait() { due += WARPS; unsigned seen;
    do asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(seen) : "r"(at) : "memory"); while (!__all_sync(0xffffffffu, seen >= due)); }
};
}  // namespace vb
