// Starts a kernel.  Every entry point of the library returns the resulting cudaError_t: 0 when the kernel is on its way.
#pragma once
#include <cuda_runtime.h>
#ifdef VB_SAY
#include <cstdio>
#endif
namespace vb {
template<class P> int launch(const char* name, void (*kernel)(const P), const P& p, dim3 blocks, int threads, size_t shared, void* stream) {
  if (shared >= 48 * 1024) if (auto e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared)) return e;
#ifdef VB_SAY
  static const void* said[32]; static int n = 0; bool known = false; for (int i = 0; i < n; ++i) known |= said[i] == (const void*)kernel;
  if (!known && n < 32) { said[n++] = (const void*)kernel; int c = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&c, kernel, threads, shared); cudaFuncAttributes a; cudaFuncGetAttributes(&a, kernel);
    printf("%s: %d registers, %d local, %d KB shared, %d blocks/SM\n", name, a.numRegs, (int)a.localSizeBytes, (int)(shared / 1024), c); fflush(stdout); }
#endif
  kernel<<<blocks, threads, shared, (cudaStream_t)stream>>>(p); return cudaGetLastError();
}
}  // namespace vb
