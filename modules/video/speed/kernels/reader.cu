// Model files from disk to the GPU.  vb_read returns at once: threads read the pieces into a ring of pinned memory past the system's file cache, and the
// caller's stream waits for them and copies.  So the engine queues the weights of block after block, the disk always has work, and the GPU starts on the
// first block while the others are still coming in.
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <unistd.h>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
namespace {
constexpr size_t PAGE = 4096, PIECE = 4 << 20, RING = 512 << 20; constexpr int THREADS = 8, WORDS = 4096;
struct Request { std::atomic<int> left; volatile unsigned* ready; unsigned value; };
struct Piece { Request* request; int fd; size_t offset, bytes, needed; char* at; };
struct Taken { size_t bytes; cudaEvent_t copied; };  // a stretch of the ring, in use until its copy is done

struct Reader {
  std::mutex lock; std::condition_variable work; std::deque<Piece> pieces;
  std::mutex callers; char* ring = nullptr; unsigned* words = nullptr; size_t head = 0, used = 0; unsigned long count = 0; std::deque<Taken> taken; std::deque<cudaEvent_t> events;
  decltype(&cuStreamWaitValue32) wait = nullptr;

  cudaError_t start() {
    if (ring) return cudaSuccess;
    wait = (decltype(wait))dlsym(dlopen("libcuda.so.1", RTLD_LAZY), "cuStreamWaitValue32_v2"); if (!wait) return cudaErrorSharedObjectSymbolNotFound;
    if (auto e = cudaHostAlloc((void**)&words, WORDS * sizeof(unsigned), cudaHostAllocDefault)) return e;
    memset(words, 0, WORDS * sizeof(unsigned));
    if (auto e = cudaHostAlloc((void**)&ring, RING, cudaHostAllocDefault)) return e;
    for (int i = 0; i < THREADS; ++i) std::thread([this] { read(); }).detach();
    return cudaSuccess;
  }
  [[noreturn]] static void fail(const char* what) { fprintf(stderr, "A model file could not be read: %s\n", what); fflush(stderr); _exit(1); }  // a weight must not be missing unnoticed

  void read() {
    for (;;) {
      Piece p; { std::unique_lock l(lock); work.wait(l, [&] { return !pieces.empty(); }); p = pieces.front(); pieces.pop_front(); }
      for (size_t done = 0; done < p.needed;) {
        const ssize_t n = pread(p.fd, p.at + done, p.bytes - done, p.offset + done);
        if (n > 0 && ((size_t)n % PAGE == 0 || done + n >= p.needed)) done += n;
        else if (n == 0) fail("it ends early"); else if (n < 0 && errno != EINTR) fail(strerror(errno));
      }
      if (--p.request->left == 0) { std::atomic_thread_fence(std::memory_order_seq_cst); *p.request->ready = p.request->value; delete p.request; }
    }
  }
  cudaError_t release() { auto t = taken.front(); taken.pop_front(); used -= t.bytes; if (!t.copied) return cudaSuccess; events.push_back(t.copied); return cudaEventSynchronize(t.copied); }

  // A stretch of the ring that begins on a page, once the copies that used it before are done.  It never runs over the ring's end: what is left there stays unused.
  cudaError_t take(size_t span, char** at) {
    if (span > RING) return cudaErrorInvalidValue; if (auto e = start()) return e;
    bool wrap = head + span > RING; size_t gap = wrap ? RING - head : 0;  // the gap is 0 also when the ring is filled to its very end
    while (used && (used + gap + span > RING || taken.size() >= WORDS)) if (auto e = release()) return e;  // no more stretches than words: a word serves one request at a time
    if (!used) { wrap = true; gap = 0; }
    if (wrap) head = 0;
    *at = ring + head; head += span; used += gap + span; taken.push_back({gap + span, nullptr}); return cudaSuccess;
  }
  cudaError_t copy(void* to, const char* from, size_t bytes, cudaStream_t stream) {  // out of the stretch taken last
    if (auto e = cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, stream)) return e;
    cudaEvent_t done; if (events.empty()) { if (auto e = cudaEventCreateWithFlags(&done, cudaEventBlockingSync | cudaEventDisableTiming)) return e; } else { done = events.front(); events.pop_front(); }
    taken.back().copied = done; return cudaEventRecord(done, stream);
  }
  cudaError_t load(int fd, size_t offset, size_t bytes, void* to, cudaStream_t stream) {
    std::lock_guard guard(callers); char* at; const size_t from = offset / PAGE * PAGE, skip = offset - from, span = (skip + bytes + PAGE - 1) / PAGE * PAGE;
    if (auto e = take(span, &at)) return e;
    const unsigned word = count % WORDS, value = count / WORDS + 1; ++count;
    auto* r = new Request{{(int)((span + PIECE - 1) / PIECE)}, words + word, value};
    { std::lock_guard l(lock); for (size_t i = 0; i < span; i += PIECE) { const size_t n = span - i < PIECE ? span - i : PIECE, end = skip + bytes - i; pieces.push_back({r, fd, from + i, n, end < n ? end : n, at + i}); } }
    work.notify_all();
    if (auto e = wait((CUstream)stream, (CUdeviceptr)(words + word), value, CU_STREAM_WAIT_VALUE_GEQ)) return (cudaError_t)e;
    return copy(to, at + skip, bytes, stream);
  }
  cudaError_t upload(void* to, const void* from, size_t bytes, cudaStream_t stream) {
    std::lock_guard guard(callers); char* at; if (auto e = take((bytes + PAGE - 1) / PAGE * PAGE, &at)) return e;
    memcpy(at, from, bytes); return copy(to, at, bytes, stream);
  }
};
Reader& reader() { static Reader* r = new Reader; return *r; }
}  // namespace
// fd: opened with O_DIRECT, and kept open.
extern "C" int vb_read(int fd, size_t offset, size_t bytes, void* to, void* stream) { return bytes ? reader().load(fd, offset, bytes, to, (cudaStream_t)stream) : 0; }
// Ordinary memory to the GPU without waiting for the stream, as the driver does for more than 64 KB even in its asynchronous copy.
extern "C" int vb_upload(void* to, const void* from, size_t bytes, void* stream) { return bytes ? reader().upload(to, from, bytes, (cudaStream_t)stream) : 0; }
