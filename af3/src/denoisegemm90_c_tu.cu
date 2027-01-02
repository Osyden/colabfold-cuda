// Separate translation unit (part 3: FP16 ZeroY192Out Go96/Zy, ZeroY192, SpDown)
// for Hopper denoiser GEMM kernels (part 1 in denoisegemm90_tu.cu, part 2 in denoisegemm90_b_tu.cu).
#define LF_DENOISEGEMM90_TU 1
#define LF_DENOISEGEMM90_PART 3
#define LF_DG90_SPLIT_ZYOUT 2
#include "tu_common.cuh"

namespace {
thread_local cudaStream_t gStream = cudaStreamPerThread;
thread_local bool gPdl = true;
}

#define STREAM gStream
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
static inline void lfExit(int c) { exit(c); }
static inline bool pdlOn() { return gPdl; }
static inline bool hopperKernels() { return true; }
static inline bool fp8TriHopper() { return true; }
static inline bool fp8Asked90() { return true; }
static inline bool fp8Denoiser() { return true; }

namespace tc5a {
inline lf_tu::TmaEncodeFn encoder() { return lf_tu::tmaEncoder(); }
}

template <class K, class... Args>
static inline void pdlLaunch(K kernel, dim3 grid, dim3 block, size_t smem, Args&&... args) {
  lf_tu::launchPdl(kernel, grid, block, smem, gStream, gPdl, std::forward<Args>(args)...);
}

#include "denoisegemm90.cuh"

namespace dgemm90 {

bool tu_launchF16ZeroY192OutGo96(const half* x, const half* wKMajor, half* out, int M, int N, int K, float alpha, bool hacc, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  return launchF16ZeroY192OutGo96(x, wKMajor, out, M, N, K, alpha, hacc, sms);
}
void tu_launchF16ZeroY192OutZy(const half* x, const half* wKMajor, half* out, int M, int N, int K, float alpha, bool hacc, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  launchF16ZeroY192OutZy(x, wKMajor, out, M, N, K, alpha, hacc, sms);
}
void tu_launchF16ZeroY192(const half* x, const half* wKMajor, half* out, int M, int N, int K, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  launchF16ZeroY192(x, wKMajor, out, M, N, K);
}
#if defined(LF_DIFF_SP24) && LF_DIFF_SP24
void tu_launchF16SpDown(const half* xComp, const uint32_t* meta, const half* wKMajor, half* out, int M, int N, int K, bool hacc, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  launchF16SpDown(xComp, meta, wKMajor, out, M, N, K, hacc);
}
#endif

}  // namespace dgemm90
