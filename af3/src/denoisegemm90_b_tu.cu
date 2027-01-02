// Separate translation unit (part 2: FP8, zy8out90, qkvw8, PackColW8/QuantRowE4)
// for Hopper denoiser GEMM kernels (part 1 in denoisegemm90_tu.cu, part 3 in denoisegemm90_c_tu.cu).
#define LF_DENOISEGEMM90_TU 1
#define LF_DENOISEGEMM90_PART 2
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
#include "zy8out90.cuh"
#include "qkvw8.cuh"

namespace dgemm90 {

void tu_launchQkvBytes(const uint8_t* x8, const uint8_t* w8, const float* xSc, const float* wSc, const float* qBias, uint8_t* qk8,
                       uint8_t* vt, uint8_t* g8, int ntok, int samples, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  zy8::launchQkvBytes(x8, w8, xSc, wSc, qBias, qk8, vt, g8, ntok, samples, sms);
}

#if LF_CHAI_HN8_RHT
void tu_launchPackColW8(const half* wKM, uint8_t* w8, float* wSc, int N, int K, bool had, bool bent, cudaStream_t stream) {
  gStream = stream;
  launchPackColW8(wKM, w8, wSc, N, K, had, bent);
}
void tu_launchQuantRowE4(const half* x, uint8_t* x8, float* xSc, int M, int K, bool had, bool bent, cudaStream_t stream) {
  gStream = stream;
  launchQuantRowE4(x, x8, xSc, M, K, had, bent);
}
#else
void tu_launchPackColW8(const half* wKM, uint8_t* w8, float* wSc, int N, int K, bool had, cudaStream_t stream) {
  gStream = stream;
  launchPackColW8(wKM, w8, wSc, N, K, had);
}
void tu_launchQuantRowE4(const half* x, uint8_t* x8, float* xSc, int M, int K, bool had, cudaStream_t stream) {
  gStream = stream;
  launchQuantRowE4(x, x8, xSc, M, K, had);
}
#endif
void tu_launchQkvHybrid(const half* x16, const half* w16KM, const uint8_t* x8, const uint8_t* w8,
                        const float* xSc, const float* wSc, half* out, int M, int NQ, cudaStream_t stream, bool usePdl,
                        uint8_t* vt, int ntok) {
  gStream = stream; gPdl = usePdl;
  launchQkvHybrid(x16, w16KM, x8, w8, xSc, wSc, out, M, NQ, vt, ntok);
}
void tu_launchQkvAllE8(const uint8_t* x8, const uint8_t* w8, const float* xSc, const float* wSc,
                       half* out, int M, int NQ, cudaStream_t stream, bool usePdl,
                       uint8_t* vt, int ntok, uint8_t* qk8, const float* qBiasSc) {
  gStream = stream; gPdl = usePdl;
  launchQkvAllE8(x8, w8, xSc, wSc, out, M, NQ, vt, ntok, qk8, qBiasSc);
}
void tu_runFp8Out(const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha, bool wsSmall, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  runFp8Out(x8, w8, out, M, alpha, wsSmall);
}
void tu_runFp8Down(const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  runFp8Down(x8, w8, out, M, alpha);
}
void tu_runZy8(bool down, const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (down) zy8::run<1536>(x8, w8, out, M, alpha, sms);
  else      zy8::run<768>(x8, w8, out, M, alpha, sms);
}
void tu_runZy8Qkv(const uint8_t* x8, const uint8_t* w8, const float* xSc, const float* wSc, half* out, int M, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  zy8::runQkv(x8, w8, xSc, wSc, out, M, sms);
}
void tu_runQkv16(const half* x, const half* w, half* out, int M, bool hacc, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (hacc) zy8::runQkv16<true>(x, w, out, M, sms); else zy8::runQkv16<false>(x, w, out, M, sms);
}
void tu_runOut16(bool down, const half* x, const half* w, half* out, int M, bool hacc, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (down) { if (hacc) zy8::runOut16<true, 1536>(x, w, out, M, sms); else zy8::runOut16<false, 1536>(x, w, out, M, sms); }
  else      { if (hacc) zy8::runOut16<true, 768>(x, w, out, M, sms);  else zy8::runOut16<false, 768>(x, w, out, M, sms); }
}
}  // namespace dgemm90
