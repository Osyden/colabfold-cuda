// msatr90_3wg.h - 3-consumer-WG (BM=192) Hopper (sm_90a) Main MSA Transition kernels (Track A3):
//   1. msaTrans3WgF16K: 16-bit (half xn -> m64n64k16.f16 W1 + ReLU + m64n256k16.f16 W2 + BF16 msa RMW).
//   2. msaTrans3WgE8K:  FP8 (e4m3 xn8 -> m64n64k32.f16.e4m3 W1 + ReLU + m64n256k32.f16.e4m3 W2 + BF16 msa RMW).
// Both guard FP16 intermediates with HMNMX2.NAN pvOvf checks and fall back to FP32 accum if ever triggered.
//
// Opt-out: -DLF_AF2_MSATR3WG=0.
// Adapted from af2/src/{msatr90.cuh, msatr90_fp8.cuh} (Beer-Ware License Rev. 42).
#pragma once
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
#include <cstdio>
#include <cstdlib>
#endif
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <map>
#include <string>

#ifndef LF_AF2_MSATR3WG
#define LF_AF2_MSATR3WG 1      // (--approx arithmetic; scored on 81 complexes, four seeds: FASTER.md)
#endif

#ifndef LF_AF2_LASTROUND
#define LF_AF2_LASTROUND 1     // (the partly filled last round of the MSA kernels shared out, same bytes)
#endif

#ifndef LF_AF2_MSATR_AHEAD
#define LF_AF2_MSATR_AHEAD 1   // (the old msa's rows read before the last product ends, not after it; same bytes)
#endif

namespace msatr90_3wg {

struct ParamsF16 {
  CUtensorMap tm_x;     // xn half [rows][256]: dims {256, rows, 1}, box {64, 64, 1}, SW128B
  CUtensorMap tm_w1;    // W1 K-major half [1024 n][256 k]: box {64, 64, 1}, SW128B
  CUtensorMap tm_w2;    // W2 K-major half [256 n][1024 k]: box {64, 256, 1}, SW128B
  __nv_bfloat16* msa;
  const float* b1;
  const float* b2;
  unsigned* pvOvf;
  long long rows;
  int tiles;
  int full, units;      // tiles in whole rounds, 64-row units in all (set by the launcher)
};

struct ParamsE8 {
  CUtensorMap tm_x;     // xn8 e4m3 [rows][256]: dims {256, rows, 1}, box {128, 64, 1}, SW128B
  CUtensorMap tm_w1;    // W1 K-major e4m3 [1024 n][256 k]: box {128, 128, 1}, SW128B
  CUtensorMap tm_w2;    // W2 K-major e4m3 (K-permuted) [256 n][1024 k]: box {128, 256, 1}, SW128B
  __nv_bfloat16* msa;
  const float* b1;
  const float* b2;
  unsigned* pvOvf;
  float s1m, s2, midScale;
  long long rows;
  int tiles;
  int full, units;      // tiles in whole rounds, 64-row units in all (set by the launcher)
};

#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
inline void tu_launchF16(const ParamsF16* p, int sms, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void tu_launchE8(const ParamsE8* p, int sms, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
#else
void tu_launchF16(const ParamsF16* p, int sms, cudaStream_t stream);
void tu_launchE8(const ParamsE8* p, int sms, cudaStream_t stream);
#endif

#if !defined(LF_MSATR3WG_TU)

inline bool on() {
  static const bool hw = (LF_AF2_MSATR3WG != 0) && hopperKernels();
  return hw && lfmath::allowApprox();
}

inline int smCount() {
  static const int sms = [] {
    int dev, s;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev));
    return s;
  }();
  return sms;
}

struct W8Tgt { const f8m::F8* wt = nullptr; const uint8_t* wtp = nullptr; float inv = 1.f; };

// Quantize weight [in][out] half -> K-major e4m3 [out][in] with max <= tgtMax (power-of-two exact),
// optionally K-permuted for WGMMA RS A-fragment (W2). Warmed outside CUDA graph capture!
inline const W8Tgt& weightTgt(const std::string& key, const half* w, int in, int out, float tgtMax, bool permW2) {
  static LF_TLS std::map<std::string, W8Tgt> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { cache.clear(); }); hooked = true; }
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  unsigned* dm = scratch<unsigned>("f8.absmax", 1);
  CK(cudaMemsetAsync(dm, 0, 4, STREAM));
  f8m::absMaxHalfK<<<256, 256, 0, STREAM>>>(w, (size_t)in * out, dm);
  unsigned hm = 0;
  CK(cudaMemcpyAsync(&hm, dm, 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  float scale = 1.f;
  W8Tgt r{};
  if ((hm & 0x7F800000u) == 0x7F800000u) {
    scale = std::nanf("");
    r.inv = std::nanf("");
  } else {
    float mx; memcpy(&mx, &hm, 4);
    int k = 0;
    if (mx > 0.f) { while (mx * ldexpf(1.f, k + 1) <= tgtMax) ++k; while (mx * ldexpf(1.f, k) > tgtMax) --k; }
    scale = ldexpf(1.f, k);
    r.inv = ldexpf(1.f, -k);
  }
  f8m::F8* wt = wpool<f8m::F8>((size_t)in * out);
  dim3 g((out + 31) / 32, (in + 31) / 32), b(32, 8);
  f8m::toF8TK<<<g, b, 0, STREAM>>>(w, wt, in, out, scale);
  r.wt = wt;
  if (permW2) {
    uint8_t* p2 = wpool<uint8_t>((size_t)in * out);
    msatr90f8::permE8W2K<<<((size_t)in * out + 255) / 256, 256, 0, STREAM>>>(reinterpret_cast<const uint8_t*>(wt), p2, out, in);
    r.wtp = p2;
  }
  return cache[key] = r;
}

inline void warmF16(const half* w1, const half* w2) {
  if (!on()) return;
  ptc::kMajor(w1, 256, 1024);
  ptc::kMajor(w2, 1024, 256);
}

constexpr float E8_MID_SCALE = 4.f;  // Keeps ReLU hidden values in E4M3 normal range with >50x FP16 accum headroom

inline void warmE8(const std::string& keyPrefix, const half* w1, const half* w2) {
  if (!on()) return;
  weightTgt(keyPrefix + "/w1_8", w1, 256, 1024, 8.f, false);
  weightTgt(keyPrefix + "/w2_4", w2, 1024, 256, 4.f, true);
}

inline bool runF16(__nv_bfloat16* msa, const half* xn, size_t rows,
                   const half* w1, const half* w2, const float* b1, const float* b2) {
  if (!on() || !xn || rows <= 2048 || rows > (size_t)0x7fffffff || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD)
    return false;
  const half* w1k = ptc::kMajor(w1, 256, 1024);
  const half* w2k = ptc::kMajor(w2, 1024, 256);
  ParamsF16 p{};
  p.tm_x  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, xn,  { 256ull, rows, 1ull }, { 256ull * 2, rows * 256ull * 2 }, { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w1k, { 256ull, 1024ull, 1ull }, { 256ull * 2, 1024ull * 256ull * 2 }, { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w2k, { 1024ull, 256ull, 1ull }, { 1024ull * 2, 256ull * 1024ull * 2 }, { 64u, 256u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.msa = msa; p.b1 = b1; p.b2 = b2;
  p.pvOvf = fl90::pvOvfDev();
  fl90::PV_HACC_USED = true;
  p.rows = (long long)rows;
  p.tiles = (int)((rows + 191) / 192);
  tu_launchF16(&p, smCount(), STREAM);
  CK(cudaGetLastError());
  return true;
}

inline bool runE8(__nv_bfloat16* msa, const f8m::F8* xn8, size_t rows,
                  const std::string& keyPrefix, const half* w1, const half* w2,
                  const float* b1, const float* b2) {
  if (!on() || !xn8 || rows <= 2048 || rows > (size_t)0x7fffffff || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD)
    return false;
  const W8Tgt& t1 = weightTgt(keyPrefix + "/w1_8", w1, 256, 1024, 8.f, false);
  const W8Tgt& t2 = weightTgt(keyPrefix + "/w2_4", w2, 1024, 256, 4.f, true);
  ParamsE8 p{};
  p.tm_x  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, xn8,    { 256ull, rows, 1ull }, { 256ull, rows * 256ull }, { 128u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, t1.wt,  { 256ull, 1024ull, 1ull }, { 256ull, 1024ull * 256ull }, { 128u, 128u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, t2.wtp, { 1024ull, 256ull, 1ull }, { 1024ull, 256ull * 1024ull }, { 128u, 256u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.msa = msa; p.b1 = b1; p.b2 = b2;
  p.pvOvf = fl90::pvOvfDev();
  fl90::PV_HACC_USED = true;
  p.s1m = (t1.inv / f8m::XN_SCALE) * E8_MID_SCALE;
  p.s2  = t2.inv / E8_MID_SCALE;
  p.midScale = E8_MID_SCALE;
  p.rows = (long long)rows;
  p.tiles = (int)((rows + 191) / 192);
  tu_launchE8(&p, smCount(), STREAM);
  CK(cudaGetLastError());
  return true;
}

#endif  // !LF_MSATR3WG_TU
}  // namespace msatr90_3wg
