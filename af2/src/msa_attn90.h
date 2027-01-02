// msa_attn90.h - Hopper (sm_90a) Main MSA Attention kernels for AlphaFold 2 (Track A2/A3 v2):
//   1. msaQkvgE8:      Full-rate 1979 TFLOP/s (.f16 accum, 4-slot TMA weight pipeline)
//                      fused LN(msa)+qkvg -> Q8/K8/V16/G8 (RowAttn --fp8) & xn8 -> Q8/K8/V8/G8 (ColAttn --fp8).
//   2. outLn90E8:      Full-rate 1979 TFLOP/s (.f16 accum) double-buffered E4M3 O * W8 + residual + next LN
//                      (with optional zero-cost [N,L]->[L,N] xn transpose).
//   3. msaColFlash90:  2-Q-tile/WG (512 Q-rows/CTA) FA3 ping-pong contiguous bias-free Hopper MSA Column Attention
//                      (F16 for 16-bit with V prescaled 2^-5; E4M3 for --fp8 with 3-warp V transpose).
// All .f16 accumulators are guarded by HMNMX2.NAN pvOvf checks with automatic FP32 fallback.
//
// Opt-out: -DLF_AF2_MSA90=0.
// Adapted from af3/src/{flash90_kern.cuh, gout90.cuh} & af2/src/outln90.cuh (Beer-Ware License Rev. 42).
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
#include "msa_rowqkvg90.h"

#ifndef LF_AF2_LASTROUND
#define LF_AF2_LASTROUND 1     // (the partly filled last round of the MSA kernels shared out, same bytes)
#endif
#ifndef LF_AF2_MSA90
#define LF_AF2_MSA90 1      // (--approx arithmetic; scored on 81 complexes, four seeds: FASTER.md)
#endif

namespace msa90 {

// Scales for ColAttn E4M3 qkvg8 (power-of-two exact; Q*K*1*1 <= ~3200 << 65504, P8=8 * COL_SV=0.25 * N=508 = 1016 << 65504)
constexpr float COL_SQ = 1.f, COL_SK = 1.f, COL_SV = 0.25f, COL_SG = 16.f;
constexpr float OUT_E8_SCALE = 16.f;
constexpr float W8_HACC_TGT = 1.f;  // max(|W8|) <= 1.f (6 normal E4M3 exps) -> XN(16)*W(1)*256 <= ~4k << 65504

struct QkvgE8Params {
  CUtensorMap tm_x;         // xn8 [rows][256] e4m3 (used when !DO_LN)
  CUtensorMap tm_w;         // W [1024 n][256 k] e4m3 (max <= 1.f), 128B swizzle
  const __nv_bfloat16* msa; // [rows][256] bf16 (used when DO_LN)
  const float* lnS;
  const float* lnO;
  const float* gb;          // [256] gate bias (cols 768..1023)
  uint8_t* out;             // RowAttn: [rows][2048] bytes; ColAttn: [rows][1024] bytes
  unsigned* pvOvf;          // overflow sentinel
  float sQ, sK, sV, sG;     // includes w.inv / 16.f
  float gbScale;            // 16.f
  long long rows;
  int tiles;
};

struct QkvgE8PackParams {
  CUtensorMap tm_w;          // W K-major e4m3 [1024 n][256 k]: box {128, 128, 1}, SW128B
  CUtensorMap mv8t;          // kvPack + 8192 as UINT32 {512, 4, rg4 * KT * 8}, box {128, 4, 1}, SWIZZLE_NONE
  const __nv_bfloat16* msa;  // [N, L, 256] bf16
  const float* lnS;          // [256]
  const float* lnO;          // [256]
  const float* gb;           // [256] gate bias
  uint8_t* qg8;              // [N, L, 512] u8: Q8 [0..255], G8 [256..511]
  uint8_t* kvPack;           // [rg4, KT * 8, 16384] u8: K8 [0..8191], V8T [8192..16383]
  unsigned* pvOvf;           // HMNMX2.NAN FP16 accum overflow sentinel
  float sQ, sK, sV, sG, gbScale;
  int N, L, rg4, KT, totalTiles;
};

struct OutLnE8Params {
  CUtensorMap tm_o;         // O e4m3 [rows][256], 128B swizzle
  CUtensorMap tm_w;         // W e4m3 [256 n][256 k] (max <= 1.f), 128B swizzle
  const float* bias;
  __nv_bfloat16* msa;
  const float* lnS;
  const float* lnO;
  uint8_t* xn;              // e4m3 at 16.f ([rows][256] or [L][N][256])
  unsigned* pvOvf;
  float outScale;           // w.inv / OUT_E8_SCALE
  long long rows;
  int tiles;
  int N, L;                 // used when TRANS_MODE != 0
  int full, units;          // tiles in whole rounds, 64-row units in all (set by the launcher)
};

struct ColFlashParams {
  CUtensorMap mq;           // Q: F16 {1024, N, L} SW64 or E8 {1024, N, L} SW32
  CUtensorMap mk;           // K: F16 {1024, N, L} SW64 or E8 {1024, N, L} SW32
  CUtensorMap mv;           // V: F16 {1024, N, L} SW64 or E8 {1024, N, L} NONE
  const void* qkvg;         // base pointer for direct gate loads
  void* out;                // BF16 [L][N][256] (F16) or E8 [L][N][256] (E8)
  unsigned* pvOvf;          // overflow sentinel
  float scoreScale;         // scale * LOG2E (F16) or scale * LOG2E / (COL_SQ * COL_SK) (E8)
  float outScale;           // 1.f / vScale (F16) or OUT_E8_SCALE / (8.f * COL_SV) (E8)
  float invSG;              // 1.f / COL_SG (E8)
  int L, N, heads;
  int qGroups, kTiles, items;
};

// Separate TU launch entrypoints (af2/src/msa_attn90_tu.cu).
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
inline void tu_launchMsaQkvgE8(bool doLn, bool rowLayout, const QkvgE8Params* p, int sms, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void tu_launchMsaQkvgE8Pack(const QkvgE8PackParams* p, int sms, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void tu_launchOutLnE8(int transMode, const OutLnE8Params* p, int sms, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void tu_launchColFlashF16(const ColFlashParams* p, int sms, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void tu_launchColFlashE8(const ColFlashParams* p, int sms, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
#else
void tu_launchMsaQkvgE8(bool doLn, bool rowLayout, const QkvgE8Params* p, int sms, cudaStream_t stream);
void tu_launchMsaQkvgE8Pack(const QkvgE8PackParams* p, int sms, cudaStream_t stream);
void tu_launchOutLnE8(int transMode, const OutLnE8Params* p, int sms, cudaStream_t stream);
void tu_launchColFlashF16(const ColFlashParams* p, int sms, cudaStream_t stream);
void tu_launchColFlashE8(const ColFlashParams* p, int sms, cudaStream_t stream);
#endif

#if !defined(LF_MSA90_TU)

// (H100: up to +10% of the fold at 70 and 200 rows, level at 128, -3 to -11% from 256)
constexpr int MIN_ROWS = 256;
inline bool on() {
  static const bool hw = (LF_AF2_MSA90 != 0) && hopperKernels();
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

struct W8Hacc { const f8m::F8* wt = nullptr; float inv = 1.f; };

// Quantize weight [in][out] half -> K-major e4m3 [out][in] with max <= W8_HACC_TGT (power-of-two exact).
// Warmed in warmStackWeights outside CUDA graph capture!
inline const W8Hacc& weightHacc(const std::string& key, const half* w, int in, int out) {
  static LF_TLS std::map<std::string, W8Hacc> cache;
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
  W8Hacc r{};
  if ((hm & 0x7F800000u) == 0x7F800000u) {
    scale = std::nanf("");
    r.inv = std::nanf("");
  } else {
    float mx; memcpy(&mx, &hm, 4);
    int k = 0;
    if (mx > 0.f) {
      while (mx * ldexpf(1.f, k + 1) <= W8_HACC_TGT) ++k;
      while (mx * ldexpf(1.f, k) > W8_HACC_TGT) --k;
    }
    scale = ldexpf(1.f, k);
    r.inv = ldexpf(1.f, -k);
  }
  f8m::F8* wt = wpool<f8m::F8>((size_t)in * out);
  dim3 g((out + 31) / 32, (in + 31) / 32), b(32, 8);
  f8m::toF8TK<<<g, b, 0, STREAM>>>(w, wt, in, out, scale);
  r.wt = wt;
  return cache[key] = r;
}

inline bool haccOk() { return !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD; }

// RowAttn --fp8: fused LN(msa) + qkvg -> Q8/K8/V16/G8 in fl90::runGated8<32> layout.
inline bool runRowQkvgE8(const __nv_bfloat16* msa, const float* lnS, const float* lnO,
                         const W8Hacc& w8, const float* gateBias, uint8_t* qkvg8,
                         size_t rows, float attnScale, float vScale) {
  if (!on() || !haccOk() || !msa || !qkvg8 || rows == 0 || rows > (size_t)0x7fffffff) return false;
  constexpr float kLog2E = 1.44269504088896340736f;
  QkvgE8Params p{};
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.wt,
                      { 256ull, 1024ull, 1ull }, { 256ull, 1024ull * 256ull },
                      { 128u, 128u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.msa = msa; p.lnS = lnS; p.lnO = lnO; p.gb = gateBias; p.out = qkvg8;
  p.pvOvf = fl90::pvOvfDev();
  fl90::PV_HACC_USED = true;
  const float base = w8.inv / f8m::XN_SCALE;
  p.sQ = base * (attnScale * kLog2E * 0.25f);
  p.sK = base * 4.f;
  p.sV = base * vScale;
  p.sG = base * 16.f;
  p.gbScale = 16.f;
#if LF_AF2_ROWQKVG90
  // The same bytes from 256-row blocks, bulk writes and a shared-out last round (msa_rowqkvg90.h).
  if (rowqkvg90::ready() && ((uintptr_t)qkvg8 & 127u) == 0) {
    rowqkvg90::Params q{};
    q.tm_w = p.tm_w;
    q.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg8,
                        { 2048ull, rows, 1ull }, { 2048ull, rows * 2048ull },
                        { 128u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
    q.msa = msa; q.lnS = lnS; q.lnO = lnO; q.gb = gateBias; q.pvOvf = p.pvOvf;
    q.sQ = p.sQ; q.sK = p.sK; q.sV = p.sV; q.sG = p.sG; q.gbScale = p.gbScale;
    q.rows = (long long)rows;
    q.tiles = (int)((rows + 255) / 256);
    rowqkvg90::launch(&q, smCount(), STREAM);
    CK(cudaGetLastError());
    return true;
  }
#endif
  p.rows = (long long)rows;
  p.tiles = (int)((rows + 191) / 192);
  tu_launchMsaQkvgE8(true, true, &p, smCount(), STREAM);
  CK(cudaGetLastError());
  return true;
}

// RowAttn --fp8 packed: fused LN(msa) + W_qkvg -> qg8 [N, L, 512] + kvPack [rg4, KT*8, 16384] (for V8T=2 streamRows8_4x4!).
inline bool runRowQkvgE8Pack(const __nv_bfloat16* msa, const float* lnS, const float* lnO,
                             const W8Hacc& w8, const float* gateBias,
                             uint8_t* qg8, uint8_t* kvPack, int N, int L, float attnScale) {
  if (!on() || !haccOk() || !msa || !qg8 || !kvPack || N < 4 || L < 64) return false;
  constexpr float kLog2E = 1.44269504088896340736f;
  const int rg4 = (N + 3) / 4, KT = (L + 63) / 64;
  QkvgE8PackParams p{};
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.wt,
                      { 256ull, 1024ull, 1ull }, { 256ull, 1024ull * 256ull },
                      { 128u, 128u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, kvPack + 8192,
                      { 512ull, 4ull, (uint64_t)rg4 * (uint64_t)KT * 8ull }, { 2048ull, 16384ull },
                      { 128u, 4u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.msa = msa; p.lnS = lnS; p.lnO = lnO; p.gb = gateBias;
  p.qg8 = qg8; p.kvPack = kvPack;
  p.pvOvf = fl90::pvOvfDev();
  fl90::PV_HACC_USED = true;
  const float base = w8.inv / f8m::XN_SCALE;
  p.sQ = base * 0.25f * attnScale * kLog2E;
  p.sK = base * 4.f;
  p.sV = base * 0.0625f;
  p.sG = base * 16.f;
  p.gbScale = 16.f;
  p.N = N; p.L = L; p.rg4 = rg4; p.KT = KT; p.totalTiles = rg4 * KT;
#if LF_AF2_ROWQKVG90 && LF_AF2_ROWPACK
  if (rowqkvg90::ready() && ((uintptr_t)qg8 & 127u) == 0 && ((uintptr_t)kvPack & 127u) == 0) {
    rowqkvg90::PackParams q{};
    q.tm_w = p.tm_w;
    q.tm_qg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qg8,
                         { 512ull, (uint64_t)L, (uint64_t)N }, { 512ull, (uint64_t)L * 512ull },
                         { 128u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
    q.mv8t = p.mv8t;
    q.msa = msa; q.lnS = lnS; q.lnO = lnO; q.gb = gateBias;
    q.kvPack = kvPack; q.pvOvf = p.pvOvf;
    q.sQ = p.sQ; q.sK = p.sK; q.sV = p.sV; q.sG = p.sG; q.gbScale = p.gbScale;
    q.N = N; q.L = L; q.rg4 = rg4; q.KT = KT; q.totalTiles = p.totalTiles;
    rowqkvg90::launchPack(&q, smCount(), STREAM);
    CK(cudaGetLastError());
    return true;
  }
#endif
  tu_launchMsaQkvgE8Pack(&p, smCount(), STREAM);
  CK(cudaGetLastError());
  return true;
}

// ColAttn --fp8: xn8 [L*N, 256] -> contiguous Q8/K8/V8/G8 [L*N, 1024].
inline bool runColQkvgE8(const f8m::F8* xn8, const W8Hacc& w8, const float* gateBias,
                         uint8_t* qkvg8, size_t rows) {
  if (!on() || !haccOk() || !xn8 || !qkvg8 || rows == 0 || rows > (size_t)0x7fffffff) return false;
  QkvgE8Params p{};
  p.tm_x = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, xn8,
                      { 256ull, rows, 1ull }, { 256ull, rows * 256ull },
                      { 128u, 192u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.wt,
                      { 256ull, 1024ull, 1ull }, { 256ull, 1024ull * 256ull },
                      { 128u, 128u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gb = gateBias; p.out = qkvg8;
  p.pvOvf = fl90::pvOvfDev();
  fl90::PV_HACC_USED = true;
  const float base = w8.inv / f8m::XN_SCALE;
  p.sQ = base * COL_SQ;
  p.sK = base * COL_SK;
  p.sV = base * COL_SV;
  p.sG = base * COL_SG;
  p.gbScale = COL_SG;
  p.rows = (long long)rows;
  p.tiles = (int)((rows + 191) / 192);
  tu_launchMsaQkvgE8(false, false, &p, smCount(), STREAM);
  CK(cudaGetLastError());
  return true;
}

// Double-buffered E4M3 outLn90: O8 [rows, 256] * W8 [256, 256] + bias + msa -> LN -> xn8.
// transMode: 0 = normal, 1 = transpose xn8 [N,L]->[L,N] (Row->Col), 2 = transpose msa+xn8 from [L,N] O8 (Col->Trans).
inline bool runOutLnE8(const uint8_t* O8, const W8Hacc& w8, const float* bias, __nv_bfloat16* msa,
                       const float* lnS, const float* lnO, f8m::F8* xn8, size_t rows,
                       int transMode = 0, int N = 0, int L = 0) {
  if (!on() || !haccOk() || !O8 || !w8.wt || !bias || !msa || !lnS || !lnO || !xn8 ||
      rows <= 2048 || rows > (size_t)0x7fffffff)
    return false;
  OutLnE8Params p{};
  p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, O8,
                      { 256ull, rows, 1ull }, { 256ull, rows * 256ull },
                      { 128u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.wt,
                      { 256ull, 256ull, 1ull }, { 256ull, 256ull * 256ull },
                      { 128u, 256u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.bias = bias; p.msa = msa; p.lnS = lnS; p.lnO = lnO;
  p.xn = reinterpret_cast<uint8_t*>(xn8);
  p.pvOvf = fl90::pvOvfDev();
  fl90::PV_HACC_USED = true;
  p.outScale = w8.inv / OUT_E8_SCALE;
  p.rows = (long long)rows;
  p.tiles = (int)((rows + 191) / 192);
  p.N = N; p.L = L;
  tu_launchOutLnE8(transMode, &p, smCount(), STREAM);
  CK(cudaGetLastError());
  return true;
}

// 16-bit 2-Q-tile/WG FA3 ping-pong Contiguous Bias-Free Hopper MSA Column Attention.
// V in qkvg is prescaled by vScale (default 2^-5 = 1/32) so PV_HACC never overflows FP16.
inline bool runColFlashF16(const half* qkvg, __nv_bfloat16* out, int L, int N, int heads, float scale, float vScale) {
  if (!on() || !haccOk() || heads != 8 || N < 64 || L < 1) return false;
  constexpr float kLog2E = 1.44269504088896340736f;
  ColFlashParams p{};
  const std::array<uint64_t, 3> dims = { 1024ull, (uint64_t)N, (uint64_t)L };
  const std::array<uint64_t, 2> str  = { 1024ull * 2ull, (uint64_t)N * 1024ull * 2ull };
  p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, str, { 32u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.mk = p.mq;
  p.mv = p.mq;
  p.qkvg = qkvg;
  p.out = out;
  p.pvOvf = fl90::pvOvfDev();
  fl90::PV_HACC_USED = true;
  p.scoreScale = scale * kLog2E;
  p.outScale = 1.f / vScale;
  p.invSG = 1.f;
  p.L = L; p.N = N; p.heads = heads;
  p.qGroups = (N + 511) / 512;
  p.kTiles = (N + 63) / 64;
  p.items = L * heads * p.qGroups;
  tu_launchColFlashF16(&p, smCount(), STREAM);
  CK(cudaGetLastError());
  return true;
}

// FP8 2-Q-tile/WG FA3 ping-pong Contiguous Bias-Free Hopper MSA Column Attention.
inline bool runColFlashE8(const uint8_t* qkvg8, uint8_t* out8, int L, int N, int heads, float scale) {
  if (!on() || !haccOk() || heads != 8 || N < 64 || L < 1) return false;
  constexpr float kLog2E = 1.44269504088896340736f;
  ColFlashParams p{};
  const std::array<uint64_t, 3> dims = { 1024ull, (uint64_t)N, (uint64_t)L };
  const std::array<uint64_t, 2> str  = { 1024ull, (uint64_t)N * 1024ull };
  p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg8, dims, str, { 32u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_32B);
  p.mk = p.mq;
  p.mv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg8, dims, str, { 32u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.qkvg = qkvg8;
  p.out = out8;
  p.pvOvf = fl90::pvOvfDev();
  fl90::PV_HACC_USED = true;
  p.scoreScale = scale * kLog2E / (COL_SQ * COL_SK);
  p.outScale = OUT_E8_SCALE / (8.f * COL_SV);
  p.invSG = 1.f / COL_SG;
  p.L = L; p.N = N; p.heads = heads;
  p.qGroups = (N + 511) / 512;
  p.kTiles = (N + 63) / 64;
  p.items = L * heads * p.qGroups;
  tu_launchColFlashE8(&p, smCount(), STREAM);
  CK(cudaGetLastError());
  return true;
}

#endif  // !LF_MSA90_TU
}  // namespace msa90
