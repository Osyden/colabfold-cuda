// Opt-in zero-extra-VRAM Hopper (sm_90a) FFN + TN linear fast path for MarinFold Qwen3 (LF_MFOLD_FFN90).
//
// Components (active ONLY when FAST && !GEMM16; never alters --f32):
//   1. Zero-extra-VRAM M.hostOnly streaming pack (registerHostOnly + prepareWeights):
//      Marks blocks/*/mlpUp, qkv, attnOut as hostOnly before M.load(), then streams them from
//      disk/mmap through 3x 8 MiB pinned/device staging buffers directly into one compact GPU
//      arena (4.22 GB replacing M.slab's 4.22 GB -> +0 B weight VRAM, -394 MB net peak VRAM at
//      L=2000 by eliminating mfold.mlp scratch!).
//   2. swigluTma90K: Hopper sm_90a TMA + warp-specialized persistent WGMMA TF32 fused mlpUp +
//      SwiGLU (BM=128, BN=256 = 128 gate + 128 up, BK=32, 4 stages, 384 threads, 40/232 regs,
//      0 spills, hardware tanh.approx.f32 SiLU).
//   3. tryGemmTn90: K-major transposed cublasLt TF32 GEMM for qkv and attnOut on sm_90a.
//   4. addRmsNormVec4K: float4-vectorized fused add + RMSNorm for TF32 (16B-aligned C);
//      --f32 keeps 0-ULP addRmsNormF32K.
//
// Cleanup: FORGET_HOOKS frees the packed arena, workspace, and every cached cublasLt plan
// (destroying op/a/b/c handles on both partial creation failure and forget).
#pragma once

#if LF_MFOLD_FFN90

#include <cublasLt.h>
#include <cuda.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace mfold {
namespace ffn90 {

// ----------------------------------------------------------------------------- Vectorized float4 add+RMSNorm (TF32)
__global__ void addRmsNormVec4K(float* __restrict__ x, const float* __restrict__ d, float* __restrict__ y,
                                const float* __restrict__ scale, int C, float eps) {
  const int r = blockIdx.x;
  float4* xr = reinterpret_cast<float4*>(x + (size_t)r * (size_t)C);
  const float4* dr = reinterpret_cast<const float4*>(d + (size_t)r * (size_t)C);
  float4* yr = reinterpret_cast<float4*>(y + (size_t)r * (size_t)C);
  const float4* sc = reinterpret_cast<const float4*>(scale);
  const int C4 = C >> 2;
  constexpr int REG_V4 = 2;
  float4 cached[REG_V4];
  float sum = 0.f;
  #pragma unroll
  for (int i = 0; i < REG_V4; ++i) {
    int idx = threadIdx.x + i * blockDim.x;
    if (idx < C4) {
      float4 a = xr[idx], b = dr[idx];
      float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
      xr[idx] = cached[i] = v;
      sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  }
  for (int idx = threadIdx.x + REG_V4 * blockDim.x; idx < C4; idx += blockDim.x) {
    float4 a = xr[idx], b = dr[idx];
    float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    xr[idx] = v;
    sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  __shared__ float red[32];
  for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x + 31) / 32 ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (!threadIdx.x) red[0] = rsqrtf(v / (float)C + eps);
  }
  __syncthreads();
  const float inv = red[0];
  #pragma unroll
  for (int i = 0; i < REG_V4; ++i) {
    int idx = threadIdx.x + i * blockDim.x;
    if (idx < C4) {
      float4 s = sc[idx], v = cached[i];
      yr[idx] = make_float4(v.x * inv * s.x, v.y * inv * s.y, v.z * inv * s.z, v.w * inv * s.w);
    }
  }
  for (int idx = threadIdx.x + REG_V4 * blockDim.x; idx < C4; idx += blockDim.x) {
    float4 s = sc[idx], v = xr[idx];
    yr[idx] = make_float4(v.x * inv * s.x, v.y * inv * s.y, v.z * inv * s.z, v.w * inv * s.w);
  }
}

// ----------------------------------------------------------------------------- Chunked coalesced pack/transpose kernels
// Coalesced 32x32 tiled scatter of row slice [k0, k0 + kRows) of W_mlpUp [K, 2*I]
// into K-major packed Wp [2*I, K] grouped by BN_OUT=128 (gate 0..127, up 128..255).
__global__ void packMlpUp128ChunkK(const float* __restrict__ src, float* __restrict__ Wp,
                                   int k0, int kRows, int K, int I) {
  __shared__ float tile[32][33];
  const int c = blockIdx.x * 32 + threadIdx.x;
  const int lk = blockIdx.y * 32 + threadIdx.y;
  const int N = 2 * I;
  if (c < N && lk < kRows) tile[threadIdx.y][threadIdx.x] = src[(size_t)lk * (size_t)N + (size_t)c];
  __syncthreads();
  const int tk = blockIdx.y * 32 + threadIdx.x;
  const int tc = blockIdx.x * 32 + threadIdx.y;
  if (tk < kRows && tc < N) {
    int outRow;
    if (tc < I) {
      int bn = tc >> 7, rem = tc & 127;
      outRow = (bn << 8) + rem;
    } else {
      int u = tc - I;
      int bn = u >> 7, rem = u & 127;
      outRow = (bn << 8) + 128 + rem;
    }
    Wp[(size_t)outRow * (size_t)K + (size_t)(k0 + tk)] = tile[threadIdx.x][threadIdx.y];
  }
}

// Coalesced 32x32 tiled transpose of row slice [k0, k0 + kRows) of W[K, N] -> Wt[N, K].
__global__ void transpose2DChunkK(const float* __restrict__ src, float* __restrict__ Wt,
                                  int k0, int kRows, int K, int N) {
  __shared__ float tile[32][33];
  const int c = blockIdx.x * 32 + threadIdx.x;
  const int lk = blockIdx.y * 32 + threadIdx.y;
  if (c < N && lk < kRows) tile[threadIdx.y][threadIdx.x] = src[(size_t)lk * (size_t)N + (size_t)c];
  __syncthreads();
  const int tk = blockIdx.y * 32 + threadIdx.x;
  const int tc = blockIdx.x * 32 + threadIdx.y;
  if (tk < kRows && tc < N) Wt[(size_t)tc * (size_t)K + (size_t)(k0 + tk)] = tile[threadIdx.x][threadIdx.y];
}

// Fallback SwiGLU for BN_OUT=128 grouped K-major mlpUp output (gate 0..127, up 128..255 per 256-col block).
// Used only when hostOnly packed mlpUp is active and TMA launch is refused/unavailable.
__global__ void swigluGrouped128K(const float* __restrict__ mlp, float* __restrict__ gate, size_t rows, int I) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)I) return;
  size_t r = t / (size_t)I;
  int c = (int)(t - r * (size_t)I);
  int bn = c >> 7, rem = c & 127;
  const float* row = mlp + r * (size_t)(2 * I) + (size_t)(bn << 8);
  float a = row[rem];
  gate[t] = (a / (1.f + expf(-a))) * row[128 + rem];
}

// Runtime probe proving the active cubin was compiled with __CUDA_ARCH_FEAT_SM90_ALL (sm_90a).
__global__ void sm90aProbeK(int* out) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  *out = 1;
#else
  *out = 0;
#endif
}

// ----------------------------------------------------------------------------- Hopper TMA + WGMMA SwiGLU kernel
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint32_t su32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint64_t descSw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) |
         ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgFence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgWait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void barInit(uint64_t* b, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su32(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void barArrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n"
               :: "r"(su32(b)) : "memory");
}
__device__ __forceinline__ void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barWait(uint64_t* b, uint32_t phase) {
  asm volatile(
      "{\n .reg .pred p;\n"
      "LAB_W_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000;\n"
      "@!p bra LAB_W_%=;\n}\n"
      :: "r"(su32(b)), "r"(phase) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(su32(bar)), "r"(c0), "r"(c1) : "memory");
}
template <int REGS> __device__ __forceinline__ void regDec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(REGS));
}
template <int REGS> __device__ __forceinline__ void regInc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(REGS));
}
__device__ __forceinline__ void wgBarSync(int cwg) {
  if (cwg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
  else          asm volatile("bar.sync 2, 128;\n" ::: "memory");
}
__device__ __forceinline__ float fastSiluF(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(0.5f * x));
  return x * (0.5f * t + 0.5f);
}
template <int SD> __device__ __forceinline__ void wgmmaTf32N256K8(float (&d)[128], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n256k8.f32.tf32.tf32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
        "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
        "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
        "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, "
        "%128, %129, 0, 1, 1;\n"
        : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
          "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
          "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
          "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
          "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
          "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
          "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
          "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
          "=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),
          "=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),
          "=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),
          "=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]),
          "=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99]),"=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103]),
          "=f"(d[104]),"=f"(d[105]),"=f"(d[106]),"=f"(d[107]),"=f"(d[108]),"=f"(d[109]),"=f"(d[110]),"=f"(d[111]),
          "=f"(d[112]),"=f"(d[113]),"=f"(d[114]),"=f"(d[115]),"=f"(d[116]),"=f"(d[117]),"=f"(d[118]),"=f"(d[119]),
          "=f"(d[120]),"=f"(d[121]),"=f"(d[122]),"=f"(d[123]),"=f"(d[124]),"=f"(d[125]),"=f"(d[126]),"=f"(d[127])
        : "l"(da), "l"(db));
  } else {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n256k8.f32.tf32.tf32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
        "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
        "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
        "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, "
        "%128, %129, 1, 1, 1;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
          "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
          "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
          "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
          "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
          "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
          "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
          "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
          "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
          "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
          "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
          "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
          "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
        : "l"(da), "l"(db));
  }
}
#endif

constexpr size_t SWIGLU90_SMEM = 4ULL * (128ULL + 256ULL) * 32ULL * sizeof(float) + 1024ULL;

__global__ void __launch_bounds__(384, 1)
swigluTma90K(const __grid_constant__ CUtensorMap mA,
             const __grid_constant__ CUtensorMap mB,
             float* __restrict__ gate, int rows, int K, int I) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int STAGES = 4, BM = 128, BN_OUT = 128, BN = 256, BK = 32, GROUP_M = 8;
  constexpr uint32_t SA_B = BM * BK * 4u, SB_B = BN * BK * 4u, STAGE_B = SA_B + SB_B;
  extern __shared__ __align__(1024) uint8_t dynSmem[];
  uint64_t* fullBar = reinterpret_cast<uint64_t*>(dynSmem + STAGES * STAGE_B);
  uint64_t* emptyBar = fullBar + STAGES;

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      barInit(&fullBar[s], 1);
      barInit(&emptyBar[s], 2);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  const int mTiles = (rows + BM - 1) / BM;
  const int nTiles = I / BN_OUT;
  const int totalTiles = mTiles * nTiles;
  const int kbTotal = K / BK;

  auto tileCoords = [&](int tileIdx, int& bm, int& bn) {
    const int groupBlocks = GROUP_M * nTiles;
    const int grp = tileIdx / groupBlocks;
    const int firstM = grp * GROUP_M;
    const int gm = min(GROUP_M, mTiles - firstM);
    const int rem = tileIdx - grp * groupBlocks;
    bm = firstM + (rem % gm);
    bn = rem / gm;
  };

  if (wg == 0) {
    regDec<40>();
    if (tid == 0) {
      const uint32_t smBase = su32(dynSmem);
      int stage = 0;
      uint32_t emptyPhase = 1;
      int issued = 0;
      for (int tile = blockIdx.x; tile < totalTiles; tile += gridDim.x) {
        int bm, bn;
        tileCoords(tile, bm, bn);
        const int row0 = bm * BM, wRow0 = bn * BN;
        for (int kb = 0; kb < kbTotal; ++kb) {
          if (issued >= STAGES) barWait(&emptyBar[stage], emptyPhase);
          uint32_t dst = smBase + (uint32_t)stage * STAGE_B;
          barExpect(&fullBar[stage], STAGE_B);
          tma2(dst, &mA, &fullBar[stage], kb * BK, row0);
          tma2(dst + SA_B, &mB, &fullBar[stage], kb * BK, wRow0);
          ++issued;
          if (++stage == STAGES) { stage = 0; emptyPhase ^= 1u; }
        }
      }
    }
  } else {
    regInc<232>();
    const int cwg = wg - 1;
    const int warp = ltid >> 5, lane = ltid & 31, g = lane >> 2, tig = lane & 3;
    const uint32_t smBase = su32(dynSmem);
    const uint32_t wgAOff = (uint32_t)(cwg * 64 * BK * 4);
    const uint32_t wgBOff = SA_B;

    int stage = 0;
    uint32_t fullPhase = 0;
    auto adv = [&]() { if (++stage == STAGES) { stage = 0; fullPhase ^= 1u; } };

    for (int tile = blockIdx.x; tile < totalTiles; tile += gridDim.x) {
      int bm, bn;
      tileCoords(tile, bm, bn);
      const int row0 = bm * BM, col0 = bn * BN_OUT;
      float d[128];

      int prevSt = stage;
      barWait(&fullBar[stage], fullPhase);
      {
        uint32_t base = smBase + (uint32_t)stage * STAGE_B;
        uint64_t da = descSw128(base + wgAOff), db = descSw128(base + wgBOff);
        wgFence();
        wgmmaTf32N256K8<0>(d, da, db);
        wgmmaTf32N256K8<1>(d, da + 2, db + 2);
        wgmmaTf32N256K8<1>(d, da + 4, db + 4);
        wgmmaTf32N256K8<1>(d, da + 6, db + 6);
        wgCommit();
      }
      adv();

      for (int kb = 1; kb < kbTotal; ++kb) {
        int curSt = stage;
        barWait(&fullBar[curSt], fullPhase);
        uint32_t base = smBase + (uint32_t)curSt * STAGE_B;
        uint64_t da = descSw128(base + wgAOff), db = descSw128(base + wgBOff);
        wgFence();
        wgmmaTf32N256K8<1>(d, da, db);
        wgmmaTf32N256K8<1>(d, da + 2, db + 2);
        wgmmaTf32N256K8<1>(d, da + 4, db + 4);
        wgmmaTf32N256K8<1>(d, da + 6, db + 6);
        wgCommit();
        wgWait<1>();
        wgBarSync(cwg);
        if (ltid == 0) barArrive(&emptyBar[prevSt]);
        prevSt = curSt;
        adv();
      }
      wgWait<0>();
      wgBarSync(cwg);
      if (ltid == 0) barArrive(&emptyBar[prevSt]);

      const int r0 = row0 + cwg * 64 + warp * 16 + g;
      const int r1 = r0 + 8;
      const bool v0 = r0 < rows, v1 = r1 < rows;
      float* out0 = gate + (size_t)r0 * (size_t)I + col0 + 2 * tig;
      float* out1 = gate + (size_t)r1 * (size_t)I + col0 + 2 * tig;
      #pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        float g0 = d[4 * nb + 0], g1 = d[4 * nb + 1], g2 = d[4 * nb + 2], g3 = d[4 * nb + 3];
        float u0 = d[64 + 4 * nb + 0], u1 = d[64 + 4 * nb + 1], u2 = d[64 + 4 * nb + 2], u3 = d[64 + 4 * nb + 3];
        float y0 = fastSiluF(g0) * u0;
        float y1 = fastSiluF(g1) * u1;
        float y2 = fastSiluF(g2) * u2;
        float y3 = fastSiluF(g3) * u3;
        if (v0) *reinterpret_cast<float2*>(out0 + 8 * nb) = make_float2(y0, y1);
        if (v1) *reinterpret_cast<float2*>(out1 + 8 * nb) = make_float2(y2, y3);
      }
    }
  }
#else
  (void)mA; (void)mB; (void)gate; (void)rows; (void)K; (void)I;
#endif
}

// ----------------------------------------------------------------------------- Host TMA, streaming arena & plan cache
using TmaEncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                                 const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                                 const cuuint32_t*, CUtensorMapInterleave,
                                 CUtensorMapSwizzle, CUtensorMapL2promotion,
                                 CUtensorMapFloatOOBfill);

inline TmaEncodeFn resolveTmaEncoder() {
  static const TmaEncodeFn fn = []() -> TmaEncodeFn {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !p) {
      (void)cudaGetLastError();
      return nullptr;
    }
    return reinterpret_cast<TmaEncodeFn>(p);
#else
    return nullptr;
#endif
  }();
  return fn;
}

inline bool encodeMap2F32(CUtensorMap& m, const float* ptr, uint64_t cols, uint64_t rows,
                          uint32_t boxCols, uint32_t boxRows) {
  TmaEncodeFn fn = resolveTmaEncoder();
  if (!fn) return false;
  if (((uintptr_t)ptr & 15u) != 0 || ((cols * sizeof(float)) & 15u) != 0) return false;
  const cuuint64_t dims[2] = {cols, rows};
  const cuuint64_t strides[1] = {cols * sizeof(float)};
  const cuuint32_t box[2] = {boxCols, boxRows};
  const cuuint32_t es[2] = {1u, 1u};
  CUresult r = fn(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2u, const_cast<float*>(ptr),
                  dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

struct LayerPacked {
  const float* qkvT = nullptr;      // [qkvCols, K]
  const float* attnOutT = nullptr;  // [K, heads*D]
  const float* mlpUp = nullptr;     // [2*I, K] grouped by 128
  CUtensorMap mlpUpMap{};
  bool hasMlpUpMap = false;
  int K = 0, I = 0, qkvCols = 0, attnIn = 0;
};

struct PackedMlpEntry {
  float* ptr = nullptr;
  CUtensorMap map{};
  int K = 0, I = 0;
  bool ok = false;
};

struct LtTnPlan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  cublasLtMatmulAlgo_t algo{};
  size_t wsBytes = 0;
  bool ok = false;
};

inline void destroyLtPlan(LtTnPlan& p) {
  if (p.c) { (void)cublasLtMatrixLayoutDestroy(p.c); p.c = nullptr; }
  if (p.b) { (void)cublasLtMatrixLayoutDestroy(p.b); p.b = nullptr; }
  if (p.a) { (void)cublasLtMatrixLayoutDestroy(p.a); p.a = nullptr; }
  if (p.op) { (void)cublasLtMatmulDescDestroy(p.op); p.op = nullptr; }
  p.wsBytes = 0;
  p.ok = false;
}

struct State {
  bool probed = false;
  bool sm90aOk = false;
  int sms = 0;
  bool hookAdded = false;
  bool prepared = false;
  bool forceNoLtPlan = false;   // test hook for forced cublasLt no-plan fallback
  bool forceRefuseTma = false;  // test hook for forced TMA-refusal fallback
  void* arena = nullptr;
  size_t arenaBytes = 0;
  std::vector<LayerPacked> layers;
  std::map<const float*, PackedMlpEntry> mlpPack;  // on-demand fallback for harnesses without registerHostOnly
  std::map<std::tuple<int, int, int, int>, LtTnPlan> ltPlans;
  void* ltWs = nullptr;
  size_t ltWsBytes = 0;
};

inline State& st() {
  static LF_TLS State s;
  return s;
}

inline void ensureForgetHook(State& s) {
  if (s.hookAdded) return;
  FORGET_HOOKS.push_back([] {
    State& x = st();
    if (x.arena) { CK(lfFree(x.arena)); x.arena = nullptr; x.arenaBytes = 0; }
    x.layers.clear();
    x.prepared = false;
    for (auto& kv : x.mlpPack) if (kv.second.ptr) CK(lfFree(kv.second.ptr));
    x.mlpPack.clear();
    for (auto& kv : x.ltPlans) destroyLtPlan(kv.second);
    x.ltPlans.clear();
    if (x.ltWs) { CK(lfFree(x.ltWs)); x.ltWs = nullptr; x.ltWsBytes = 0; }
  });
  s.hookAdded = true;
}

inline bool sm90aAvailable() {
  State& s = st();
  if (s.probed) return s.sm90aOk;
  s.probed = true;
  if (ccOf() != 90 || !fitsSmem(SWIGLU90_SMEM) || !resolveTmaEncoder()) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&s.sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || s.sms <= 0) {
    (void)cudaGetLastError();
    return false;
  }
  int* dOk = nullptr;
  if (devMalloc(&dOk, sizeof(int)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  int hOk = 0;
  sm90aProbeK<<<1, 1, 0, STREAM>>>(dOk);
  cudaError_t e1 = cudaMemcpyAsync(&hOk, dOk, sizeof(int), cudaMemcpyDeviceToHost, STREAM);
  cudaError_t e2 = cudaStreamSynchronize(STREAM);
  (void)lfFree(dOk);
  if (e1 != cudaSuccess || e2 != cudaSuccess || hOk != 1) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(swigluTma90K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SWIGLU90_SMEM) !=
      cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  s.sm90aOk = true;
  return true;
}

inline bool hasMemHeadroom(size_t needBytes) {
  size_t freeB = 0, totalB = 0;
  deviceMemInfo(&freeB, &totalB);
  constexpr size_t kMinHeadroom = (size_t)1 << 30;
  return freeB > needBytes + kMinHeadroom;
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline bool isPackedLinearKey(const std::string& name) {
  static const char* kPref = "f/mfold/blocks/";
  if (name.rfind(kPref, 0) != 0) return false;
  size_t slash = name.find('/', strlen(kPref));
  if (slash == std::string::npos) return false;
  std::string leaf = name.substr(slash + 1);
  return leaf == "qkv" || leaf == "attnOut" || leaf == "mlpUp";
}

// Register blocks/*/qkv, attnOut, mlpUp in M.hostOnly before M.load(weights) so the unpacked
// 4.22 GB copies are never uploaded to M.slab alongside our packed GPU arena (0 extra weight VRAM).
inline int registerHostOnly(const std::string& weightsDir) {
  if (!FAST || GEMM16 || !sm90aAvailable()) return 0;
  std::ifstream idx(weightsDir + "/model.idx");
  if (!idx) return 0;
  int hidden = 0, inter = 0, layers = 0;
  std::vector<std::string> keys;
  std::string line;
  while (std::getline(idx, line)) {
    if (line.empty()) continue;
    std::istringstream in(line);
    char kind = 0;
    std::string name;
    if (line[0] == 'm') {
      double val = 0;
      if (in >> kind >> name >> val) {
        if (name == "meta/hidden") hidden = (int)val;
        else if (name == "meta/inter") inter = (int)val;
        else if (name == "meta/layers") layers = (int)val;
      }
    } else if (line[0] == 't') {
      if ((in >> kind >> name) && kind == 't' && isPackedLinearKey(name)) keys.push_back(std::move(name));
    }
  }
  if (layers <= 0 || hidden < 32 || (hidden & 31) != 0 || inter < 128 || (inter & 127) != 0) return 0;
  for (const auto& k : keys) M.hostOnly.insert(k);
  return (int)keys.size();
}

// Stream hostOnly qkv, attnOut, mlpUp directly from disk/mmap through 3x 8 MiB pinned+device
// staging buffers into one compact packed/transposed GPU arena (zero extra weight VRAM).
inline void prepareWeights(int layers, int hidden, int heads, int kvHeads, int headDim, int inter) {
  State& s = st();
  if (s.prepared) return;
  if (!FAST || GEMM16 || M.hostOnly.empty() || !sm90aAvailable()) return;
  ensureForgetHook(s);

  const int qkvCols = (heads + 2 * kvHeads) * headDim;
  const int attnIn = heads * headDim;
  struct Slot {
    size_t off;
    std::string key;
    int K, N, kind;  // kind: 0=qkv(T), 1=attnOut(T), 2=mlpUp(pack128)
  };
  std::vector<Slot> slots;
  slots.reserve((size_t)layers * 3);
  size_t totalBytes = 0;
  auto addSlot = [&](int l, const char* leaf, int K, int N, int kind) {
    std::string key = "f/mfold/blocks/" + std::to_string(l) + "/" + leaf;
    auto it = M.index.find(key);
    if (it == M.index.end() || it->second.length != (size_t)K * (size_t)N) {
      fprintf(stderr, "mfold ffn90: missing or mismatched weight %s\n", key.c_str());
      lfExit(1);
    }
    slots.push_back({totalBytes, std::move(key), K, N, kind});
    totalBytes += align256((size_t)K * (size_t)N * sizeof(float));
  };
  for (int l = 0; l < layers; ++l) {
    addSlot(l, "qkv", hidden, qkvCols, 0);
    addSlot(l, "attnOut", attnIn, hidden, 1);
    addSlot(l, "mlpUp", hidden, 2 * inter, 2);
  }

  CK(devMalloc(&s.arena, totalBytes));
  s.arenaBytes = totalBytes;
  s.layers.assign(layers, LayerPacked{});

  constexpr int NB = 3;
  constexpr int THREADS = 3;
  constexpr size_t CH_ELEMS = (size_t)2u << 20;  // 2M floats = 8 MiB per staging buffer
  constexpr size_t CH_BYTES = CH_ELEMS * sizeof(float);

  struct StageGuard {
    float* h[NB] = {};
    float* d[NB] = {};
    cudaEvent_t ev[NB] = {};
    bool active = false;
    ~StageGuard() {
      if (active) (void)cudaStreamSynchronize(STREAM);
      for (int b = 0; b < NB; ++b) {
        if (ev[b]) (void)cudaEventDestroy(ev[b]);
        if (h[b]) (void)cudaFreeHost(h[b]);
        if (d[b]) (void)lfFree(d[b]);
      }
    }
  } sg;

  for (int b = 0; b < NB; ++b) {
    CK(cudaHostAlloc(&sg.h[b], CH_BYTES, cudaHostAllocDefault));
    CK(devMalloc(&sg.d[b], CH_BYTES));
    CK(cudaEventCreateWithFlags(&sg.ev[b], cudaEventDisableTiming));
  }
  sg.active = true;

  size_t chunkIdx = 0;
  for (size_t si = 0; si < slots.size(); ++si) {
    const Slot& sl = slots[si];
    const Entry& e = M.at(sl.key);
    const Segment& seg = M.segs[e.seg];
    const bool usePread = !seg.bundle && !seg.data;
    const char* memSrc = nullptr;
    if (!usePread) {
      memSrc = reinterpret_cast<const char*>(seg.bundle ? M.f(sl.key) : (seg.data + e.offset));
    }
    const int fd = seg.fd;
    const size_t baseByteOff = e.offset * sizeof(float);
    float* dst = reinterpret_cast<float*>(static_cast<char*>(s.arena) + sl.off);

    const int maxRowsPerChunk = std::max(1, (int)(CH_ELEMS / (size_t)sl.N));
    for (int k0 = 0; k0 < sl.K; k0 += maxRowsPerChunk, ++chunkIdx) {
      const int b = (int)(chunkIdx % NB);
      if (chunkIdx >= (size_t)NB) CK(cudaEventSynchronize(sg.ev[b]));
      const int kRows = std::min(maxRowsPerChunk, sl.K - k0);
      const size_t elemOff = (size_t)k0 * (size_t)sl.N;
      const size_t chunkElems = (size_t)kRows * (size_t)sl.N;
      const size_t chunkBytes = chunkElems * sizeof(float);
      const size_t per = (chunkBytes + THREADS - 1) / THREADS;
      char* hBase = reinterpret_cast<char*>(sg.h[b]);
      std::atomic<bool> readOk{true};
      auto fillPart = [usePread, memSrc, fd, baseByteOff, elemOff, hBase, per, chunkBytes, &readOk](int t) noexcept {
        const size_t lo = (size_t)t * per;
        if (lo >= chunkBytes) return;
        const size_t len = std::min(per, chunkBytes - lo);
        if (!usePread) {
          memcpy(hBase + lo, memSrc + elemOff * sizeof(float) + lo, len);
          return;
        }
        const off_t fileBase = (off_t)(baseByteOff + elemOff * sizeof(float) + lo);
        for (size_t got = 0; got < len;) {
          ssize_t r = pread(fd, hBase + lo + got, len - got, fileBase + (off_t)got);
          if (r < 0 && errno == EINTR) continue;
          if (r <= 0) { readOk.store(false, std::memory_order_relaxed); return; }
          got += (size_t)r;
        }
      };
      std::thread workers[THREADS - 1];
      int next = 1;
      for (; next < THREADS && (size_t)next * per < chunkBytes; ++next) {
        try { workers[next - 1] = std::thread(fillPart, next); }
        catch (...) { break; }
      }
      fillPart(0);
      for (; next < THREADS; ++next) fillPart(next);
      for (auto& th : workers) if (th.joinable()) th.join();
      if (!readOk.load(std::memory_order_relaxed)) {
        fprintf(stderr, "mfold ffn90: failed reading weight %s\n", sl.key.c_str());
        lfExit(1);
      }
      CK(cudaMemcpyAsync(sg.d[b], sg.h[b], chunkBytes, cudaMemcpyHostToDevice, STREAM));
      dim3 gr((unsigned)((sl.N + 31) / 32), (unsigned)((kRows + 31) / 32));
      if (sl.kind == 2) {
        packMlpUp128ChunkK<<<gr, dim3(32, 32), 0, STREAM>>>(sg.d[b], dst, k0, kRows, sl.K, inter);
      } else {
        transpose2DChunkK<<<gr, dim3(32, 32), 0, STREAM>>>(sg.d[b], dst, k0, kRows, sl.K, sl.N);
      }
      CK(cudaEventRecord(sg.ev[b], STREAM));
    }

    const int l = (int)(si / 3);
    if (sl.kind == 0) { s.layers[l].qkvT = dst; s.layers[l].K = sl.K; s.layers[l].qkvCols = sl.N; }
    else if (sl.kind == 1) { s.layers[l].attnOutT = dst; s.layers[l].attnIn = sl.K; }
    else {
      s.layers[l].mlpUp = dst;
      s.layers[l].I = inter;
      s.layers[l].hasMlpUpMap = encodeMap2F32(s.layers[l].mlpUpMap, dst, (uint64_t)sl.K, (uint64_t)(2 * inter), 32u, 256u);
    }
  }
  CK(cudaStreamSynchronize(STREAM));
  sg.active = false;
  s.prepared = true;
}

// Launch swigluTma90K given a pre-encoded mB tensor map.
inline bool launchSwigluTma(const float* xn, const CUtensorMap& mB, float* gate, int rows, int K, int I) {
  if (st().forceRefuseTma) return false;
  if (rows <= 0 || K < 32 || (K & 31) != 0 || I < 128 || (I & 127) != 0) return false;
  if ((((uintptr_t)xn | (uintptr_t)gate) & 15u) != 0) return false;
  CUtensorMap mA{};
  if (!encodeMap2F32(mA, xn, (uint64_t)K, (uint64_t)rows, 32u, 128u)) return false;
  const int totalTiles = ((rows + 127) / 128) * (I / 128);
  const int grid = std::min(st().sms, totalTiles);
  swigluTma90K<<<grid, 384, SWIGLU90_SMEM, STREAM>>>(mA, mB, gate, rows, K, I);
  return true;
}

// Direct cublasSgemm TN fallback on an already-transposed GPU weight Wt[N, K].
inline void gemmTnSgemm(const float* X, const float* Wt, float* Y, int rows, int K, int N) {
  const float one = 1.f, zero = 0.f;
  if (GEMM16) {
    CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, N, rows, K, &one, Wt, CUDA_R_32F, K, X, CUDA_R_32F, K,
                    &zero, Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return;
  }
  CB(cublasSgemm(H, CUBLAS_OP_T, CUBLAS_OP_N, N, rows, K, &one, Wt, K, X, K, &zero, Y, N));
}

// Prepared hostOnly layer path (zero extra weight VRAM!).
// Never returns false once s.prepared owns this layer (M.hostOnly dropped mlpUp from M.slab):
// if TMA launch is refused or FAST/GEMM16 disallows it, falls back directly to cublasSgemm TN
// on the prepared packed lp.mlpUp + swigluGrouped128K without touching M.dev.
inline bool tryMlpUpSwigluLayer(int l, const float* xn, float* gate, int rows, int K, int I) {
  const State& s = st();
  if (!s.prepared || l < 0 || l >= (int)s.layers.size()) return false;
  const LayerPacked& lp = s.layers[l];
  if (!lp.mlpUp || lp.K != K || lp.I != I) return false;
  if (rows <= 0) return true;
  if (FAST && !GEMM16 && lp.hasMlpUpMap && launchSwigluTma(xn, lp.mlpUpMap, gate, rows, K, I)) return true;
  float* mlp = scratch<float>("mfold.mlp", (size_t)rows * (size_t)(2 * I));
  gemmTnSgemm(xn, lp.mlpUp, mlp, rows, K, 2 * I);
  swigluGrouped128K<<<blocks((size_t)rows * (size_t)I), 256, 0, STREAM>>>(mlp, gate, (size_t)rows, I);
  return true;
}

// On-demand fallback for standalone tests / --probe / --ids where registerHostOnly was not called.
inline bool tryMlpUpSwiglu(const float* xn, const float* W, float* gate, int rows, int K, int I) {
  if (!FAST || GEMM16) return false;
  if (rows <= 0 || K < 32 || (K & 31) != 0 || I < 128 || (I & 127) != 0) return false;
  if ((((uintptr_t)xn | (uintptr_t)gate) & 15u) != 0) return false;
  if (!sm90aAvailable()) return false;

  State& s = st();
  ensureForgetHook(s);
  auto it = s.mlpPack.find(W);
  if (it == s.mlpPack.end()) {
    PackedMlpEntry ent{};
    ent.K = K;
    ent.I = I;
    const size_t bytes = (size_t)(2 * I) * (size_t)K * sizeof(float);
    if (hasMemHeadroom(bytes) && devMalloc(&ent.ptr, bytes) == cudaSuccess) {
      dim3 gr((unsigned)((2 * I + 31) / 32), (unsigned)((K + 31) / 32));
      packMlpUp128ChunkK<<<gr, dim3(32, 32), 0, STREAM>>>(W, ent.ptr, 0, K, K, I);
      if (encodeMap2F32(ent.map, ent.ptr, (uint64_t)K, (uint64_t)(2 * I), 32u, 256u)) {
        ent.ok = true;
      } else {
        (void)lfFree(ent.ptr);
        ent.ptr = nullptr;
      }
    } else {
      (void)cudaGetLastError();
    }
    it = s.mlpPack.emplace(W, ent).first;
  }
  const PackedMlpEntry& ent = it->second;
  if (!ent.ok || ent.K != K || ent.I != I) return false;
  return launchSwigluTma(xn, ent.map, gate, rows, K, I);
}

// K-major transposed cublasLt TF32 GEMM using prepared hostOnly Wt[N, K].
// Destroys all cublasLt plan handles on partial creation failure and in FORGET_HOOKS.
inline bool tryGemmTn90Ptr(const float* X, const float* Wt, float* Y, int rows, int K, int N) {
  if (!FAST || GEMM16 || ccOf() != 90 || !Wt) return false;
  if (rows <= 0 || K <= 0 || N <= 0) return false;

  State& s = st();
  ensureForgetHook(s);
  if (s.forceNoLtPlan) return false;
  if (!LT) CB(cublasLtCreate(&LT));
  constexpr size_t kMaxWs = (size_t)32 << 20;
  if (!s.ltWs && hasMemHeadroom(kMaxWs)) {
    if (devMalloc(&s.ltWs, kMaxWs) == cudaSuccess) s.ltWsBytes = kMaxWs;
    else (void)cudaGetLastError();
  }

  const int allowCt = (N > K) ? 1 : 0;
  auto key = std::make_tuple(rows, K, N, 2 + allowCt);
  auto pit = s.ltPlans.find(key);
  if (pit == s.ltPlans.end()) {
    LtTnPlan p{};
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&p.a, CUDA_R_32F, (uint64_t)K, (uint64_t)N, (int64_t)K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&p.b, CUDA_R_32F, (uint64_t)K, (uint64_t)rows, (int64_t)K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F, (uint64_t)N, (uint64_t)rows, (int64_t)N) == CUBLAS_STATUS_SUCCESS) {
      cublasLtMatmulPreference_t pref = nullptr;
      if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
        size_t wsLim = s.ltWsBytes;
        (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsLim,
                                                   sizeof(wsLim));
        if (!allowCt) {
          uint32_t redMask = CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_INPLACE;
          (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &redMask,
                                                     sizeof(redMask));
        }
        cublasLtMatmulHeuristicResult_t res[1];
        int got = 0;
        if (cublasLtMatmulAlgoGetHeuristic(LT, p.op, p.a, p.b, p.c, p.c, pref, 1, res, &got) == CUBLAS_STATUS_SUCCESS &&
            got > 0 && res[0].state == CUBLAS_STATUS_SUCCESS && res[0].workspaceSize <= s.ltWsBytes) {
          p.algo = res[0].algo;
          p.wsBytes = res[0].workspaceSize;
          p.ok = true;
        }
        (void)cublasLtMatmulPreferenceDestroy(pref);
      }
    }
    if (!p.ok) destroyLtPlan(p);
    pit = s.ltPlans.emplace(key, p).first;
  }
  const LtTnPlan& p = pit->second;
  if (!p.ok || p.wsBytes > s.ltWsBytes) return false;

  const float one = 1.f, zero = 0.f;
  CB(cublasLtMatmul(LT, p.op, &one, Wt, p.a, X, p.b, &zero, Y, p.c, Y, p.c, &p.algo,
                    p.wsBytes ? s.ltWs : nullptr, p.wsBytes, STREAM));
  return true;
}

// Prepared hostOnly layer path for qkv (kind=0) and attnOut (kind=1).
// Never returns false once s.prepared owns this layer (M.hostOnly dropped qkv/attnOut from M.slab):
// on cublasLt heuristic miss or plan failure, falls back directly to cublasSgemm TN on the
// prepared transposed Wt without touching M.dev.
inline bool tryGemmTn90Layer(int l, int kind, const float* X, float* Y, int rows, int K, int N) {
  const State& s = st();
  if (!s.prepared || l < 0 || l >= (int)s.layers.size()) return false;
  const LayerPacked& lp = s.layers[l];
  const float* wt = (kind == 0) ? lp.qkvT : lp.attnOutT;
  if (!wt) return false;
  if (rows <= 0) return true;
  if (tryGemmTn90Ptr(X, wt, Y, rows, K, N)) return true;
  gemmTnSgemm(X, wt, Y, rows, K, N);
  return true;
}

}  // namespace ffn90
}  // namespace mfold

#endif  // LF_MFOLD_FFN90
