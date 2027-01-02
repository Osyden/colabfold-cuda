// Experimental opt-in Hopper (sm_90a) TF32 WGMMA GQA4 attention for MarinFold (LF_MFOLD_ATTN_TF32_90).
// Active ONLY when FAST && !GEMM16 && D == 64 && heads == 4 * kvHeads (never alters --f32).
#pragma once

#if LF_MFOLD_ATTN_TF32_90

#include <cstddef>
#include <cstdint>

namespace mfold {
namespace attn90 {

constexpr size_t ATTN_TF32_SMEM = 112ULL * 1024ULL;

__global__ void attn90ProbeK(int* out) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  *out = 1;
#else
  *out = 0;
#endif
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint32_t su32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint64_t descSw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) |
         ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgWait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void cpAsync16(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ uint32_t sw128_64x64_off(int row, int col) {
  int half = col >> 5, c32 = col & 31, c4 = (c32 >> 2) ^ (row & 7);
  return (uint32_t)((half * 2048 + row * 32 + (c4 << 2) + (c32 & 3)) * 4);
}
__device__ __forceinline__ float ex2Fast(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float4 transpose4x4Sub(float4 vv, int sub) {
  float s0 = __shfl_xor_sync(0xffffffffu, (sub & 1) ? vv.x : vv.y, 1);
  float s1 = __shfl_xor_sync(0xffffffffu, (sub & 1) ? vv.z : vv.w, 1);
  float a0 = (sub & 1) ? s0 : vv.x, a1 = (sub & 1) ? vv.y : s0;
  float a2 = (sub & 1) ? s1 : vv.z, a3 = (sub & 1) ? vv.w : s1;
  float b0 = __shfl_xor_sync(0xffffffffu, (sub & 2) ? a0 : a2, 2);
  float b1 = __shfl_xor_sync(0xffffffffu, (sub & 2) ? a1 : a3, 2);
  return (sub & 2) ? make_float4(b0, b1, a2, a3) : make_float4(a0, a1, b0, b1);
}
template <int SD> __device__ __forceinline__ void wgmmaTf32N64K8(float (&d)[32], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k8.f32.tf32.tf32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 0, 1, 1;\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
          "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
          "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
          "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
        : "l"(da), "l"(db));
  } else {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k8.f32.tf32.tf32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(da), "l"(db));
  }
}
#endif

__global__ void __launch_bounds__(256, 2)
attnGqa4Tf32Wgmma90K(const float* __restrict__ qkv, const float* __restrict__ K, const float* __restrict__ V,
                     float* __restrict__ out, const int* __restrict__ limit, const int* __restrict__ own,
                     int rows, int heads, int qStride, int kStride, float scale) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int D = 64, GROUP = 4, BM_ROWS = 32, BN = 64;
  constexpr float LOG2E = 1.4426950408889634f;
  const float scaleLog2 = scale * LOG2E;
  extern __shared__ __align__(1024) uint8_t dynSmem[];
  const uint32_t smQ  = su32(dynSmem);
  const uint32_t smK0 = smQ + 32768u;
  const uint32_t smK1 = smK0 + 16384u;
  const uint32_t smVT = smK1 + 16384u;
  const uint32_t smP  = smVT + 16384u;

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int warp = ltid >> 5, lane = ltid & 31, g = lane >> 2, tig = lane & 3;
  const int kh = blockIdx.x;
  const int nBlocks = (rows + BM_ROWS - 1) / BM_ROWS;
  const int row0 = (nBlocks - 1 - (int)blockIdx.y) * BM_ROWS;
  const size_t khOff = (size_t)kh * D;

  int myRowLim = (tid < BM_ROWS && row0 + tid < rows) ? limit[row0 + tid] : 0;
  int myMinLim = (tid < BM_ROWS && row0 + tid < rows) ? myRowLim : 0x7fffffff;
  int maxLim = myRowLim, minLim = myMinLim;
  #pragma unroll
  for (int o = 16; o; o >>= 1) {
    maxLim = max(maxLim, __shfl_xor_sync(0xffffffffu, maxLim, o));
    minLim = min(minLim, __shfl_xor_sync(0xffffffffu, minLim, o));
  }
  __shared__ int sLim[2];
  if (tid == 0) { sLim[0] = maxLim; sLim[1] = minLim; }
  __syncthreads();
  maxLim = sLim[0]; minLim = sLim[1];

  {
    const int qVec0 = tid >> 4, f4 = tid & 15, half = f4 >> 3, c4 = f4 & 7;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
      int qv = qVec0 + it * 16;
      int qWg = qv >> 6, qRowInWg = qv & 63;
      int r = row0 + (qv >> 2), gh = qv & 3;
      int sc4 = c4 ^ (qRowInWg & 7);
      uint32_t dst = smQ + (uint32_t)(qWg * 16384 + half * 8192 + (qRowInWg * 32 + (sc4 << 2)) * 4);
      const float* src = qkv + (size_t)(r < rows ? r : 0) * (size_t)qStride +
                         (size_t)(kh * GROUP + gh) * D + (f4 << 2);
      cpAsync16(dst, src, r < rows);
    }
    cpCommit();
  }

  auto issueK = [&](int k0, uint32_t dstK) {
    const int kr0 = tid >> 4, f4 = tid & 15, half = f4 >> 3, c4 = f4 & 7;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int kr = kr0 + it * 16;
      int sc4 = c4 ^ (kr & 7);
      uint32_t dst = dstK + (uint32_t)(half * 8192 + (kr * 32 + (sc4 << 2)) * 4);
      bool ok = (k0 + kr) < maxLim;
      const float* src = K + (size_t)(ok ? (k0 + kr) : 0) * (size_t)kStride + khOff + (f4 << 2);
      cpAsync16(dst, src, ok);
    }
    cpCommit();
  };

  const int tiles = (maxLim + BN - 1) / BN;
  if (tiles > 0) issueK(0, smK0);

  const int rA_qv = wg * 64 + warp * 16 + g, rB_qv = rA_qv + 8;
  const int rA = row0 + (rA_qv >> 2), rB = row0 + (rB_qv >> 2);
  const int limA = (rA < rows) ? limit[rA] : 0;
  const int limB = (rB < rows) ? limit[rB] : 0;
  const int ownA = (own && rA < rows) ? own[rA] : -1;
  const int ownB = (own && rB < rows) ? own[rB] : -1;

  float o[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;

  const uint64_t daQ0 = descSw128(smQ + (uint32_t)(wg * 16384));
  const uint64_t daQ1 = descSw128(smQ + (uint32_t)(wg * 16384 + 8192));
  const uint64_t daP0 = descSw128(smP + (uint32_t)(wg * 16384));
  const uint64_t daP1 = descSw128(smP + (uint32_t)(wg * 16384 + 8192));
  const uint64_t dbV0 = descSw128(smVT);
  const uint64_t dbV1 = descSw128(smVT + 8192);
  const uint32_t myPOff = (smP - smQ) + (uint32_t)(wg * 16384);
  const uint32_t vtOff = smVT - smQ;
  const int lrA = warp * 16 + g, lrB = lrA + 8;

  cpWait<0>();
  __syncthreads();

  for (int t = 0; t < tiles; ++t) {
    const int k0 = t * BN;
    const uint32_t curK = (t & 1) ? smK1 : smK0;
    const uint32_t nxtK = (t & 1) ? smK0 : smK1;
    const uint64_t dbK0 = descSw128(curK);
    const uint64_t dbK1 = descSw128(curK + 8192);

    float s[32];
    wgFence();
    wgmmaTf32N64K8<0>(s, daQ0, dbK0);         wgmmaTf32N64K8<1>(s, daQ0 + 2, dbK0 + 2);
    wgmmaTf32N64K8<1>(s, daQ0 + 4, dbK0 + 4); wgmmaTf32N64K8<1>(s, daQ0 + 6, dbK0 + 6);
    wgmmaTf32N64K8<1>(s, daQ1, dbK1);         wgmmaTf32N64K8<1>(s, daQ1 + 2, dbK1 + 2);
    wgmmaTf32N64K8<1>(s, daQ1 + 4, dbK1 + 4); wgmmaTf32N64K8<1>(s, daQ1 + 6, dbK1 + 6);
    wgCommit();

    if (t + 1 < tiles) issueK((t + 1) * BN, nxtK);
    {
      const int grp = tid >> 2, sub = tid & 3, vrBlk = grp >> 2, dBlk0 = grp & 3;
      const int vr = vrBlk * 4 + sub;
      const bool ok = (k0 + vr) < maxLim;
      const float* vRow = V + (size_t)(ok ? (k0 + vr) : 0) * (size_t)kStride + khOff;
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        int d0 = (it * 4 + dBlk0) * 4;
        float4 vv = ok ? *reinterpret_cast<const float4*>(vRow + d0) : make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4*>(dynSmem + vtOff + sw128_64x64_off(d0 + sub, vrBlk * 4)) =
            transpose4x4Sub(vv, sub);
      }
    }
    wgWait<0>();

    if (k0 + BN <= minLim) {
      float mxA = fmaxf(s[0], s[1]), mxB = fmaxf(s[2], s[3]);
      #pragma unroll
      for (int j = 1; j < 8; ++j) {
        mxA = fmaxf(mxA, fmaxf(s[4 * j + 0], s[4 * j + 1]));
        mxB = fmaxf(mxB, fmaxf(s[4 * j + 2], s[4 * j + 3]));
      }
      mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
      mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
      mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
      mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
      mxA *= scaleLog2; mxB *= scaleLog2;

      float mNewA = fmaxf(mA, mxA), mNewB = fmaxf(mB, mxB);
      if (__any_sync(0xffffffffu, mNewA != mA || mNewB != mB)) {
        float corrA = (mNewA != mA && mNewA != -INFINITY) ? ex2Fast(mA - mNewA) : 1.f;
        float corrB = (mNewB != mB && mNewB != -INFINITY) ? ex2Fast(mB - mNewB) : 1.f;
        lA *= corrA; lB *= corrB; mA = mNewA; mB = mNewB;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          o[4 * j + 0] *= corrA; o[4 * j + 1] *= corrA;
          o[4 * j + 2] *= corrB; o[4 * j + 3] *= corrB;
        }
      }
      float sumA = 0.f, sumB = 0.f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        float p0 = ex2Fast(fmaf(s[4 * j + 0], scaleLog2, -mA));
        float p1 = ex2Fast(fmaf(s[4 * j + 1], scaleLog2, -mA));
        float p2 = ex2Fast(fmaf(s[4 * j + 2], scaleLog2, -mB));
        float p3 = ex2Fast(fmaf(s[4 * j + 3], scaleLog2, -mB));
        sumA += p0 + p1; sumB += p2 + p3;
        int col = j * 8 + tig * 2;
        *reinterpret_cast<float2*>(dynSmem + myPOff + sw128_64x64_off(lrA, col)) = make_float2(p0, p1);
        *reinterpret_cast<float2*>(dynSmem + myPOff + sw128_64x64_off(lrB, col)) = make_float2(p2, p3);
      }
      sumA += __shfl_xor_sync(0xffffffffu, sumA, 1); sumA += __shfl_xor_sync(0xffffffffu, sumA, 2);
      sumB += __shfl_xor_sync(0xffffffffu, sumB, 1); sumB += __shfl_xor_sync(0xffffffffu, sumB, 2);
      lA += sumA; lB += sumB;
    } else {
      float mxA = -INFINITY, mxB = -INFINITY;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int c0 = k0 + j * 8 + tig * 2, c1 = c0 + 1;
        s[4 * j + 0] = (c0 < limA) ? (s[4 * j + 0] * scaleLog2) : -INFINITY;
        s[4 * j + 1] = (c1 < limA) ? (s[4 * j + 1] * scaleLog2) : -INFINITY;
        s[4 * j + 2] = (c0 < limB) ? (s[4 * j + 2] * scaleLog2) : -INFINITY;
        s[4 * j + 3] = (c1 < limB) ? (s[4 * j + 3] * scaleLog2) : -INFINITY;
        mxA = fmaxf(mxA, fmaxf(s[4 * j + 0], s[4 * j + 1]));
        mxB = fmaxf(mxB, fmaxf(s[4 * j + 2], s[4 * j + 3]));
      }
      mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1)); mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
      mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1)); mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
      float mNewA = fmaxf(mA, mxA), mNewB = fmaxf(mB, mxB);
      float corrA = (mNewA == -INFINITY) ? 1.f : ex2Fast(mA - mNewA);
      float corrB = (mNewB == -INFINITY) ? 1.f : ex2Fast(mB - mNewB);
      lA *= corrA; lB *= corrB; mA = mNewA; mB = mNewB;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[4 * j + 0] *= corrA; o[4 * j + 1] *= corrA;
        o[4 * j + 2] *= corrB; o[4 * j + 3] *= corrB;
      }
      float sumA = 0.f, sumB = 0.f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        float p0 = (s[4 * j + 0] == -INFINITY) ? 0.f : ex2Fast(s[4 * j + 0] - mA);
        float p1 = (s[4 * j + 1] == -INFINITY) ? 0.f : ex2Fast(s[4 * j + 1] - mA);
        float p2 = (s[4 * j + 2] == -INFINITY) ? 0.f : ex2Fast(s[4 * j + 2] - mB);
        float p3 = (s[4 * j + 3] == -INFINITY) ? 0.f : ex2Fast(s[4 * j + 3] - mB);
        sumA += p0 + p1; sumB += p2 + p3;
        int col = j * 8 + tig * 2;
        *reinterpret_cast<float2*>(dynSmem + myPOff + sw128_64x64_off(lrA, col)) = make_float2(p0, p1);
        *reinterpret_cast<float2*>(dynSmem + myPOff + sw128_64x64_off(lrB, col)) = make_float2(p2, p3);
      }
      sumA += __shfl_xor_sync(0xffffffffu, sumA, 1); sumA += __shfl_xor_sync(0xffffffffu, sumA, 2);
      sumB += __shfl_xor_sync(0xffffffffu, sumB, 1); sumB += __shfl_xor_sync(0xffffffffu, sumB, 2);
      lA += sumA; lB += sumB;
    }

    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    wgFence();
    wgmmaTf32N64K8<1>(o, daP0, dbV0);         wgmmaTf32N64K8<1>(o, daP0 + 2, dbV0 + 2);
    wgmmaTf32N64K8<1>(o, daP0 + 4, dbV0 + 4); wgmmaTf32N64K8<1>(o, daP0 + 6, dbV0 + 6);
    wgmmaTf32N64K8<1>(o, daP1, dbV1);         wgmmaTf32N64K8<1>(o, daP1 + 2, dbV1 + 2);
    wgmmaTf32N64K8<1>(o, daP1 + 4, dbV1 + 4); wgmmaTf32N64K8<1>(o, daP1 + 6, dbV1 + 6);
    wgCommit();
    wgWait<0>();
    if (t + 1 < tiles) cpWait<0>();
    __syncthreads();
  }

  if (own != nullptr) {
    const unsigned mask4 = 0x0000000fu << (g * 4);
    if (ownA >= 0) {
      const float* kp = K + (size_t)ownA * (size_t)kStride + khOff;
      const float* vp = V + (size_t)ownA * (size_t)kStride + khOff;
      float dot = 0.f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 q2 = *reinterpret_cast<const float2*>(dynSmem + (uint32_t)(wg * 16384) + sw128_64x64_off(lrA, col));
        dot += q2.x * kp[col] + q2.y * kp[col + 1];
      }
      dot += __shfl_xor_sync(mask4, dot, 1); dot += __shfl_xor_sync(mask4, dot, 2);
      float sc = dot * scaleLog2, mNew = fmaxf(mA, sc);
      float corr = (mNew == -INFINITY) ? 1.f : exp2f(mA - mNew);
      float w = (sc == -INFINITY) ? 0.f : exp2f(sc - mNew);
      lA = lA * corr + w; mA = mNew;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        o[4 * j + 0] = o[4 * j + 0] * corr + w * vp[col];
        o[4 * j + 1] = o[4 * j + 1] * corr + w * vp[col + 1];
      }
    }
    if (ownB >= 0) {
      const float* kp = K + (size_t)ownB * (size_t)kStride + khOff;
      const float* vp = V + (size_t)ownB * (size_t)kStride + khOff;
      float dot = 0.f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 q2 = *reinterpret_cast<const float2*>(dynSmem + (uint32_t)(wg * 16384) + sw128_64x64_off(lrB, col));
        dot += q2.x * kp[col] + q2.y * kp[col + 1];
      }
      dot += __shfl_xor_sync(mask4, dot, 1); dot += __shfl_xor_sync(mask4, dot, 2);
      float sc = dot * scaleLog2, mNew = fmaxf(mB, sc);
      float corr = (mNew == -INFINITY) ? 1.f : exp2f(mB - mNew);
      float w = (sc == -INFINITY) ? 0.f : exp2f(sc - mNew);
      lB = lB * corr + w; mB = mNew;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        o[4 * j + 2] = o[4 * j + 2] * corr + w * vp[col];
        o[4 * j + 3] = o[4 * j + 3] * corr + w * vp[col + 1];
      }
    }
  }

  float invLA = (lA == 0.f) ? 0.f : (1.f / lA), invLB = (lB == 0.f) ? 0.f : (1.f / lB);
  const int hA = kh * GROUP + (rA_qv & 3), hB = kh * GROUP + (rB_qv & 3);
  if (rA < rows) {
    float* op = out + ((size_t)rA * heads + hA) * D + tig * 2;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
      *reinterpret_cast<float2*>(op + j * 8) = make_float2(o[4 * j + 0] * invLA, o[4 * j + 1] * invLA);
  }
  if (rB < rows) {
    float* op = out + ((size_t)rB * heads + hB) * D + tig * 2;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
      *reinterpret_cast<float2*>(op + j * 8) = make_float2(o[4 * j + 2] * invLB, o[4 * j + 3] * invLB);
  }
#else
  (void)qkv; (void)K; (void)V; (void)out; (void)limit; (void)own;
  (void)rows; (void)heads; (void)qStride; (void)kStride; (void)scale;
#endif
}

inline bool available() {
  static LF_TLS bool probed = false, ok = false;
  if (probed) return ok;
  probed = true;
  if (ccOf() != 90 || !fitsSmem(ATTN_TF32_SMEM)) return false;
  int* dOk = nullptr;
  if (devMalloc(&dOk, sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  int hOk = 0;
  attn90ProbeK<<<1, 1, 0, STREAM>>>(dOk);
  cudaError_t e1 = cudaMemcpyAsync(&hOk, dOk, sizeof(int), cudaMemcpyDeviceToHost, STREAM);
  cudaError_t e2 = cudaStreamSynchronize(STREAM);
  (void)lfFree(dOk);
  if (e1 != cudaSuccess || e2 != cudaSuccess || hOk != 1) { (void)cudaGetLastError(); return false; }
  if (cudaFuncSetAttribute(attnGqa4Tf32Wgmma90K, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           (int)ATTN_TF32_SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  ok = true;
  return true;
}

inline bool tryAttn(const float* qkv, const float* K, const float* V, float* out,
                    const int* limit, const int* own, int rows, int heads, int kvHeads, int D,
                    int qStride, int kStride, float scale) {
  if (!FAST || GEMM16 || rows <= 0 || D != 64 || heads != 4 * kvHeads || !available()) return false;
  if (((qStride | kStride) & 3) != 0) return false;
  if ((((uintptr_t)qkv | (uintptr_t)K | (uintptr_t)V | (uintptr_t)out) & 15u) != 0) return false;
  attnGqa4Tf32Wgmma90K<<<dim3(kvHeads, (unsigned)((rows + 31) / 32)), 256, ATTN_TF32_SMEM, STREAM>>>(
      qkv, K, V, out, limit, own, rows, heads, qStride, kStride, scale);
  return true;
}

}  // namespace attn90
}  // namespace mfold

#endif  // LF_MFOLD_ATTN_TF32_90
