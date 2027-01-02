// Opt-in masked-LM optimizations (--masked-log-probs):
//   bit 0 = M3a (adaptive 4096..8192-tok slab planned before plm.ids + EsmcReplay invalidation)
//   bit 1 = M3c (exact Layer-0 WT+MASK N+1 collapse + final-layer diagonal-only copies collapse)
// Default OFF (0): zero code emitted and 0-line SASS diff.
#pragma once
#ifndef LF_PLM_MASKED_OPT
#define LF_PLM_MASKED_OPT 0
#endif
#if LF_PLM_MASKED_OPT < 0 || LF_PLM_MASKED_OPT > 3
#error "LF_PLM_MASKED_OPT must be in 0..3"
#endif

#if (LF_PLM_MASKED_OPT & 2)
#include <cstddef>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace masked_m3c {
struct CollapsePlan {
  const int* wtCompact;  // [N + 1]: WT tokens [0..N-1], MASK (32) at index N
  const int* maskPos;    // [copies]: device-resident masked position per copy
  int N;                 // wrapped length n + 2
  int copies;            // batch copy count (> 1 when active)
};

__device__ __forceinline__ float m3cToF(float v) { return v; }
__device__ __forceinline__ float m3cToF(__half v) { return __half2float(v); }
__device__ __forceinline__ float m3cToF(__nv_bfloat16 v) { return __bfloat162float(v); }
template <class T> __device__ __forceinline__ T m3cFromF(float v);
template <> __device__ __forceinline__ float m3cFromF<float>(float v) { return v; }
template <> __device__ __forceinline__ __half m3cFromF<__half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ __nv_bfloat16 m3cFromF<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

__global__ void buildWtMaskIdsK(const int* __restrict__ wtTokens, int* __restrict__ wtCompact, int N)
#if LF_OWN(0)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) wtCompact[i] = wtTokens[i];
  else if (i == N) wtCompact[N] = 32;
}
#else
;
#endif

__global__ void fillMaskPosK(int* __restrict__ maskPos, int N, int first, int copies)
#if LF_OWN(0)
{
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < copies) maskPos[r] = min(first + r + 1, N - 2);
}
#else
;
#endif

__global__ void fillWrappedPosK(int* __restrict__ positions, int N, int copies)
#if LF_OWN(0)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N * copies) positions[i] = i % N;
}
#else
;
#endif

// Expands Layer-0 WT+MASK [N+1, C] and [N+1, 3*C] into [copies * N, C] and [copies * N, 3*C].
__global__ void expandLayer0K(const float* __restrict__ xc, const float* __restrict__ qkvc,
                              const int* __restrict__ maskPos, float* __restrict__ x,
                              float* __restrict__ qkv, int N, int copies, int C)
#if LF_OWN(0)
{
  const size_t totalRows = (size_t)copies * N;
  const int r = (int)blockIdx.y;
  const int p = (int)blockIdx.x;
  if (r >= copies || p >= N) return;
  const int src = (p == maskPos[r]) ? N : p;
  const size_t dstRow = (size_t)r * N + p;
  if (dstRow >= totalRows) return;
  if ((C & 3) == 0 && (((uintptr_t)xc | (uintptr_t)qkvc | (uintptr_t)x | (uintptr_t)qkv) & 15u) == 0u) {
    const int c4 = C >> 2;
    const float4* xs = reinterpret_cast<const float4*>(xc + (size_t)src * C);
    float4* xd = reinterpret_cast<float4*>(x + dstRow * C);
    for (int i = threadIdx.x; i < c4; i += blockDim.x) xd[i] = xs[i];
    const int c3_4 = (3 * C) >> 2;
    const float4* qs = reinterpret_cast<const float4*>(qkvc + (size_t)src * 3 * C);
    float4* qd = reinterpret_cast<float4*>(qkv + dstRow * 3 * C);
    for (int i = threadIdx.x; i < c3_4; i += blockDim.x) qd[i] = qs[i];
  } else {
    for (int i = threadIdx.x; i < C; i += blockDim.x) x[dstRow * C + i] = xc[(size_t)src * C + i];
    for (int i = threadIdx.x; i < 3 * C; i += blockDim.x) qkv[dstRow * 3 * C + i] = qkvc[(size_t)src * 3 * C + i];
  }
}
#else
;
#endif

__global__ void gatherDiagK(const float* __restrict__ x, const int* __restrict__ maskPos,
                            float* __restrict__ xDiag, int N, int copies, int C)
#if LF_OWN(0)
{
  const int r = (int)blockIdx.x;
  if (r >= copies) return;
  const size_t srcRow = (size_t)r * N + maskPos[r];
  if ((C & 3) == 0 && (((uintptr_t)x | (uintptr_t)xDiag) & 15u) == 0u) {
    const int c4 = C >> 2;
    const float4* xs = reinterpret_cast<const float4*>(x + srcRow * C);
    float4* xd = reinterpret_cast<float4*>(xDiag + (size_t)r * C);
    for (int i = threadIdx.x; i < c4; i += blockDim.x) xd[i] = xs[i];
  } else {
    for (int i = threadIdx.x; i < C; i += blockDim.x) xDiag[(size_t)r * C + i] = x[srcRow * C + i];
  }
}
#else
;
#endif

// Final-layer diagonal-only exact FP32 online-softmax attention (D = 64, 1 CTA per (head, copy)).
// Attends query at maskPos[r] over full N-token K/V context (including BOS=0 and EOS=N-1).
template <class QKV_T, class OUT_T>
__global__ void __launch_bounds__(128)
diagAttnK(const QKV_T* __restrict__ qBase, size_t qRowStride,
          const QKV_T* __restrict__ kBase, size_t kRowStride,
          const QKV_T* __restrict__ vBase, size_t vRowStride,
          const int* __restrict__ maskPos, OUT_T* __restrict__ out,
          int N, int heads, int copies, float scale)
#if LF_OWN(0)
{
  __shared__ float sQ[64];
  __shared__ float sM[4];
  __shared__ float sL[4];
  __shared__ float sO[4][64];

  const int h = (int)blockIdx.x;
  const int r = (int)blockIdx.y;
  if (h >= heads || r >= copies) return;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int p = maskPos[r];
  const int C = heads * 64;

  const size_t qRow = (size_t)r * N + (size_t)p;
  if (tid < 64) sQ[tid] = m3cToF(qBase[qRow * qRowStride + h * 64 + tid]) * scale;
  __syncthreads();

  const float q0 = sQ[lane];
  const float q1 = sQ[lane + 32];
  float m = -INFINITY;
  float l = 0.f;
  float o0 = 0.f, o1 = 0.f;

  const size_t chainOff = (size_t)r * N;
  for (int j = warp; j < N; j += 4) {
    const size_t kOff = (chainOff + (size_t)j) * kRowStride + h * 64;
    const size_t vOff = (chainOff + (size_t)j) * vRowStride + h * 64;
    float dot = q0 * m3cToF(kBase[kOff + lane]) + q1 * m3cToF(kBase[kOff + lane + 32]);
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, s);
    const float nm = fmaxf(m, dot);
    const float a = (m == -INFINITY) ? 0.f : expf(m - nm);
    const float b = expf(dot - nm);
    m = nm;
    l = l * a + b;
    o0 = o0 * a + b * m3cToF(vBase[vOff + lane]);
    o1 = o1 * a + b * m3cToF(vBase[vOff + lane + 32]);
  }
  if (lane == 0) {
    sM[warp] = m;
    sL[warp] = l;
  }
  sO[warp][lane] = o0;
  sO[warp][lane + 32] = o1;
  __syncthreads();

  if (tid < 64) {
    float gm = -INFINITY;
    #pragma unroll
    for (int w = 0; w < 4; ++w) gm = fmaxf(gm, sM[w]);
    float gl = 0.f, go = 0.f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (sL[w] > 0.f) {
        const float sc = expf(sM[w] - gm);
        gl += sL[w] * sc;
        go += sO[w][tid] * sc;
      }
    }
    out[(size_t)r * C + h * 64 + tid] = m3cFromF<OUT_T>(go / gl);
  }
}
#else
;
#endif
}  // namespace masked_m3c
#endif
