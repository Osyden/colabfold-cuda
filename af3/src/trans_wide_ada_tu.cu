// trans_wide_ada_tu.cu - Ada Lovelace (sm_89) single-kernel fused FP8 wide-model pair transition
// (C in {256, 320, 384, 448, 512}, I % 32 == 0, --approx ONLY).
//
// Architecture:
//   - Unified 2D warp-tiled single-kernel SwiGLU transition (WN=2 col-warps; WM=4 for C in {256,448,512}
//     and WM=3 for C in {320,384} so SMEM=36.9/43.9 KiB -> 2 CTAs/SM = 12 warps/SM on 100 KB Ada SMs).
//   - Zero intermediate [rows, 2I] or [rows, I] HBM traffic, zero scratch VRAM.
//   - Exact 2-pass FP32 LayerNorm -> exact FP32 per-row dynamic E4M3 Y[KC][BM][64] (0 bank conflicts via swz64_1b).
//   - Per-output-channel FP32 W1 scales + exact block-32 dynamic FP32 scales on BOTH SwiGLU h and W2
//     (strictly finer than power-of-2 ue8m0 MXFP8), with exact FP32-accum mma.sync.m16n8k32.f32.e4m3.e4m3.f32
//     for both W1 and W2 (native on CUDA 12.4 and CUDA 12.8; zero FP16-accum error or overflow risk).
//   - Pre-fmaxf !isfinite traps on weights, inputs, and outputs wired to pvOvf.
#include "trans_wide_ada.h"
#if LF_TRANS_WIDE_ADA
#include <cuda_fp8.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "pair16.h"

namespace trans_wide_ada {

// mma.sync.m16n8k32.row.col.f32.e4m3.e4m3.f32 is native on sm_89 in CUDA 12.0+ (works on CUDA 12.4 and 12.8).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
#define TWA_F32_DEV 1
static __global__ void __launch_bounds__(32) probeF32K() {}
#else
#define TWA_F32_DEV 0
static __global__ void probeF32K() {}
#endif

// Bank-conflict-free swizzles for 1-byte E4M3 SMEM tiles:
//   - [row, 64] (4 chunks of 16B): 8 consecutive rows map to all 32 banks cleanly.
__device__ __forceinline__ int swz64_1b(int row, int c16) {
  return row * 64 + ((c16 ^ ((row >> 1) & 3)) << 4);
}
//   - [row, 32] (2 chunks of 16B): 8 consecutive rows map to all 32 banks cleanly.
__device__ __forceinline__ int swz32_1b(int row, int c16) {
  return row * 32 + ((c16 ^ ((row >> 2) & 1)) << 4);
}

__device__ __forceinline__ float siluFast(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + __expf(-x)));
  return x * r;
}

__device__ __forceinline__ uint32_t cvtE4x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ bool p16x2NonFinite(uint32_t u) {
#if LF_PAIR_FP16
  constexpr uint32_t EXP = 0x7C00u;
#else
  constexpr uint32_t EXP = 0x7F80u;
#endif
  return ((u & EXP) == EXP) || (((u >> 16) & EXP) == EXP);
}

#if TWA_F32_DEV
template<bool BypassL1>
__device__ __forceinline__ void cpAsync16(void* dst, const void* src) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(dst);
  if constexpr (BypassL1)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a), "l"(src) : "memory");
  else asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(a), "l"(src) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma8f(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// ---------------------------------------------------------------- Weight Packers (pre-fmaxf !isfinite traps)
// W1 [C, 2*I] FP16 -> w1_8 [I/32][2 (ab)][KC][32 (n)][64 (k)] E4M3 + per-channel w1Inv [2][I] FP32.
__global__ void __launch_bounds__(256)
packW1K(const half* __restrict__ W1, uint8_t* __restrict__ w1_8, float* __restrict__ w1Inv,
        int C, int I, float target, unsigned* __restrict__ ovf) {
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= 2 * I) return;
  const int ab = idx / I;
  const int h = idx - ab * I;
  const int ch = h >> 5;
  const int n32 = h & 31;
  const int srcCol = ab * I + h;
  const int KC = C >> 6;

  bool nf = false;
  for (int k = 0; k < C; ++k) nf |= !isfinite(__half2float(W1[(size_t)k * (size_t)(2 * I) + srcCol]));
  if (nf) {
    if (ovf) atomicExch(ovf, 1u);
    w1Inv[idx] = NAN;
    for (int kc = 0; kc < KC; ++kc) {
      uint8_t* dst = w1_8 + (((size_t)ch * 2u + (size_t)ab) * (size_t)C * 32u) + (size_t)kc * 2048u + (size_t)n32 * 64u;
      for (int k64 = 0; k64 < 64; ++k64) {
        const float v = __half2float(W1[(size_t)(kc * 64 + k64) * (size_t)(2 * I) + srcCol]);
        dst[k64] = !isfinite(v) ? uint8_t(0x7Fu) : uint8_t(0);
      }
    }
    return;
  }

  float am = 0.f;
  for (int k = 0; k < C; ++k) am = fmaxf(am, fabsf(__half2float(W1[(size_t)k * (size_t)(2 * I) + srcCol])));
  const float sc = (am > 0.f) ? (target / am) : 0.f;
  w1Inv[idx] = am / target;
  for (int kc = 0; kc < KC; ++kc) {
    uint8_t* dst = w1_8 + (((size_t)ch * 2u + (size_t)ab) * (size_t)C * 32u) + (size_t)kc * 2048u + (size_t)n32 * 64u;
    for (int k64 = 0; k64 < 64; ++k64) {
      const float v = __half2float(W1[(size_t)(kc * 64 + k64) * (size_t)(2 * I) + srcCol]);
      dst[k64] = (uint8_t)__nv_cvt_float_to_fp8(v * sc, __NV_SATFINITE, __NV_E4M3);
    }
  }
}

// W2 [I, C] FP16 -> w2_8 [I/32][C][32] E4M3 + block-32 w2Inv [I/32][C] FP32.
__global__ void __launch_bounds__(256)
packW2K(const half* __restrict__ W2, uint8_t* __restrict__ w2_8, float* __restrict__ w2Inv,
        int C, int I, float target, unsigned* __restrict__ ovf) {
  const int nch = I >> 5;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= nch * C) return;
  const int ch = idx / C;
  const int col = idx - ch * C;
  const size_t baseRow = (size_t)ch * 32u;
  uint8_t* dst = w2_8 + (size_t)idx * 32u;

  bool nf = false;
#pragma unroll 1
  for (int b = 0; b < 32; ++b) nf |= !isfinite(__half2float(W2[(baseRow + (size_t)b) * (size_t)C + col]));
  if (nf) {
    if (ovf) atomicExch(ovf, 1u);
    w2Inv[idx] = NAN;
#pragma unroll 1
    for (int b = 0; b < 32; ++b) {
      const float v = __half2float(W2[(baseRow + (size_t)b) * (size_t)C + col]);
      dst[b] = !isfinite(v) ? uint8_t(0x7Fu) : uint8_t(0);
    }
    return;
  }

  float am = 0.f;
#pragma unroll 1
  for (int b = 0; b < 32; ++b) am = fmaxf(am, fabsf(__half2float(W2[(baseRow + (size_t)b) * (size_t)C + col])));
  const float sc = (am > 0.f) ? (target / am) : 0.f;
  w2Inv[idx] = am / target;
#pragma unroll 1
  for (int b = 0; b < 32; ++b) {
    const float v = __half2float(W2[(baseRow + (size_t)b) * (size_t)C + col]);
    dst[b] = (uint8_t)__nv_cvt_float_to_fp8(v * sc, __NV_SATFINITE, __NV_E4M3);
  }
}

// ---------------------------------------------------------------- Single-Kernel Fused Wide PairTransition
template <int C, int WM, int MINB>
__global__ void __launch_bounds__(WM * 64, MINB)
transWideAdaK(const P16* x, P16* dst,
              const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
              const uint8_t* __restrict__ w1_8, const float* __restrict__ w1Inv,
              const uint8_t* __restrict__ w2_8, const float* __restrict__ w2Inv,
              size_t rows, int I, unsigned* __restrict__ pvOvf) {
#if TWA_F32_DEV
  constexpr int WN = 2;
  constexpr int NW = WM * WN;
  constexpr int NTH = NW * 32;
  constexpr int BM = WM * 16;
  constexpr int KC = C / 64;
  constexpr int N8 = C / 8;
  constexpr int HALF_C = C / 2;
  constexpr int NTO = HALF_C / 8;  // output n8-tiles per warp (16, 20, 24, 28, 32)
  constexpr size_t W_BYTES = (size_t)32 * (size_t)C;
  constexpr int W_CHUNKS16 = (32 * C) / 16;
  constexpr int W_ITERS = (W_CHUNKS16 + NTH - 1) / NTH;
  constexpr float Y_TARGET = 448.f;
  constexpr float H_TARGET = 448.f;

  extern __shared__ __align__(16) unsigned char smem[];
  uint8_t* Y_sm = smem;                                       // [KC][BM][64]
  uint8_t* w0   = Y_sm + (size_t)BM * (size_t)C;              // [32*C]
  uint8_t* w1   = w0 + W_BYTES;                               // [32*C]
  uint8_t* H_sm = w1 + W_BYTES;                               // [BM][32]
  float* maxTmp = reinterpret_cast<float*>(H_sm + (size_t)BM * 32u);  // [BM*2] (reused as rowInv[BM] in prologue)

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int g = lane >> 2, t = lane & 3;
  const size_t m0 = (size_t)blockIdx.x * (size_t)BM;
  if (m0 >= rows) return;

  bool ovfFlag = false;

  // 1. Exact 2-pass FP32 LayerNorm + per-row dynamic E4M3 quantization into Y_sm[KC][BM][64].
  //    Each warp handles 8 consecutive rows (NW * 8 == BM).
  {
    float sc0[8], of0[8], sc1[8], of1[8];
    if (lane < N8) {
      const int c = lane * 8;
      *reinterpret_cast<float4*>(sc0)     = __ldg(reinterpret_cast<const float4*>(lnScale + c));
      *reinterpret_cast<float4*>(sc0 + 4) = __ldg(reinterpret_cast<const float4*>(lnScale + c + 4));
      *reinterpret_cast<float4*>(of0)     = __ldg(reinterpret_cast<const float4*>(lnOffset + c));
      *reinterpret_cast<float4*>(of0 + 4) = __ldg(reinterpret_cast<const float4*>(lnOffset + c + 4));
    }
    if constexpr (N8 > 32) {
      if (lane + 32 < N8) {
        const int c = (lane + 32) * 8;
        *reinterpret_cast<float4*>(sc1)     = __ldg(reinterpret_cast<const float4*>(lnScale + c));
        *reinterpret_cast<float4*>(sc1 + 4) = __ldg(reinterpret_cast<const float4*>(lnScale + c + 4));
        *reinterpret_cast<float4*>(of1)     = __ldg(reinterpret_cast<const float4*>(lnOffset + c));
        *reinterpret_cast<float4*>(of1 + 4) = __ldg(reinterpret_cast<const float4*>(lnOffset + c + 4));
      }
    }
    auto unpack8 = [&](uint4 u, float (&v)[8]) -> float {
      const uint32_t ws[4] = {u.x, u.y, u.z, u.w};
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = p2f(*reinterpret_cast<const P162*>(&ws[i]));
        ovfFlag |= !isfinite(f.x) | !isfinite(f.y);
        v[2 * i] = f.x; v[2 * i + 1] = f.y;
        ss += f.x + f.y;
      }
      return ss;
    };
    auto quantStore8 = [&](int r, int idx8, const float (&y)[8], float ySc, bool live) {
      const int kc = idx8 >> 3;
      const int c16 = (idx8 >> 1) & 3;
      const int sub8 = (idx8 & 1) * 8;
      uint2 q = make_uint2(0u, 0u);
      if (live) {
        q.x = cvtE4x2(y[0] * ySc, y[1] * ySc) | (cvtE4x2(y[2] * ySc, y[3] * ySc) << 16);
        q.y = cvtE4x2(y[4] * ySc, y[5] * ySc) | (cvtE4x2(y[6] * ySc, y[7] * ySc) << 16);
      }
      *reinterpret_cast<uint2*>(Y_sm + (size_t)kc * (size_t)BM * 64u + swz64_1b(r, c16) + sub8) = q;
    };

#pragma unroll 1
    for (int i = 0; i < 8; ++i) {
      const int r = warp * 8 + i;
      const size_t row = m0 + (size_t)r;
      const bool live = row < rows;
      float v0[8], v1[8];
      float s = 0.f;
      if (live) {
        const uint4* xr = reinterpret_cast<const uint4*>(x + row * (size_t)C);
        if (lane < N8) s += unpack8(xr[lane], v0);
        if constexpr (N8 > 32) {
          if (lane + 32 < N8) s += unpack8(xr[lane + 32], v1);
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      const float mean = s * (1.f / (float)C);
      float qv = 0.f;
      if (live) {
        if (lane < N8) {
#pragma unroll
          for (int e = 0; e < 8; ++e) { const float d = v0[e] - mean; v0[e] = d; qv += d * d; }
        }
        if constexpr (N8 > 32) {
          if (lane + 32 < N8) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { const float d = v1[e] - mean; v1[e] = d; qv += d * d; }
          }
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(0xffffffffu, qv, o);
      const float rstd = (qv == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qv * (1.f / (float)C) + 1e-5f);
      ovfFlag |= live && (!isfinite(mean) | !isfinite(qv));      // (before the largest value is taken, which drops a NaN: CODEX)
      float rm = 0.f;
      if (live) {
        if (lane < N8) {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float yv = fmaf(v0[e] * rstd, sc0[e], of0[e]); ovfFlag |= !isfinite(yv);
            v0[e] = yv;
            rm = fmaxf(rm, fabsf(yv));
          }
        }
        if constexpr (N8 > 32) {
          if (lane + 32 < N8) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const float yv = fmaf(v1[e] * rstd, sc1[e], of1[e]); ovfFlag |= !isfinite(yv);
              v1[e] = yv;
              rm = fmaxf(rm, fabsf(yv));
            }
          }
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, o));
      const float ySc = (live && rm > 0.f) ? (Y_TARGET / rm) : 0.f;
      const float yInv = live ? (rm * (1.f / Y_TARGET)) : 0.f;
      if (lane == 0) maxTmp[r] = yInv;
      if (lane < N8) quantStore8(r, lane, v0, ySc, live);
      if constexpr (N8 > 32) {
        if (lane + 32 < N8) quantStore8(r, lane + 32, v1, ySc, live);
      }
    }
  }

  // Weight loaders: 100% coalesced 16B cp.async into bank-conflict-free SMEM slabs.
  constexpr bool stage = stageScales(C);
  // The maxTmp barrier precedes reuse of both W1 scales. The end-of-chunk
  // barrier protects W2 scales until the last warp has consumed them.
  float* scale2 = maxTmp + BM * 2;
  float* scale1 = stage ? scale2 + C : nullptr;
  auto loadW1 = [&](uint8_t* dstSm, const uint8_t* srcG, int ch, int side) {
    if constexpr (stage) {
      if (tid < 8) cpAsync16<true>(scale1 + side * 32 + tid * 4,
                                   w1Inv + side * I + ch * 32 + tid * 4);
    }
#pragma unroll
    for (int it = 0; it < W_ITERS; ++it) {
      const int u = it * NTH + tid;
      if ((W_CHUNKS16 % NTH) == 0 || u < W_CHUNKS16) {
        const int kc = u >> 7;
        const int rem = u & 127;
        const int r = rem >> 2;
        const int c16 = rem & 3;
        cpAsync16<stage>(dstSm + (size_t)kc * 2048u + swz64_1b(r, c16), srcG + (size_t)u * 16u);
      }
    }
    cpCommit();
  };
  auto loadW2 = [&](uint8_t* dstSm, const uint8_t* srcG, int ch) {
    if constexpr (stage) {
      if (tid < C / 4) cpAsync16<true>(scale2 + tid * 4, w2Inv + (size_t)ch * C + tid * 4);
    }
#pragma unroll
    for (int it = 0; it < W_ITERS; ++it) {
      const int u = it * NTH + tid;
      if ((W_CHUNKS16 % NTH) == 0 || u < W_CHUNKS16) {
        const int r = u >> 1;
        const int c16 = u & 1;
        cpAsync16<stage>(dstSm + swz32_1b(r, c16), srcG + (size_t)u * 16u);
      }
    }
    cpCommit();
  };

  __syncthreads();
  const int myRow0 = wm * 16;
  const float yInv0 = maxTmp[myRow0 + g];
  const float yInv1 = maxTmp[myRow0 + g + 8];
  __syncthreads();  // all warps finished reading rowInv from maxTmp

  // Persistent FP32 output accumulators for this warp's [16 rows, HALF_C cols].
  float acc[NTO][4];
#pragma unroll
  for (int j = 0; j < NTO; ++j) {
    acc[j][0] = 0.f; acc[j][1] = 0.f; acc[j][2] = 0.f; acc[j][3] = 0.f;
  }

  const int ld_r = lane & 15, ld_k = lane >> 4;
  const int wb_r = lane & 7, qm = lane >> 3;
  const int nch = I >> 5;
  const float2* w1aInv2 = reinterpret_cast<const float2*>(stage ? scale1 : w1Inv);
  const float2* w1bInv2 = reinterpret_cast<const float2*>(stage ? scale1 + 32 : w1Inv + I);

  auto readScale = [](const float2* p) {
    if constexpr (stage) return *p;
    else return __ldg(p);
  };
  loadW1(w0, w1_8, 0, 0);

  for (int ch = 0; ch < nch; ++ch) {
    // Prefetch W1b[ch] into w1 while W1a[ch] finishes in w0.
    loadW1(w1, w1_8 + ((size_t)ch * 2u + 1u) * W_BYTES, ch, 1);
    cpWait<1>();
    __syncthreads();

    // 2a. W1a: [16, C] x [16, C]^T -> fa[2] (cols wn*16 .. wn*16+15 of chunk ch)
    float fa[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      const uint8_t* ys = Y_sm + (size_t)kc * (size_t)BM * 64u;
      const uint8_t* ws = w0 + (size_t)kc * 2048u;
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        uint32_t a[4], b[4];
        ldsm4(a, ys + swz64_1b(myRow0 + ld_r, k2 * 2 + ld_k));
        ldsm4(b, ws + swz64_1b(wn * 16 + (qm >> 1) * 8 + wb_r, k2 * 2 + (qm & 1)));
        mma8f(fa[0], a, b[0], b[1]);
        mma8f(fa[1], a, b[2], b[3]);
      }
    }

    // W1a finished reading w0 -> prefetch W2[ch] into w0 while W1b[ch] runs from w1.
    __syncthreads();
    loadW2(w0, w2_8 + (size_t)ch * W_BYTES, ch);
    cpWait<1>();
    __syncthreads();

    // 2b. W1b: [16, C] x [16, C]^T -> fb[2]
    float fb[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      const uint8_t* ys = Y_sm + (size_t)kc * (size_t)BM * 64u;
      const uint8_t* ws = w1 + (size_t)kc * 2048u;
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        uint32_t a[4], b[4];
        ldsm4(a, ys + swz64_1b(myRow0 + ld_r, k2 * 2 + ld_k));
        ldsm4(b, ws + swz64_1b(wn * 16 + (qm >> 1) * 8 + wb_r, k2 * 2 + (qm & 1)));
        mma8f(fb[0], a, b[0], b[1]);
        mma8f(fb[1], a, b[2], b[3]);
      }
    }

    // 3. Rescale W1a/W1b -> exact FP32 SwiGLU + exact FP32 block-32 dynamic E4M3 quantization into H_sm[BM][32].
    const int col0 = (stage ? 0 : ch * 32) + wn * 16 + t * 2;
    const int col1 = col0 + 8;
    const float2 wa0 = readScale(w1aInv2 + (col0 >> 1));
    const float2 wa1 = readScale(w1aInv2 + (col1 >> 1));
    const float2 wb0 = readScale(w1bInv2 + (col0 >> 1));
    const float2 wb1 = readScale(w1bInv2 + (col1 >> 1));

    const float hLo0 = siluFast(fa[0][0] * yInv0 * wa0.x) * (fb[0][0] * yInv0 * wb0.x);
    const float hLo1 = siluFast(fa[0][1] * yInv0 * wa0.y) * (fb[0][1] * yInv0 * wb0.y);
    const float hLo2 = siluFast(fa[1][0] * yInv0 * wa1.x) * (fb[1][0] * yInv0 * wb1.x);
    const float hLo3 = siluFast(fa[1][1] * yInv0 * wa1.y) * (fb[1][1] * yInv0 * wb1.y);

    const float hHi0 = siluFast(fa[0][2] * yInv1 * wa0.x) * (fb[0][2] * yInv1 * wb0.x);
    const float hHi1 = siluFast(fa[0][3] * yInv1 * wa0.y) * (fb[0][3] * yInv1 * wb0.y);
    const float hHi2 = siluFast(fa[1][2] * yInv1 * wa1.x) * (fb[1][2] * yInv1 * wb1.x);
    const float hHi3 = siluFast(fa[1][3] * yInv1 * wa1.y) * (fb[1][3] * yInv1 * wb1.y);

    ovfFlag |= !isfinite(hLo0) | !isfinite(hLo1) | !isfinite(hLo2) | !isfinite(hLo3) |
               !isfinite(hHi0) | !isfinite(hHi1) | !isfinite(hHi2) | !isfinite(hHi3);

    float mLo = fmaxf(fmaxf(fabsf(hLo0), fabsf(hLo1)), fmaxf(fabsf(hLo2), fabsf(hLo3)));
    mLo = fmaxf(mLo, __shfl_xor_sync(0xffffffffu, mLo, 1));
    mLo = fmaxf(mLo, __shfl_xor_sync(0xffffffffu, mLo, 2));

    float mHi = fmaxf(fmaxf(fabsf(hHi0), fabsf(hHi1)), fmaxf(fabsf(hHi2), fabsf(hHi3)));
    mHi = fmaxf(mHi, __shfl_xor_sync(0xffffffffu, mHi, 1));
    mHi = fmaxf(mHi, __shfl_xor_sync(0xffffffffu, mHi, 2));

    if (t == 0) {
      maxTmp[(myRow0 + g) * 2 + wn] = mLo;
      maxTmp[(myRow0 + g + 8) * 2 + wn] = mHi;
    }
    // Single CTA barrier: guarantees both maxTmp writes AND that all warps finished reading W1b from w1.
    __syncthreads();

    // Prefetch W1a[ch+1] into w1 while quantizing H_sm (overlaps with W2[ch] wait too).
    if (ch + 1 < nch) loadW1(w1, w1_8 + ((size_t)(ch + 1) * 2u) * W_BYTES, ch + 1, 0);

    const float max32Lo = fmaxf(mLo, maxTmp[(myRow0 + g) * 2 + (wn ^ 1)]);
    const float max32Hi = fmaxf(mHi, maxTmp[(myRow0 + g + 8) * 2 + (wn ^ 1)]);
    const float hsLo = (max32Lo > 0.f) ? (H_TARGET / max32Lo) : 0.f;
    const float hsHi = (max32Hi > 0.f) ? (H_TARGET / max32Hi) : 0.f;
    const float hiLo = max32Lo * (1.f / H_TARGET);
    const float hiHi = max32Hi * (1.f / H_TARGET);

    uint8_t* hRowLo = H_sm + swz32_1b(myRow0 + g, wn);
    uint8_t* hRowHi = H_sm + swz32_1b(myRow0 + g + 8, wn);
    *reinterpret_cast<uint16_t*>(hRowLo + t * 2)     = (uint16_t)cvtE4x2(hLo0 * hsLo, hLo1 * hsLo);
    *reinterpret_cast<uint16_t*>(hRowLo + 8 + t * 2) = (uint16_t)cvtE4x2(hLo2 * hsLo, hLo3 * hsLo);
    *reinterpret_cast<uint16_t*>(hRowHi + t * 2)     = (uint16_t)cvtE4x2(hHi0 * hsHi, hHi1 * hsHi);
    *reinterpret_cast<uint16_t*>(hRowHi + 8 + t * 2) = (uint16_t)cvtE4x2(hHi2 * hsHi, hHi3 * hsHi);

    // Wait for W2[ch] in w0 and publish H_sm for all warps in one CTA barrier (uses 1 barrier total -> 2 CTAs/SM).
    if (ch + 1 < nch) cpWait<1>();
    else              cpWait<0>();
    __syncthreads();

    uint32_t ha[4];
    ldsm4(ha, H_sm + swz32_1b(myRow0 + ld_r, ld_k));

    // 4. W2: [16, 32] x [HALF_C, 32]^T -> exact FP32 accumulation into acc[0..NTO-1]
    const float2* w2InvCh2 = reinterpret_cast<const float2*>((stage ? scale2 : w2Inv + (size_t)ch * C) + wn * HALF_C);
#pragma unroll
    for (int j = 0; j < NTO; j += 2) {
      uint32_t b[4];
      const int rowW = wn * HALF_C + j * 8 + (qm >> 1) * 8 + wb_r;
      ldsm4(b, w0 + swz32_1b(rowW, qm & 1));
      const float2 ws0 = readScale(w2InvCh2 + ((j * 8 + t * 2) >> 1));
      const float2 ws1 = readScale(w2InvCh2 + (((j + 1) * 8 + t * 2) >> 1));
      float d0[4] = {0.f, 0.f, 0.f, 0.f};
      float d1[4] = {0.f, 0.f, 0.f, 0.f};
      mma8f(d0, ha, b[0], b[1]);
      mma8f(d1, ha, b[2], b[3]);
      acc[j][0]     = fmaf(d0[0], hiLo * ws0.x, acc[j][0]);
      acc[j][1]     = fmaf(d0[1], hiLo * ws0.y, acc[j][1]);
      acc[j][2]     = fmaf(d0[2], hiHi * ws0.x, acc[j][2]);
      acc[j][3]     = fmaf(d0[3], hiHi * ws0.y, acc[j][3]);
      acc[j + 1][0] = fmaf(d1[0], hiLo * ws1.x, acc[j + 1][0]);
      acc[j + 1][1] = fmaf(d1[1], hiLo * ws1.y, acc[j + 1][1]);
      acc[j + 1][2] = fmaf(d1[2], hiHi * ws1.x, acc[j + 1][2]);
      acc[j + 1][3] = fmaf(d1[3], hiHi * ws1.y, acc[j + 1][3]);
    }

    // Ensure all warps finished reading w0 before next iteration overwrites it as w1.
    __syncthreads();
    uint8_t* tmp = w0; w0 = w1; w1 = tmp;
  }

  // 5. Epilogue: exact FP32 residual add into dst[row, col] in 32-col chunks (16B coalesced uint4 RMW).
  constexpr int CW = 32, LDY = 36;
  float* Ys = reinterpret_cast<float*>(smem) + (size_t)warp * 16u * (size_t)LDY;
#pragma unroll
  for (int q = 0; q < HALF_C / CW; ++q) {
#pragma unroll
    for (int e8 = 0; e8 < CW / 8; ++e8) {
      const int j = q * (CW / 8) + e8;
      const int c = e8 * 8 + t * 2;
      ovfFlag |= !isfinite(acc[j][0]) | !isfinite(acc[j][1]) | !isfinite(acc[j][2]) | !isfinite(acc[j][3]);
      *reinterpret_cast<float2*>(Ys + g * LDY + c)       = make_float2(acc[j][0], acc[j][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[j][2], acc[j][3]);
    }
    __syncwarp();
    // 32 lanes -> 4 lanes/row (8 elements = 16B uint4 each) x 8 rows x 2 iters = 16 rows
    const int c8 = (lane & 3) * 8;
    const int rBase = lane >> 2;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int rl = it * 8 + rBase;
      const size_t row = m0 + (size_t)myRow0 + (size_t)rl;
      if (row < rows) {
        const int col = wn * HALF_C + q * CW + c8;
        P16* dp = dst + row * (size_t)C + col;
        uint4 dv = *reinterpret_cast<const uint4*>(dp);
        P162* dp2 = reinterpret_cast<P162*>(&dv);
        const float4 a0 = *reinterpret_cast<const float4*>(Ys + rl * LDY + c8);
        const float4 a1 = *reinterpret_cast<const float4*>(Ys + rl * LDY + c8 + 4);
        const float2 v0 = p2f(dp2[0]); dp2[0] = f2p(v0.x + a0.x, v0.y + a0.y);
        const float2 v1 = p2f(dp2[1]); dp2[1] = f2p(v1.x + a0.z, v1.y + a0.w);
        const float2 v2 = p2f(dp2[2]); dp2[2] = f2p(v2.x + a1.x, v2.y + a1.y);
        const float2 v3 = p2f(dp2[3]); dp2[3] = f2p(v3.x + a1.z, v3.y + a1.w);
        ovfFlag |= p16x2NonFinite(dv.x) | p16x2NonFinite(dv.y) |
                   p16x2NonFinite(dv.z) | p16x2NonFinite(dv.w);
        *reinterpret_cast<uint4*>(dp) = dv;
      }
    }
    __syncwarp();
  }

  if (__any_sync(0xffffffffu, ovfFlag) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)x; (void)dst; (void)lnScale; (void)lnOffset; (void)w1_8; (void)w1Inv; (void)w2_8; (void)w2Inv;
  (void)rows; (void)I; (void)pvOvf;
  __trap();
#endif
}

// ---------------------------------------------------------------- Host Wrappers
bool ready() {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, probeF32K) != cudaSuccess) { cudaGetLastError(); return false; }
  return a.maxThreadsPerBlock == 32 && a.binaryVersion == 89 && a.ptxVersion >= 89;
}

void packWeights(const half* W1, const half* W2,
                 uint8_t* w1_8, float* w1Inv, uint8_t* w2_8, float* w2Inv,
                 int C, int I, unsigned* ovf, cudaStream_t stream) {
  packW1K<<<(unsigned)((2 * I + 255) / 256), 256, 0, stream>>>(W1, w1_8, w1Inv, C, I, 448.f, ovf);
  if (cudaPeekAtLastError() != cudaSuccess) return;      // (the caller reads it)
  const size_t n2 = (size_t)(I >> 5) * (size_t)C;
  packW2K<<<(unsigned)((n2 + 255u) / 256u), 256, 0, stream>>>(W2, w2_8, w2Inv, C, I, 448.f, ovf);
}

template <int C, int WM, int MINB>
static void launchOne(const P16* x, P16* dst, const float* lnScale, const float* lnOffset,
                      const uint8_t* w1_8, const float* w1Inv,
                      const uint8_t* w2_8, const float* w2Inv,
                      size_t rows, int I, unsigned* ovf, cudaStream_t stream) {
  constexpr size_t sm = smemFor(C);
  constexpr int BM = WM * 16;
  static thread_local bool attr = false;
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(transWideAdaK<C, WM, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    if (e != cudaSuccess) { fprintf(stderr, "transWideAdaK: %s\n", cudaGetErrorString(e)); exit(1); }
    attr = true;
  }
  const unsigned nb = (unsigned)((rows + (size_t)BM - 1u) / (size_t)BM);
  transWideAdaK<C, WM, MINB><<<nb, WM * 64, sm, stream>>>(
      x, dst, lnScale, lnOffset, w1_8, w1Inv, w2_8, w2Inv, rows, I, ovf);
}

bool launch(const float* x, float* dst,
            const float* lnScale, const float* lnOffset,
            const uint8_t* w1_8, const float* w1Inv,
            const uint8_t* w2_8, const float* w2Inv,
            size_t rows, int C, int I, unsigned* ovf, cudaStream_t stream) {
  const P16* xp = reinterpret_cast<const P16*>(x);
  P16* dp = reinterpret_cast<P16*>(dst);
  switch (C) {
    case 256: launchOne<256, 4, 2>(xp, dp, lnScale, lnOffset, w1_8, w1Inv, w2_8, w2Inv, rows, I, ovf, stream); return true;
    case 320: launchOne<320, 3, 2>(xp, dp, lnScale, lnOffset, w1_8, w1Inv, w2_8, w2Inv, rows, I, ovf, stream); return true;
    case 384: launchOne<384, 3, 2>(xp, dp, lnScale, lnOffset, w1_8, w1Inv, w2_8, w2Inv, rows, I, ovf, stream); return true;
    case 448: launchOne<448, 4, 1>(xp, dp, lnScale, lnOffset, w1_8, w1Inv, w2_8, w2Inv, rows, I, ovf, stream); return true;
    case 512: launchOne<512, 4, 1>(xp, dp, lnScale, lnOffset, w1_8, w1Inv, w2_8, w2Inv, rows, I, ovf, stream); return true;
    default: return false;
  }
}

}  // namespace trans_wide_ada
#endif
