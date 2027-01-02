// toutgin16_90.cuh - Hopper (sm_90a) 16-bit wide-pair TriIn -> Row-Attn fusion (C = 320, 384).
// Fuses incoming toutW90F16 (center-norm + W_out + sigmoid(t2_out) + pair residual) directly into
// row-attention ginw90F16RS128K (LN_attn + RS-WGMMA QKVGB with CL2 multicast -> 3D TMA Q/K/V/G + bias).
// Zero-SMEM pair/t2 epilogue (coalesced LDG.128/LDG.64/STG.128 + in-register fused LN_attn) with
// disjoint 5/6-slot 16 KB W_out ring preloaded during Phase 1A and overlapped W_qkvg[0] preload
// during Phase 1C. Eliminates the full L*L*C BF16 pair HBM read of pairAttention1 + 1 launch/block.
// Requires LF_TOUTW16_GIN16=1 (default 0).
#pragma once
#include "h90_api.h"
#include "toutw16_384.h"
#include "wide_kv16_pack_flags.h"
#include "kshard.h"

#if LF_TOUTW16_GIN16

#if defined(LF_GINW90_TU)
#include "wide_hacc90.cuh"
#endif

namespace ginw90 {

struct ParamsTout16 {
  Params g;                // row-attention ginw90 params (tm_w, tm_o 3D {NQ,L,L}, tm_vt 3D {2*NQ,L,L}, tm_o8, gamma, beta, qb, bias, n, heads, stride, swap, vs, q8s)
  CUtensorMap mprod;       // bf16 [products][Lp][Lp], box {64, 1, 64}, SW128
  CUtensorMap mwOut;       // f16  [C (N)][C (K)],     box {64, 128, 1}, SW128
  const float* gammaOut;   // centerNormScale [C]
  const float* betaOut;    // centerNormOffset [C]
  __nv_bfloat16* pairOut;  // [L][L][C] BF16 pair residual (read + write)
  const uint8_t* t2Out;    // [Lp][Lp][C] E4M3 incoming tri.in gate logits
  unsigned* pvOvf;         // wide HACC overflow flag for W_out
  int Lp;                  // padded triangle plane stride
  int slabsOut;            // K_out / 64 (1..KS)
  int tilesRow;            // (L + 63) / 64
  int totalTiles;          // L * tilesRow
};

#if !defined(LF_GINW90_TU)
struct DeferTout16 {
  bool want = false;
  bool done = false;
  int C = 0;
  int L = 0;
  int Lp = 0;
  int Kout = 0;
  int productsOut = 0;
  const __nv_bfloat16* prod = nullptr;
  const float* gammaOut = nullptr;
  const float* betaOut = nullptr;
  const half* wOutOrig = nullptr;
  const half* wOutKMajor = nullptr;
  const half* t2 = nullptr;
  float* pair = nullptr;
  unsigned* pvOvf = nullptr;
  void (*flush)(cudaStream_t) = nullptr;
};
inline LF_TLS DeferTout16 DEFER_GIN16{};
LF_H90_LAUNCH(cudaError_t launchF16ToutGinTU(int C, int sms, const ParamsTout16& p, cudaStream_t stream));
#endif

#if defined(LF_GINW90_TU)

template <int C> struct LayTG16 {
  static constexpr int KS = C / 64, K16 = C / 16, NB = C / 32;
  static constexpr int NBLK = (C + 127) / 128;
  static constexpr int SLOT = BM * C * 2;                    // 80 KB (C=320), 96 KB (C=384)
  static constexpr int O_A = 0;                              // [0 .. SLOT)
  static constexpr int O_WOUT = SLOT;                        // [SLOT .. 2*SLOT)
  static constexpr int NWOUT = KS;                           // 5 (C=320), 6 (C=384) slots of 16 KB
  static constexpr int STAGE_O = 2 * SLOT;                   // 32 KB: Phase 1A mprod ring / Phase 2 sStage
  static constexpr int BAR_O = STAGE_O + NCWG * 2 * STG_BUF; // 2*SLOT + 32768
  static constexpr int SMEM = BAR_O + 512;
  static_assert(NWOUT * 16384 == SLOT, "LayTG16 NWOUT * 16KB == SLOT");
  static_assert(NCWG * 2 * STG_BUF == 32768, "LayTG16 staging is 32 KB");
  static_assert(SMEM <= 232448, "LayTG16 shared memory");
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <int... I, typename Fn>
GW90_DEVI void tgForSlabs_(Fn&& fn, std::integer_sequence<int, I...>) {
  (fn(std::integral_constant<int, I>{}), ...);
}
template <int N, typename Fn>
GW90_DEVI void tgForSlabs(Fn&& fn) {
  tgForSlabs_(fn, std::make_integer_sequence<int, N>{});
}
GW90_DEVI void tgLdsmX4T(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
GW90_DEVI void tgLdsmX4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
GW90_DEVI uint32_t tgPackB2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
GW90_DEVI float tgSigmH(float v) {
  float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f);
}
GW90_DEVI uint32_t tgGateAdd2H(uint32_t oldP, uint16_t t2Raw, uint32_t acc2) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(t2Raw));
  const float2 t2f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const float2 af  = __half22float2(*reinterpret_cast<const __half2*>(&acc2));
  return tgPackB2(fmaf(af.x, tgSigmH(t2f.x), bflo(oldP)), fmaf(af.y, tgSigmH(t2f.y), bfhi(oldP)));
}
#endif

#if LF_WIDE_KV16_PACK
template <int C, bool CL2 = false, bool PACK16 = false>
#else
template <int C, bool CL2 = false>
#endif
__global__ void __launch_bounds__(NTHR, 1) ginw90F16ToutRowK(const __grid_constant__ ParamsTout16 pt)
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(C == 320 || C == 384, "ginw90F16ToutRowK supports C=320 or C=384");
  const Params& p = pt.g;
  using L = LayTG16<C>;
  constexpr int KS = L::KS, K16 = L::K16, NB = L::NB, NBLK = L::NBLK, NWOUT = L::NWOUT, SLOT = L::SLOT;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* const sStage = smem + L::STAGE_O;
  uint64_t* const bars  = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  // 26 barriers = 208 B <= 512 B:
  //   0..3   : prodFull[2][2]
  //   4..7   : prodEmpty[2][2]
  //   8..13  : wOutFull[6]
  //   14..19 : wOutEmpty[6]  (count = CL2 ? 4 : 2)
  //   20     : p1Done        (count = CL2 ? 4 : 2)
  //   21..22 : wInFull[2]
  //   23..24 : wInEmpty[2]   (count = CL2 ? 4 : 2)
  //   25     : p2Done        (count = 2)
  uint64_t* const prodFull  = bars + 0;
  uint64_t* const prodEmpty = bars + 4;
  uint64_t* const wOutFull  = bars + 8;
  uint64_t* const wOutEmpty = bars + 14;
  uint64_t* const p1Done    = bars + 20;
  uint64_t* const wInFull   = bars + 21;
  uint64_t* const wInEmpty  = bars + 23;
  uint64_t* const p2Done    = bars + 25;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const uint32_t rank = CL2 ? ((uint32_t)blockIdx.x & 1u) : 0u;
  const uint32_t peer = rank ^ 1u;
  const int clId = CL2 ? ((int)blockIdx.x >> 1) : (int)blockIdx.x;
  const int clStride = CL2 ? ((int)gridDim.x >> 1) : (int)gridDim.x;
  const int pairTiles = (pt.totalTiles + 1) / 2;
  const int clTiles = CL2 ? ((pairTiles + 1) / 2) : pairTiles;
  const int nIter = clTiles > clId ? (clTiles - clId + clStride - 1) / clStride : 0;

  if (tid == 0) {
    for (int i = 0; i < 4; ++i) { mbar_init(prodFull + i, 1); mbar_init(prodEmpty + i, 1); }
    for (int s = 0; s < NWOUT; ++s) { mbar_init(wOutFull + s, 1); mbar_init(wOutEmpty + s, CL2 ? 4 : 2); }
    mbar_init(p1Done, CL2 ? 4 : 2);
    for (int s = 0; s < 2; ++s) { mbar_init(wInFull + s, 1); mbar_init(wInEmpty + s, CL2 ? 4 : 2); }
    mbar_init(p2Done, 2);
    fence_barrier_init();
    prefetch_map(&pt.mprod); prefetch_map(&pt.mwOut);
    prefetch_map(&p.tm_w);
#if LF_WIDE_KV16_PACK
    if constexpr (PACK16) { prefetch_map(&p.tm_vt); }
    else { prefetch_map(&p.tm_o); }
#else
    prefetch_map(&p.tm_o);
#endif
    if (p.bias) { prefetch_map(&p.tm_o8); }
  }
  __syncthreads();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }

  const uint32_t smU = smem_u32(smem);

  // ============================== PRODUCER WG (wg == 0) ==============================
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      int prodSeq = 0;
      uint32_t wOutPhMask = 0u, wOutUseMask = 0u;
      uint32_t wInPhMask  = 0u, wInUseMask  = 0u;
      auto drainWout = [&](int s) {
        if (wOutUseMask & (1u << s)) {
          mbar_wait(wOutEmpty + s, ((wOutPhMask >> s) ^ 1u) & 1u);
          wOutUseMask &= ~(1u << s);
        }
      };
      auto drainWin = [&](int s) {
        if (wInUseMask & (1u << s)) {
          mbar_wait(wInEmpty + s, ((wInPhMask >> s) ^ 1u) & 1u);
          wInUseMask &= ~(1u << s);
        }
      };
      auto issueWinBlock = [&](int b, int s) {
        drainWin(s);
        mbar_expect(wInFull + s, (uint32_t)SLOT);
#pragma unroll
        for (int k = 0; k < KS; ++k) {
          if constexpr (CL2) {
            if (rank == 0u) tma3McastH(smU + (uint32_t)(s * SLOT + k * 16384), &p.tm_w, wInFull + s, 64 * k, 128 * b, 3u);
          } else {
            tma_load_3d(smem + s * SLOT + k * 16384, &p.tm_w, wInFull + s, 64 * k, 128 * b, 0);
          }
        }
        wInPhMask ^= (1u << s);
        wInUseMask |= (1u << s);
      };

      for (int it = 0; it < nIter; ++it) {
        if (it > 0) mbar_wait(p2Done, (uint32_t)((it - 1) & 1));
        const int rt = CL2 ? ((clId + it * clStride) * 2 + (int)rank) : (clId + it * clStride);
        int myI[2], myJ0[2];
        for (int w = 0; w < 2; ++w) {
          const int tw = rt * 2 + w;
          myI[w]  = (tw < pt.totalTiles) ? (tw / pt.tilesRow) : p.n;
          myJ0[w] = (tw < pt.totalTiles) ? ((tw % pt.tilesRow) * 64) : 0;
        }
        // Phase 1A: stream prod slabs [0 .. slabsOut-1] into 2-slot STAGE_O ring per WG (CTA-local).
        for (int sl = 0; sl < pt.slabsOut; ++sl) {
          const int s = prodSeq & 1, cyc = prodSeq >> 1;
          for (int w = 0; w < 2; ++w) {
            if (cyc > 0) mbar_wait(prodEmpty + w * 2 + s, (uint32_t)((cyc - 1) & 1));
            mbar_expect(prodFull + w * 2 + s, 8192u);
            tma_load_3d(smem + L::STAGE_O + w * 16384 + s * 8192, &pt.mprod, prodFull + w * 2 + s, myJ0[w], myI[w], sl * 64);
          }
          ++prodSeq;
        }
        // Drain W_in slot 1 (overlaps O_WOUT), then stream W_out in parallel with Phase 1A center-LN!
        drainWin(1);
        int wi = 0;
        for (int nb = 0; nb < NBLK; ++nb) {
          for (int sl = 0; sl < pt.slabsOut; ++sl, ++wi) {
            const int s = wi % NWOUT;
            drainWout(s);
            mbar_expect(wOutFull + s, 16384u);
            if constexpr (CL2) {
              if (rank == 0u) tma3McastH(smU + (uint32_t)(L::O_WOUT + s * 16384), &pt.mwOut, wOutFull + s, sl * 64, nb * 128, 3u);
            } else {
              tma_load_3d(smem + L::O_WOUT + s * 16384, &pt.mwOut, wOutFull + s, sl * 64, nb * 128, 0);
            }
            wOutPhMask ^= (1u << s);
            wOutUseMask |= (1u << s);
          }
        }
        // Drain W_out across cluster, then IMMEDIATELY preload W_qkvg block 0 into slot 1 while Phase 1C runs in slot 0!
        for (int s = 0; s < NWOUT; ++s) drainWout(s);
        issueWinBlock(0, 1);
        // Wait for cluster Phase 1C (a_in in regs) before writing W_qkvg into slot 0!
        mbar_wait(p1Done, (uint32_t)(it & 1));
        int curS = 0;
        for (int b = 1; b < NB; ++b) {
          issueWinBlock(b, curS);
          curS ^= 1;
        }
        if (p.bias) {
          drainWin(curS);
          mbar_expect(wInFull + curS, (uint32_t)(KS * 2048));
#pragma unroll
          for (int k = 0; k < KS; ++k) {
            if constexpr (CL2) {
              if (rank == 0u) tma3McastH(smU + (uint32_t)(curS * SLOT + k * 2048), &p.tm_o8, wInFull + curS, 64 * k, 0, 3u);
            } else {
              tma_load_3d(smem + curS * SLOT + k * 2048, &p.tm_o8, wInFull + curS, 64 * k, 0, 0);
            }
          }
          wInPhMask ^= (1u << curS);
          wInUseMask |= (1u << curS);
        }
      }
    }
    if constexpr (CL2) {
      asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    }
    return;
  }

  // ============================== CONSUMER WGs (wg == 1, 2) ==============================
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int m = lane >> 3, r8 = lane & 7;
  const int sg = lane >> 3, slane = lane & 7;
  const int srow = cw * 64 + 16 * wiw + r8 + 8 * (m & 1);
  const int rowLocal = cw * 64 + 16 * wiw + (lane & 15);
  const int bar = 1 + cw;
  const bool elect = (wiw == 0 && lane == 0);
  const uint32_t swRow = (uint32_t)(srow & 7);

  auto arriveCluster = [&](uint64_t* bPtr) {
    if (elect) {
      mbar_arrive(bPtr);
      if constexpr (CL2) mbarArriveRemoteH(bPtr, peer);
    }
  };

  int prodSeq = 0;
  uint32_t wOutPhMask = 0u, wInPhMask = 0u;

  for (int it = 0; it < nIter; ++it) {
    const int rt = CL2 ? ((clId + it * clStride) * 2 + (int)rank) : (clId + it * clStride);
    const int tw = rt * 2 + cw;
    const bool validTile = (tw < pt.totalTiles);
    const int myI  = validTile ? (tw / pt.tilesRow) : p.n;
    const int myJ0 = validTile ? ((tw % pt.tilesRow) * 64) : 0;

    // ---- Phase 1A: transpose sProd -> O_A + center-LN -> a_out in registers ----
    float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
    for (int sl = 0; sl < pt.slabsOut; ++sl) {
      const int s = prodSeq & 1, cyc = prodSeq >> 1;
      mbar_wait(prodFull + cw * 2 + s, (uint32_t)(cyc & 1));
      const uint32_t slabP = smU + (uint32_t)(L::STAGE_O + cw * 16384 + s * 8192);
      const uint32_t slabA = smU + (uint32_t)(sl * 16384);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t ch = 16u * (uint32_t)ks + 8u * (uint32_t)(m >> 1) + (uint32_t)r8;
        const uint32_t chunk = (uint32_t)(2 * wiw + (m & 1));
        uint32_t r0, r1, r2, r3;
        tgLdsmX4T(r0, r1, r2, r3, slabP + ch * 128u + ((chunk ^ (ch & 7u)) << 4));
        const float a0 = bflo(r0), a1 = bfhi(r0), a2 = bflo(r2), a3 = bfhi(r2);
        const float b0 = bflo(r1), b1 = bfhi(r1), b2 = bflo(r3), b3 = bfhi(r3);
        sa += (a0 + a1) + (a2 + a3);
        sb += (b0 + b1) + (b2 + b3);
        va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
        vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
        const uint32_t gran = (uint32_t)(2 * ks + (m >> 1));
        stsm_x4(slabA + (uint32_t)srow * 128u + ((gran ^ swRow) << 4), r0, r1, r2, r3);
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) mbar_arrive(prodEmpty + cw * 2 + s);
      ++prodSeq;
    }
    sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
    sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
    va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
    vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
    const float invC = 1.f / (float)C;
    const float mA = sa * invC, mB = sb * invC;
    const float rA = rsqrtf(fmaxf(va * invC - mA * mA, 0.f) + 1e-5f);
    const float rB = rsqrtf(fmaxf(vb * invC - mB * mB, 0.f) + 1e-5f);
    for (int sl = 0; sl < pt.slabsOut; ++sl) {
      const uint32_t slabA = smU + (uint32_t)(sl * 16384);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t gran = (uint32_t)(2 * ks + (m >> 1));
        const uint32_t addr = slabA + (uint32_t)srow * 128u + ((gran ^ swRow) << 4);
        uint32_t r0, r1, r2, r3;
        tgLdsmX4(r0, r1, r2, r3, addr);
        const int k0 = sl * 64 + ks * 16 + 2 * q;
        const float2 g0 = __ldg(reinterpret_cast<const float2*>(pt.gammaOut + k0));
        const float2 c0 = __ldg(reinterpret_cast<const float2*>(pt.betaOut  + k0));
        const float2 g1 = __ldg(reinterpret_cast<const float2*>(pt.gammaOut + k0 + 8));
        const float2 c1 = __ldg(reinterpret_cast<const float2*>(pt.betaOut  + k0 + 8));
        const uint32_t h0 = pack_h2(fmaf((bflo(r0) - mA) * rA, g0.x, c0.x), fmaf((bfhi(r0) - mA) * rA, g0.y, c0.y));
        const uint32_t h1 = pack_h2(fmaf((bflo(r1) - mB) * rB, g0.x, c0.x), fmaf((bfhi(r1) - mB) * rB, g0.y, c0.y));
        const uint32_t h2 = pack_h2(fmaf((bflo(r2) - mA) * rA, g1.x, c1.x), fmaf((bfhi(r2) - mA) * rA, g1.y, c1.y));
        const uint32_t h3 = pack_h2(fmaf((bflo(r3) - mB) * rB, g1.x, c1.x), fmaf((bfhi(r3) - mB) * rB, g1.y, c1.y));
        stsm_x4(addr, h0, h1, h2, h3);
      }
    }
    named_bar_sync(bar, 128);

    uint32_t a[K16][4];
    tgForSlabs<KS>([&](auto slTag) {
      constexpr int SL = decltype(slTag)::value;
      if (SL < pt.slabsOut) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t chunk = (uint32_t)(2 * k + (lane >> 4));
          const uint32_t addr = smU + (uint32_t)(SL * 16384) + (uint32_t)rowLocal * 128u + ((chunk ^ ((uint32_t)rowLocal & 7u)) << 4);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(a[SL * 4 + k][0]), "=r"(a[SL * 4 + k][1]),
                         "=r"(a[SL * 4 + k][2]), "=r"(a[SL * 4 + k][3]) : "r"(addr) : "memory");
        }
      }
    });
    named_bar_sync(bar, 128);

    // ---- Phase 1B: Pipelined 5/6-slot 16 KB W_out RS-WGMMA -> stmatrix into O_A ----
    const int rA_out = 16 * wiw + g, rB_out = rA_out + 8;
#if LF_WIDE_KV16_PACK
    const bool liveRowI = validTile && (!PACK16 || myI < p.n);
    const bool okOutA = liveRowI && (myJ0 + rA_out < p.n);
    const bool okOutB = liveRowI && (myJ0 + rB_out < p.n);
#else
    const bool okOutA = validTile && (myJ0 + rA_out < p.n);
    const bool okOutB = validTile && (myJ0 + rB_out < p.n);
#endif
    uint32_t pkOut[2] = {0u, 0u};
    int wi = 0;
#pragma unroll
    for (int nb = 0; nb < NBLK; ++nb) {
      uint32_t accH[32];
      int prevS = -1;
      tgForSlabs<KS>([&](auto slTag) {
        constexpr int SL = decltype(slTag)::value;
        if (SL < pt.slabsOut) {
          const int s = wi % NWOUT;
          mbar_wait(wOutFull + s, (wOutPhMask >> s) & 1u);
          wOutPhMask ^= (1u << s);
          ++wi;
          const uint64_t db = smem_desc128(smU + (uint32_t)(L::O_WOUT + s * 16384));
          const uint32_t dlo = (uint32_t)db, dhi = (uint32_t)(db >> 32);
#pragma unroll
          for (int k = 0; k < 4; ++k) rsFence4(a[SL * 4 + k]);
          wgmma_fence();
          rsMma128f16h<0,  (SL == 0 ? 0 : 1)>(accH, a[SL * 4 + 0], dlo, dhi);
          rsMma128f16h<32, 1>(accH, a[SL * 4 + 1], dlo, dhi);
          rsMma128f16h<64, 1>(accH, a[SL * 4 + 2], dlo, dhi);
          rsMma128f16h<96, 1>(accH, a[SL * 4 + 3], dlo, dhi);
          wgmma_commit();
          if (prevS >= 0) {
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            arriveCluster(wOutEmpty + prevS);
          }
          prevS = s;
        }
      });
      wgmma_wait0();
      rsFence32(accH);
#pragma unroll
      for (int k = 0; k < K16; ++k) rsFence4(a[k]);
      if (prevS >= 0) arriveCluster(wOutEmpty + prevS);

      if (C % 128 == 64 && nb == NBLK - 1) tr90::wideHaccPeak<16>(accH, pkOut);
      else tr90::wideHaccPeak(accH, pkOut);

#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (nb * 2 + h < KS) {
          const uint32_t slabD = smU + (uint32_t)((nb * 2 + h) * 16384) + (uint32_t)srow * 128u;
#pragma unroll
          for (int c2 = 0; c2 < 4; ++c2) {
            const int j = 4 * h + c2;
            const uint32_t gran = (uint32_t)(2 * c2 + (m >> 1));
            stsm_x4(slabD + ((gran ^ swRow) << 4),
                    accH[4 * j + 0], accH[4 * j + 1], accH[4 * j + 2], accH[4 * j + 3]);
          }
        }
      }
    }
    if (validTile) tr90::reportWidePeak(pkOut, okOutA, okOutB, pt.pvOvf);
    named_bar_sync(bar, 128);

    // ---- Phase 1C: Coalesced LDG.128(old_pair) + LDG.64(t2_out) -> STG.128(new_pair) + fused LN_attn in O_A ----
    {
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      const uint2 z2 = make_uint2(0u, 0u);
#pragma unroll
      for (int r2 = 0; r2 < 2; ++r2) {
        uint4* dp2[2];
        uint4 oldP[2][KS];
        uint2 t2Raw[2][KS];
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
          const int r = 2 * r2 + ri;
          const int rr = 16 * wiw + 4 * r + sg;
#if LF_WIDE_KV16_PACK
          const bool ok = liveRowI && (myJ0 + rr < p.n);
#else
          const bool ok = validTile && (myJ0 + rr < p.n);
#endif
          dp2[ri] = ok ? (reinterpret_cast<uint4*>(pt.pairOut + ((size_t)myI * (size_t)p.n + (size_t)(myJ0 + rr)) * C) + slane) : nullptr;
          const uint2* tp = ok ? (reinterpret_cast<const uint2*>(pt.t2Out + ((size_t)myI * (size_t)pt.Lp + (size_t)(myJ0 + rr)) * C) + slane) : nullptr;
#pragma unroll
          for (int sl = 0; sl < KS; ++sl) {
            oldP[ri][sl]  = ok ? dp2[ri][sl * 8] : z4;
            t2Raw[ri][sl] = ok ? tp[sl * 8]      : z2;
          }
        }
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
          const int r = 2 * r2 + ri;
          const int rr = 16 * wiw + 4 * r + sg;
          const int trow = cw * 64 + rr;
          const uint32_t off = (uint32_t)trow * 128u + (((uint32_t)slane ^ ((uint32_t)trow & 7u)) << 4);
          uint4* dp = dp2[ri];
          float sum = 0.f, sq = 0.f;
#pragma unroll
          for (int sl = 0; sl < KS; ++sl) {
            uint4 ac;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(ac.x), "=r"(ac.y), "=r"(ac.z), "=r"(ac.w)
                         : "r"(smU + (uint32_t)sl * 16384u + off));
            const uint4 v = oldP[ri][sl];
            const uint2 t8 = t2Raw[ri][sl];
            const uint4 nm = make_uint4(
                tgGateAdd2H(v.x, (uint16_t)(t8.x & 0xffffu), ac.x),
                tgGateAdd2H(v.y, (uint16_t)(t8.x >> 16),     ac.y),
                tgGateAdd2H(v.z, (uint16_t)(t8.y & 0xffffu), ac.z),
                tgGateAdd2H(v.w, (uint16_t)(t8.y >> 16),     ac.w));
            if (dp) dp[sl * 8] = nm;
            oldP[ri][sl] = dp ? nm : z4;
            if (dp) {
              const uint32_t wv[4] = {nm.x, nm.y, nm.z, nm.w};
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const float v0 = bflo(wv[k]), v1 = bfhi(wv[k]);
                sum += v0; sq = fmaf(v0, v0, sq);
                sum += v1; sq = fmaf(v1, v1, sq);
              }
            }
          }
#pragma unroll
          for (int o = 4; o; o >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
            sq  += __shfl_xor_sync(0xffffffffu, sq,  o);
          }
          const float mean = sum * invC;
          const float invLn = dp ? rsqrtf(fmaxf(sq * invC - mean * mean, 0.f) + 1e-5f) : 0.f;
          const float nmr = -mean * invLn;
#pragma unroll
          for (int sl = 0; sl < KS; ++sl) {
            uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
            if (dp) {
              const int col = sl * 64 + (slane << 3);
              const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.gamma + col));
              const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.gamma + col + 4));
              const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.beta  + col));
              const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.beta  + col + 4));
              const uint4 mv = oldP[ri][sl];
              h0 = pack_h2(fmaf(fmaf(bflo(mv.x), invLn, nmr), g0.x, b0.x), fmaf(fmaf(bfhi(mv.x), invLn, nmr), g0.y, b0.y));
              h1 = pack_h2(fmaf(fmaf(bflo(mv.y), invLn, nmr), g0.z, b0.z), fmaf(fmaf(bfhi(mv.y), invLn, nmr), g0.w, b0.w));
              h2 = pack_h2(fmaf(fmaf(bflo(mv.z), invLn, nmr), g1.x, b1.x), fmaf(fmaf(bfhi(mv.z), invLn, nmr), g1.y, b1.y));
              h3 = pack_h2(fmaf(fmaf(bflo(mv.w), invLn, nmr), g1.z, b1.z), fmaf(fmaf(bfhi(mv.w), invLn, nmr), g1.w, b1.w));
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(smU + (uint32_t)sl * 16384u + off), "r"(h0), "r"(h1), "r"(h2), "r"(h3) : "memory");
          }
        }
      }
    }
    named_bar_sync(bar, 128);
#pragma unroll
    for (int k = 0; k < K16; ++k) {
      const uint32_t chunk = (uint32_t)(2 * (k & 3) + (lane >> 4));
      const uint32_t addr = smU + (uint32_t)((k >> 2) * 16384) + (uint32_t)rowLocal * 128u + ((chunk ^ ((uint32_t)rowLocal & 7u)) << 4);
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(a[k][0]), "=r"(a[k][1]), "=r"(a[k][2]), "=r"(a[k][3]) : "r"(addr) : "memory");
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);
    arriveCluster(p1Done);

    // ---- Phase 2: Row-Attn RS-WGMMA QKVGB + 3D TMA stores ({NQ, L, L} / {2*NQ, L, L}) ----
    auto epilogue128H_3d = [&](const uint32_t (&accH)[32], int b) {
      if (!validTile) return;
      const int srowStg = 16 * wiw + r8 + 8 * (m & 1);
      const uint32_t swStg = (uint32_t)(srowStg & 7);
      named_bar_sync(bar, 128);
      const int colB = 128 * b;
      const bool gateB = (p.qb != nullptr) && (colB >= 3 * C);
      const uint32_t vsHB = (p.vs != 1.f && colB >= 2 * C && colB < 3 * C) ? pack_h2(p.vs, p.vs) : 0u;
#if LF_Q16_BYTES
      const bool asE4B = (p.q8s != 0.f) && (colB < C || colB >= 3 * C);
#else
      const bool asE4B = false;
#endif
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col0 = colB + 64 * h;
        bool gate = gateB;
        uint32_t vsH = vsHB;
        bool asE4 = asE4B;
        if constexpr ((C & 127) != 0) {
          gate = (p.qb != nullptr) && (col0 >= 3 * C);
          vsH = (p.vs != 1.f && col0 >= 2 * C && col0 < 3 * C) ? pack_h2(p.vs, p.vs) : 0u;
#if LF_Q16_BYTES
          asE4 = (p.q8s != 0.f) && (col0 < C || col0 >= 3 * C);
#endif
        }
        const int gateOff = col0 - 3 * C;
        uint8_t* sbuf = sStage + (cw * 2 + h) * STG_BUF;
        const uint32_t sb_u = smem_u32(sbuf);
        auto getAB = [&](int c, uint32_t& oA, uint32_t& oB) {
          const int cc = 8 * h + c;
          if (gate) {
#if LF_Q16_BYTES
            const int gc = p.q8s != 0.f ? 16 * (c >> 1) + 4 * q + 2 * (c & 1) : 8 * c + 2 * q;
#else
            const int gc = 8 * c + 2 * q;
#endif
            const float2 bv = __ldg(reinterpret_cast<const float2*>(p.qb + gateOff + gc));
            const uint32_t b2 = pack_h2(bv.x, bv.y);
            asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(oA) : "r"(accH[2 * cc]),     "r"(b2));
            asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(oB) : "r"(accH[2 * cc + 1]), "r"(b2));
          } else {
            oA = accH[2 * cc];
            oB = accH[2 * cc + 1];
            if (vsH != 0u) { asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(oA) : "r"(vsH)); asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(oB) : "r"(vsH)); }
          }
        };
#if LF_Q16_BYTES
        if (asE4) {
          const float s8 = col0 < C ? p.q8s : 16.f; const uint32_t qs = pack_h2(s8, s8), sw64 = (uint32_t)((srowStg >> 1) & 3);
          auto e4 = [&](uint32_t x0, uint32_t x1) -> uint32_t {
            uint16_t u, v;
            asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(x0) : "r"(qs)); asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(x1) : "r"(qs));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(u) : "r"(x0)); asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(v) : "r"(x1));
            return (uint32_t)u | ((uint32_t)v << 16);
          };
#pragma unroll
          for (int c2 = 0; c2 < 2; ++c2) {
            uint32_t a0, b0, a1, b1;
            getAB(4 * c2 + 0, a0, b0); getAB(4 * c2 + 1, a1, b1);
            const uint32_t w0 = e4(a0, a1), w1 = e4(b0, b1);
            getAB(4 * c2 + 2, a0, b0); getAB(4 * c2 + 3, a1, b1);
            const uint32_t w2 = e4(a0, a1), w3 = e4(b0, b1);
            const uint32_t gran = (uint32_t)(2 * c2 + (m >> 1));
            stsm_x4(sb_u + (uint32_t)srowStg * 64u + ((gran ^ sw64) << 4), w0, w1, w2, w3);
          }
          continue;
        }
#endif
#if LF_WIDE_KV16_PACK
        if constexpr (PACK16) {
          const uint32_t sw64 = (uint32_t)((srowStg >> 1) & 3);
#pragma unroll
          for (int c2 = 0; c2 < 4; ++c2) {
            uint32_t a0, b0, a1, b1;
            getAB(2 * c2 + 0, a0, b0); getAB(2 * c2 + 1, a1, b1);
            const uint32_t headOff = (uint32_t)(c2 >> 1) * 4096u;
            const uint32_t gran = (uint32_t)(2 * (c2 & 1) + (m >> 1));
            stsm_x4(sb_u + headOff + (uint32_t)srowStg * 64u + ((gran ^ sw64) << 4), a0, b0, a1, b1);
          }
          continue;
        }
#endif
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          uint32_t a0, b0, a1, b1;
          getAB(2 * c2 + 0, a0, b0); getAB(2 * c2 + 1, a1, b1);
          const uint32_t gran = (uint32_t)(2 * c2 + (m >> 1));
          stsm_x4(sb_u + (uint32_t)srowStg * 128u + ((gran ^ swStg) << 4), a0, b0, a1, b1);
        }
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) {
        uint8_t* sb0 = sStage + (cw * 2 + 0) * STG_BUF;
        uint8_t* sb1 = sStage + (cw * 2 + 1) * STG_BUF;
#if LF_WIDE_KV16_PACK
        if constexpr (PACK16) {
          const int kt = myJ0 >> 6;
          auto storeKvHalf = [&](uint8_t* sb, int col) __attribute__((always_inline)) {
            const bool isV = col >= 2 * C;
            const int hh = (col - (isV ? 2 * C : C)) >> 5;
            const uint64_t gBase = (uint64_t)(p.kvPack
                + (((size_t)(myI >> 2) * (size_t)pt.tilesRow + (size_t)kt) * (size_t)p.heads + (size_t)hh) * 32768u
                + (uint32_t)(myI & 3) * 8192u + (isV ? 4096u : 0u));
            const uint32_t sU = smem_u32(sb);
            bulk_store(gBase,          sU,         4096u);
            bulk_store(gBase + 32768u, sU + 4096u, 4096u);
          };
          if constexpr ((C & 127) != 0) {
            const int c0 = colB, c1 = colB + 64;
            const bool e0 = (c0 < C || c0 >= 3 * C);
            const bool e1 = (c1 < C || c1 >= 3 * C);
            if (e0) { if (myI < p.n) tma_store_3d(&p.tm_vt, sb0, c0 < C ? c0 : (c0 - 2 * C), myJ0, myI); }
            else    { storeKvHalf(sb0, c0); }
            if (e1) { if (myI < p.n) tma_store_3d(&p.tm_vt, sb1, c1 < C ? c1 : (c1 - 2 * C), myJ0, myI); }
            else    { storeKvHalf(sb1, c1); }
          } else if (asE4B) {
            if (myI < p.n) {
              const int c0 = colB < C ? colB : (colB - 2 * C);
              tma_store_3d(&p.tm_vt, sb0, c0,      myJ0, myI);
              tma_store_3d(&p.tm_vt, sb1, c0 + 64, myJ0, myI);
            }
          } else {
            storeKvHalf(sb0, colB);
            storeKvHalf(sb1, colB + 64);
          }
          tma_commit();
        } else {
#endif
#if LF_Q16_BYTES
        if constexpr ((C & 127) != 0) {
          const int c0 = colB, c1 = colB + 64;
          const bool e0 = (p.q8s != 0.f) && (c0 < C || c0 >= 3 * C);
          const bool e1 = (p.q8s != 0.f) && (c1 < C || c1 >= 3 * C);
          if (e0) { tma_store_3d(&p.tm_vt, sb0, c0 < C ? c0 : (c0 + 3 * C), myJ0, myI); }
          else    { tma_store_3d(&p.tm_o,  sb0, c0,                         myJ0, myI); }
          if (e1) { tma_store_3d(&p.tm_vt, sb1, c1 < C ? c1 : (c1 + 3 * C), myJ0, myI); }
          else    { tma_store_3d(&p.tm_o,  sb1, c1,                         myJ0, myI); }
        } else if (asE4B) {
          const int c0 = colB < C ? colB : (colB + 3 * C);
          tma_store_3d(&p.tm_vt, sb0, c0,      myJ0, myI);
          tma_store_3d(&p.tm_vt, sb1, c0 + 64, myJ0, myI);
        } else
#endif
        {
          tma_store_3d(&p.tm_o, sb0, colB,      myJ0, myI);
          tma_store_3d(&p.tm_o, sb1, colB + 64, myJ0, myI);
        }
        tma_commit();
#if LF_WIDE_KV16_PACK
        }
#endif
      }
    };

    int curS = 1;
#pragma unroll 1
    for (int b = 0; b < NB; ++b) {
      mbar_wait(wInFull + curS, (wInPhMask >> curS) & 1u);
      wInPhMask ^= (1u << curS);
      uint32_t accH[32];
#pragma unroll
      for (int k = 0; k < K16; ++k) rsFence4(a[k]);
      wgmma_fence();
      rsProduct128H<K16>(accH, a, smem_desc128(smU + (uint32_t)(curS * SLOT)), std::make_integer_sequence<int, K16>{});
      wgmma_commit();
      if (elect) tma_wait_all();
      wgmma_wait0();
      rsFence32(accH);
#pragma unroll
      for (int k = 0; k < K16; ++k) rsFence4(a[k]);
      arriveCluster(wInEmpty + curS);
      epilogue128H_3d(accH, b);
      curS ^= 1;
    }

    if (p.bias) {
      float accB[8];
      mbar_wait(wInFull + curS, (wInPhMask >> curS) & 1u);
      wInPhMask ^= (1u << curS);
#pragma unroll
      for (int k = 0; k < K16; ++k) rsFence4(a[k]);
      wgmma_fence();
      rsProduct16B<K16>(accB, a, smem_desc128(smU + (uint32_t)(curS * SLOT)), std::make_integer_sequence<int, K16>{});
      wgmma_commit();
      wgmma_wait0();
      fence_regs(accB);
#pragma unroll
      for (int k = 0; k < K16; ++k) rsFence4(a[k]);
      arriveCluster(wInEmpty + curS);
      constexpr float L2E = 1.4426950408889634f;
#if LF_WIDE_KV16_PACK
      if (liveRowI) {
#else
      if (validTile) {
#endif
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int myJ = myJ0 + 16 * wiw + g + 8 * rr;
          if (myJ >= p.n) { continue; }
          const size_t bi = p.swap ? (size_t)myJ : (size_t)myI;
          const size_t bj = p.swap ? (size_t)myI : (size_t)myJ;
#pragma unroll
          for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int h = 8 * c + 2 * q + e;
              if (h < p.heads) { p.bias[((size_t)h * (size_t)p.n + bi) * (size_t)p.stride + bj] = __float2half(L2E * accB[4 * c + 2 * rr + e]); }
            }
          }
        }
      }
    }

    // Drain sStage TMA stores before producer refills sStage (= mprod ring) on next iteration!
    if (elect) tma_wait_all();
    named_bar_sync(bar, 128);
    if (elect) mbar_arrive(p2Done);
  }
  if (elect) tma_wait_all();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif

#if LF_WIDE_KV16_PACK
template <int CC, bool CL2, bool PACK16 = false>
static cudaError_t launchToutRowOne(int dev, int sms, const ParamsTout16& pt, cudaStream_t stream) {
  constexpr size_t sm = (size_t)LayTG16<CC>::SMEM;
  const int pairTiles = (pt.totalTiles + 1) / 2;
  if constexpr (CL2) {
    static LF_TLS int readyDev = -1;
    if (readyDev != dev) {
      cudaError_t e = cudaFuncSetAttribute((ginw90F16ToutRowK<CC, true, PACK16>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      if (e != cudaSuccess) return e;
      readyDev = dev;
    }
    const int clTiles = (pairTiles + 1) / 2;
    const unsigned grid = (unsigned)std::min(clTiles * 2, sms & ~1);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(NTHR);
    cfg.dynamicSmemBytes = sm; cfg.stream = stream;
    cudaLaunchAttribute attr[1]{};
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, (ginw90F16ToutRowK<CC, true, PACK16>), pt);
  } else {
    static LF_TLS int readyDev = -1;
    if (readyDev != dev) {
      cudaError_t e = cudaFuncSetAttribute((ginw90F16ToutRowK<CC, false, PACK16>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      if (e != cudaSuccess) return e;
      readyDev = dev;
    }
    const unsigned grid = (unsigned)std::min(pairTiles, sms);
    ginw90F16ToutRowK<CC, false, PACK16><<<grid, NTHR, sm, stream>>>(pt);
    return cudaGetLastError();
  }
}
#else
template <int CC, bool CL2>
static cudaError_t launchToutRowOne(int dev, int sms, const ParamsTout16& pt, cudaStream_t stream) {
  constexpr size_t sm = (size_t)LayTG16<CC>::SMEM;
  const int pairTiles = (pt.totalTiles + 1) / 2;
  if constexpr (CL2) {
    static LF_TLS int readyDev = -1;
    if (readyDev != dev) {
      cudaError_t e = cudaFuncSetAttribute((ginw90F16ToutRowK<CC, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      if (e != cudaSuccess) return e;
      readyDev = dev;
    }
    const int clTiles = (pairTiles + 1) / 2;
    const unsigned grid = (unsigned)std::min(clTiles * 2, sms & ~1);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(NTHR);
    cfg.dynamicSmemBytes = sm; cfg.stream = stream;
    cudaLaunchAttribute attr[1]{};
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, (ginw90F16ToutRowK<CC, true>), pt);
  } else {
    static LF_TLS int readyDev = -1;
    if (readyDev != dev) {
      cudaError_t e = cudaFuncSetAttribute((ginw90F16ToutRowK<CC, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      if (e != cudaSuccess) return e;
      readyDev = dev;
    }
    const unsigned grid = (unsigned)std::min(pairTiles, sms);
    ginw90F16ToutRowK<CC, false><<<grid, NTHR, sm, stream>>>(pt);
    return cudaGetLastError();
  }
}
#endif

cudaError_t launchF16ToutGinTU(int C, int sms, const ParamsTout16& pt, cudaStream_t stream) {
  bool clOk = false;
  int dev = -1;
  cudaError_t e = clusterLaunchOk(clOk, dev);
  if (e != cudaSuccess) return e;
  const int pairTiles = (pt.totalTiles + 1) / 2;
  const bool useCl2 = clOk && pairTiles >= 2;
  if (C == 320) {
#if LF_WIDE_KV16_PACK
    if (pt.g.kvPack != nullptr) {
      return useCl2 ? launchToutRowOne<320, true, true>(dev, sms, pt, stream) : launchToutRowOne<320, false, true>(dev, sms, pt, stream);
    }
#endif
    return useCl2 ? launchToutRowOne<320, true>(dev, sms, pt, stream) : launchToutRowOne<320, false>(dev, sms, pt, stream);
  }
#if (LF_TOUTW16_384 & 2)
  if (C == 384) {
    return useCl2 ? launchToutRowOne<384, true>(dev, sms, pt, stream) : launchToutRowOne<384, false>(dev, sms, pt, stream);
  }
#endif
  fprintf(stderr, "ginw90::launchF16ToutGinTU: unsupported width C=%d\n", C);
  return cudaErrorInvalidValue;
}

#endif  // LF_GINW90_TU

}  // namespace ginw90

#endif  // LF_TOUTW16_GIN16
