// opm90_af2_tu.cu - Dedicated sm_90a TU for Track A3+A4 AF2 Outer Product Mean kernels.
// Opt-out: -DLF_AF2_OPM90=0.
// Adapted from af3/src/opmfused90_tu.cu & af2/src/fast.cuh (Beer-Ware License Rev. 42).
#define LF_TLS thread_local
#define LF_OPM90AF2_TU 1
#include "opm90_af2.h"
#include "../../af3/src/tu_common.cuh"
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <atomic>

#ifndef LF_AF2_OPM90_MATRIX_EPILOGUE
#define LF_AF2_OPM90_MATRIX_EPILOGUE 1
#endif

#ifndef LF_AF2_OPM16_OPT
#define LF_AF2_OPM16_OPT 1
#endif

namespace opm90af2 {

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define O90_DEVI __device__ __forceinline__

O90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
O90_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
O90_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
O90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
O90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
O90_DEVI void tma2d(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1) : "memory");
}
O90_DEVI uint64_t desc128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
O90_DEVI void fence32(float* o) {
  asm volatile("" : "+f"(o[0]),"+f"(o[1]),"+f"(o[2]),"+f"(o[3]),"+f"(o[4]),"+f"(o[5]),"+f"(o[6]),"+f"(o[7]),
                    "+f"(o[8]),"+f"(o[9]),"+f"(o[10]),"+f"(o[11]),"+f"(o[12]),"+f"(o[13]),"+f"(o[14]),"+f"(o[15]),
                    "+f"(o[16]),"+f"(o[17]),"+f"(o[18]),"+f"(o[19]),"+f"(o[20]),"+f"(o[21]),"+f"(o[22]),"+f"(o[23]),
                    "+f"(o[24]),"+f"(o[25]),"+f"(o[26]),"+f"(o[27]),"+f"(o[28]),"+f"(o[29]),"+f"(o[30]),"+f"(o[31]));
}

template <int SD>
O90_DEVI void mmaSS64F16_f32(float (&d)[32], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 0, 1, 1, 0, 0;\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "l"(da), "l"(db));
  }
}

O90_DEVI void fence64(float* o) {
  asm volatile("" : "+f"(o[0]),"+f"(o[1]),"+f"(o[2]),"+f"(o[3]),"+f"(o[4]),"+f"(o[5]),"+f"(o[6]),"+f"(o[7]),
                    "+f"(o[8]),"+f"(o[9]),"+f"(o[10]),"+f"(o[11]),"+f"(o[12]),"+f"(o[13]),"+f"(o[14]),"+f"(o[15]),
                    "+f"(o[16]),"+f"(o[17]),"+f"(o[18]),"+f"(o[19]),"+f"(o[20]),"+f"(o[21]),"+f"(o[22]),"+f"(o[23]),
                    "+f"(o[24]),"+f"(o[25]),"+f"(o[26]),"+f"(o[27]),"+f"(o[28]),"+f"(o[29]),"+f"(o[30]),"+f"(o[31]),
                    "+f"(o[32]),"+f"(o[33]),"+f"(o[34]),"+f"(o[35]),"+f"(o[36]),"+f"(o[37]),"+f"(o[38]),"+f"(o[39]),
                    "+f"(o[40]),"+f"(o[41]),"+f"(o[42]),"+f"(o[43]),"+f"(o[44]),"+f"(o[45]),"+f"(o[46]),"+f"(o[47]),
                    "+f"(o[48]),"+f"(o[49]),"+f"(o[50]),"+f"(o[51]),"+f"(o[52]),"+f"(o[53]),"+f"(o[54]),"+f"(o[55]),
                    "+f"(o[56]),"+f"(o[57]),"+f"(o[58]),"+f"(o[59]),"+f"(o[60]),"+f"(o[61]),"+f"(o[62]),"+f"(o[63]));
}
O90_DEVI void fence64u(uint32_t* o) {
  asm volatile("" : "+r"(o[0]),"+r"(o[1]),"+r"(o[2]),"+r"(o[3]),"+r"(o[4]),"+r"(o[5]),"+r"(o[6]),"+r"(o[7]),
                    "+r"(o[8]),"+r"(o[9]),"+r"(o[10]),"+r"(o[11]),"+r"(o[12]),"+r"(o[13]),"+r"(o[14]),"+r"(o[15]),
                    "+r"(o[16]),"+r"(o[17]),"+r"(o[18]),"+r"(o[19]),"+r"(o[20]),"+r"(o[21]),"+r"(o[22]),"+r"(o[23]),
                    "+r"(o[24]),"+r"(o[25]),"+r"(o[26]),"+r"(o[27]),"+r"(o[28]),"+r"(o[29]),"+r"(o[30]),"+r"(o[31]),
                    "+r"(o[32]),"+r"(o[33]),"+r"(o[34]),"+r"(o[35]),"+r"(o[36]),"+r"(o[37]),"+r"(o[38]),"+r"(o[39]),
                    "+r"(o[40]),"+r"(o[41]),"+r"(o[42]),"+r"(o[43]),"+r"(o[44]),"+r"(o[45]),"+r"(o[46]),"+r"(o[47]),
                    "+r"(o[48]),"+r"(o[49]),"+r"(o[50]),"+r"(o[51]),"+r"(o[52]),"+r"(o[53]),"+r"(o[54]),"+r"(o[55]),
                    "+r"(o[56]),"+r"(o[57]),"+r"(o[58]),"+r"(o[59]),"+r"(o[60]),"+r"(o[61]),"+r"(o[62]),"+r"(o[63]));
}
O90_DEVI uint32_t habsMax2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.NaN.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b & 0x7fff7fffu));
  return r;
}

template <int SD>
O90_DEVI void mmaSS256E8_f16(uint32_t (&d)[64], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),
        "=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),
        "=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47]),
        "=r"(d[48]),"=r"(d[49]),"=r"(d[50]),"=r"(d[51]),"=r"(d[52]),"=r"(d[53]),"=r"(d[54]),"=r"(d[55]),
        "=r"(d[56]),"=r"(d[57]),"=r"(d[58]),"=r"(d[59]),"=r"(d[60]),"=r"(d[61]),"=r"(d[62]),"=r"(d[63])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
        "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
        "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
        "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
        "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
      : "l"(da), "l"(db));
  }
}

template <int SD>
O90_DEVI void mmaSS128E8_f32(float (&o)[64], uint64_t a, uint64_t b) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1;\n"
    : "+f"(o[0]),"+f"(o[1]),"+f"(o[2]),"+f"(o[3]),"+f"(o[4]),"+f"(o[5]),"+f"(o[6]),"+f"(o[7]),
      "+f"(o[8]),"+f"(o[9]),"+f"(o[10]),"+f"(o[11]),"+f"(o[12]),"+f"(o[13]),"+f"(o[14]),"+f"(o[15]),
      "+f"(o[16]),"+f"(o[17]),"+f"(o[18]),"+f"(o[19]),"+f"(o[20]),"+f"(o[21]),"+f"(o[22]),"+f"(o[23]),
      "+f"(o[24]),"+f"(o[25]),"+f"(o[26]),"+f"(o[27]),"+f"(o[28]),"+f"(o[29]),"+f"(o[30]),"+f"(o[31]),
      "+f"(o[32]),"+f"(o[33]),"+f"(o[34]),"+f"(o[35]),"+f"(o[36]),"+f"(o[37]),"+f"(o[38]),"+f"(o[39]),
      "+f"(o[40]),"+f"(o[41]),"+f"(o[42]),"+f"(o[43]),"+f"(o[44]),"+f"(o[45]),"+f"(o[46]),"+f"(o[47]),
      "+f"(o[48]),"+f"(o[49]),"+f"(o[50]),"+f"(o[51]),"+f"(o[52]),"+f"(o[53]),"+f"(o[54]),"+f"(o[55]),
      "+f"(o[56]),"+f"(o[57]),"+f"(o[58]),"+f"(o[59]),"+f"(o[60]),"+f"(o[61]),"+f"(o[62]),"+f"(o[63])
    : "l"(a), "l"(b));
}

template <int SD>
O90_DEVI void mmaSS256F16_f16(uint32_t (&d)[64], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),
        "=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),
        "=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47]),
        "=r"(d[48]),"=r"(d[49]),"=r"(d[50]),"=r"(d[51]),"=r"(d[52]),"=r"(d[53]),"=r"(d[54]),"=r"(d[55]),
        "=r"(d[56]),"=r"(d[57]),"=r"(d[58]),"=r"(d[59]),"=r"(d[60]),"=r"(d[61]),"=r"(d[62]),"=r"(d[63])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
        "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
        "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
        "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
        "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
      : "l"(da), "l"(db));
  }
}

O90_DEVI void fence32u(uint32_t* o) {
  asm volatile("" : "+r"(o[0]),"+r"(o[1]),"+r"(o[2]),"+r"(o[3]),"+r"(o[4]),"+r"(o[5]),"+r"(o[6]),"+r"(o[7]),
                    "+r"(o[8]),"+r"(o[9]),"+r"(o[10]),"+r"(o[11]),"+r"(o[12]),"+r"(o[13]),"+r"(o[14]),"+r"(o[15]),
                    "+r"(o[16]),"+r"(o[17]),"+r"(o[18]),"+r"(o[19]),"+r"(o[20]),"+r"(o[21]),"+r"(o[22]),"+r"(o[23]),
                    "+r"(o[24]),"+r"(o[25]),"+r"(o[26]),"+r"(o[27]),"+r"(o[28]),"+r"(o[29]),"+r"(o[30]),"+r"(o[31]));
}
O90_DEVI uint32_t packH(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
O90_DEVI uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r;
}
O90_DEVI void mmaSS128E8_f16(uint32_t (&d)[32], uint64_t a, uint64_t b) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
      "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
    : "l"(a), "l"(b));
}
O90_DEVI void mmaSS128F16_f16(uint32_t (&d)[32], uint64_t a, uint64_t b) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
      "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
    : "l"(a), "l"(b));
}
O90_DEVI void mmaSS128F16_f32(float (&o)[64], uint64_t a, uint64_t b) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n"
    : "+f"(o[0]),"+f"(o[1]),"+f"(o[2]),"+f"(o[3]),"+f"(o[4]),"+f"(o[5]),"+f"(o[6]),"+f"(o[7]),
      "+f"(o[8]),"+f"(o[9]),"+f"(o[10]),"+f"(o[11]),"+f"(o[12]),"+f"(o[13]),"+f"(o[14]),"+f"(o[15]),
      "+f"(o[16]),"+f"(o[17]),"+f"(o[18]),"+f"(o[19]),"+f"(o[20]),"+f"(o[21]),"+f"(o[22]),"+f"(o[23]),
      "+f"(o[24]),"+f"(o[25]),"+f"(o[26]),"+f"(o[27]),"+f"(o[28]),"+f"(o[29]),"+f"(o[30]),"+f"(o[31]),
      "+f"(o[32]),"+f"(o[33]),"+f"(o[34]),"+f"(o[35]),"+f"(o[36]),"+f"(o[37]),"+f"(o[38]),"+f"(o[39]),
      "+f"(o[40]),"+f"(o[41]),"+f"(o[42]),"+f"(o[43]),"+f"(o[44]),"+f"(o[45]),"+f"(o[46]),"+f"(o[47]),
      "+f"(o[48]),"+f"(o[49]),"+f"(o[50]),"+f"(o[51]),"+f"(o[52]),"+f"(o[53]),"+f"(o[54]),"+f"(o[55]),
      "+f"(o[56]),"+f"(o[57]),"+f"(o[58]),"+f"(o[59]),"+f"(o[60]),"+f"(o[61]),"+f"(o[62]),"+f"(o[63])
    : "l"(a), "l"(b));
}

O90_DEVI void decodeTile2D(int tile, int nI, int nJ, int& ib, int& jb) {
  // Column-swath G_J=16: keeps 16*256 KB = 4 MB active R swath + 32.8 MB L inside H200's 50 MB L2!
  constexpr int GJ = 16;
  const int grpTiles = nI * GJ;
  const int grp = tile / grpTiles;
  const int j0 = grp * GJ;
  const int gW = min(GJ, nJ - j0);
  const int loc = tile - grp * grpTiles;
  const int iRow = loc / gW;
  const int jLoc = loc - iRow * gW;
  ib = (grp & 1) ? (nI - 1 - iRow) : iRow;
  jb = j0 + jLoc;
}
#if LF_AF2_OPM16_OPT
O90_DEVI void decodeTile2DAdaptive(int tile, int nI, int nJ, int& ib, int& jb, int gJ) {
  const int grpTiles = nI * gJ;
  const int grp = tile / grpTiles;
  const int j0 = grp * gJ;
  const int gW = min(gJ, nJ - j0);
  const int loc = tile - grp * grpTiles;
  const int iRow = loc / gW;
  const int jLoc = loc - iRow * gW;
  ib = (grp & 1) ? (nI - 1 - iRow) : iRow;
  jb = j0 + jLoc;
}
#endif

O90_DEVI void cpAsync16(void* dst, const void* src, bool ok) {
  uint32_t d = su(dst);
  if (ok) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src) : "memory");
  else    *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
}
O90_DEVI void ldsm4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)) : "memory");
}
O90_DEVI void ldsm4t(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)) : "memory");
}
O90_DEVI void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

O90_DEVI uint32_t outSw(int pr, int c16) {
  return (uint32_t)pr * 256u + (uint32_t)((c16 ^ (pr & 15)) << 4);
}
O90_DEVI void prefetchPairHalf(const Opm3WgParams& p, uint8_t* sOutB, int prBase, int grp16, int l16, int iBase, int jBase) {
  const int ch8 = l16 * 8;
#pragma unroll
  for (int pr = prBase + grp16; pr < prBase + 32; pr += 8) {
    const int gi = iBase + (pr & 7), gj = jBase + (pr >> 3);
    const void* src = p.pair + ((size_t)gi * p.n + gj) * 128 + ch8;
    cpAsync16(sOutB + outSw(pr, l16), src, gi < p.n && gj < p.n);
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

// Single-pass coalesced 64-pair epilogue (16 KiB myP0+myP1, XOR-swizzled = 0 bank conflicts!) +
// optional fused lnHeads H=8 pair bias output (transposed sBW = 0 conflicts per half-warp).
// Assumes prefetchPairHalf(0) and prefetchPairHalf(32) have been committed before entry!
template <bool FUSE_BIAS, bool Y_HACC = false>
O90_DEVI void opm3WgEpilogue(const Opm3WgParams& p, uint8_t* sOutB, const float* sBias,
                             const half* sBW,
                             const float* accY, const uint32_t* accYH, int cw, int wiw, int lane, int g, int tig,
                             int iBase, int jBase, uint32_t& outOvf) {
  const int ltid = (wiw << 5) | lane;
  const int grp16 = ltid >> 4, l16 = ltid & 15, ch8 = l16 * 8;
  const int pr0 = wiw * 16 + g, pr1 = pr0 + 8;
  const int gi0 = iBase + (pr0 & 7), gj0 = jBase + (pr0 >> 3);
  const int gi1 = iBase + (pr1 & 7), gj1 = jBase + (pr1 >> 3);
  const float n0 = (gi0 < p.n && gj0 < p.n) ? __ldg(p.norm + (size_t)gi0 * p.n + gj0) : 0.f;
  const float n1 = (gi1 < p.n && gj1 < p.n) ? __ldg(p.norm + (size_t)gi1 * p.n + gj1) : 0.f;
  const float inv0 = 1.f / (1e-3f + n0), inv1 = 1.f / (1e-3f + n1);

  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");

  const bool ok0 = (gi0 < p.n && gj0 < p.n), ok1 = (gi1 < p.n && gj1 < p.n);
#if LF_AF2_OPM90_MATRIX_EPILOGUE
  // Lane 8*d+g supplies the row for register d of lanes 4*g through 4*g+3.
  // For d=2*c+r, lane 4*g+tig gets two channels starting at 8*(2*i+c)+2*tig
  // in row pr0+8*r. Since c is 0 or 1, outSw(row, 2*i+c) = outSw(row, c) ^ (i<<5).
  const int row = wiw * 16 + (lane & 15);
  const uint32_t base = outSw(row, lane >> 4);
  uint32_t pairs[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    ldsm4(pairs[i], sOutB + (base ^ (i << 5)));

  uint32_t ovf[2] = {};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    auto& bits = pairs[i];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const float2 bv = *reinterpret_cast<const float2*>(sBias + (2 * i + c) * 8 + tig * 2);
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int d = 2 * c + r, idx = 4 * i + d;
        const float inv = r ? inv1 : inv0;
        // Widen BF16 by appending 16 zero bits to each field.
        const float lo = __uint_as_float(bits[d] << 16);
        const float hi = __uint_as_float(bits[d] & 0xffff0000u);
        float2 y;
        if constexpr (Y_HACC) y = __half22float2(*reinterpret_cast<const half2*>(&accYH[idx]));
        else y = make_float2(accY[2 * idx], accY[2 * idx + 1]);
        const float v0 = (bv.x + p.up * y.x) * inv;
        const float v1 = (bv.y + p.up * y.y) * inv;
        const __nv_bfloat162 res = __floats2bfloat162_rn(lo + v0, hi + v1);
        bits[d] = *reinterpret_cast<const uint32_t*>(&res);
        ovf[r] |= (bits[d] & 0x7f807f80u) + 0x00800080u;
      }
    }
    uint8_t* tile = sOutB + (base ^ (i << 5));
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(su(tile)), "r"(bits[0]), "r"(bits[1]), "r"(bits[2]), "r"(bits[3]) : "memory");
  }
  // The matrix stores also update padding. Readback skips it, so mask its flags here.
  outOvf |= (ok0 ? ovf[0] : 0u) | (ok1 ? ovf[1] : 0u);
#else
#pragma unroll
  for (int k8 = 0; k8 < 16; ++k8) {
    const int ch = k8 * 8 + tig * 2;
    const float2 bv = *reinterpret_cast<const float2*>(sBias + ch);
    if (ok0) {
      __nv_bfloat162* r0 = reinterpret_cast<__nv_bfloat162*>(sOutB + outSw(pr0, k8) + tig * 4);
      const float2 cf = __bfloat1622float2(*r0);
      float a0, a1;
      if constexpr (Y_HACC) {
        const float2 y01 = __half22float2(*reinterpret_cast<const half2*>(&accYH[k8 * 2 + 0]));
        a0 = y01.x; a1 = y01.y;
      } else {
        a0 = accY[k8 * 4 + 0]; a1 = accY[k8 * 4 + 1];
      }
      const float v0 = (bv.x + p.up * a0) * inv0;
      const float v1 = (bv.y + p.up * a1) * inv0;
      const __nv_bfloat162 res = __floats2bfloat162_rn(cf.x + v0, cf.y + v1);
      outOvf |= (*reinterpret_cast<const uint32_t*>(&res) & 0x7f807f80u) + 0x00800080u;
      *r0 = res;
    }
    if (ok1) {
      __nv_bfloat162* r1 = reinterpret_cast<__nv_bfloat162*>(sOutB + outSw(pr1, k8) + tig * 4);
      const float2 cf = __bfloat1622float2(*r1);
      float a2, a3;
      if constexpr (Y_HACC) {
        const float2 y23 = __half22float2(*reinterpret_cast<const half2*>(&accYH[k8 * 2 + 1]));
        a2 = y23.x; a3 = y23.y;
      } else {
        a2 = accY[k8 * 4 + 2]; a3 = accY[k8 * 4 + 3];
      }
      const float v2 = (bv.x + p.up * a2) * inv1;
      const float v3 = (bv.y + p.up * a3) * inv1;
      const __nv_bfloat162 res = __floats2bfloat162_rn(cf.x + v2, cf.y + v3);
      outOvf |= (*reinterpret_cast<const uint32_t*>(&res) & 0x7f807f80u) + 0x00800080u;
      *r1 = res;
    }
  }
#endif
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");

  float sc8[8], of8[8];
  if constexpr (FUSE_BIAS) {
    *reinterpret_cast<float4*>(sc8)     = __ldg(reinterpret_cast<const float4*>(p.bLnS + ch8));
    *reinterpret_cast<float4*>(sc8 + 4) = __ldg(reinterpret_cast<const float4*>(p.bLnS + ch8 + 4));
    *reinterpret_cast<float4*>(of8)     = __ldg(reinterpret_cast<const float4*>(p.bLnO + ch8));
    *reinterpret_cast<float4*>(of8 + 4) = __ldg(reinterpret_cast<const float4*>(p.bLnO + ch8 + 4));
  }
#pragma unroll
  for (int pr = grp16; pr < 64; pr += 8) {
    const int gi = iBase + (pr & 7), gj = jBase + (pr >> 3);
    if (gi < p.n && gj < p.n) {
      const uint4 u = *reinterpret_cast<const uint4*>(sOutB + outSw(pr, l16));
      void* dst = p.pair + ((size_t)gi * p.n + gj) * 128 + ch8;
      asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
                   :: "l"(dst), "r"(u.x), "r"(u.y), "r"(u.z), "r"(u.w) : "memory");
      if constexpr (FUSE_BIAS) {
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
        float vf[8];
        float sm = 0.f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(bp[e]);
          vf[2 * e] = f.x; vf[2 * e + 1] = f.y;
          sm += f.x + f.y;
        }
        const uint32_t hwMask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
#pragma unroll
        for (int off = 8; off; off >>= 1) sm += __shfl_xor_sync(hwMask, sm, off);
        const float mean = sm * (1.f / 128.f);
        float vr = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = vf[e] - mean; vr = fmaf(d, d, vr); }
#pragma unroll
        for (int off = 8; off; off >>= 1) vr += __shfl_xor_sync(hwMask, vr, off);
        const float inv = rsqrtf(vr * (1.f / 128.f) + 1e-5f);
        float accH[8] = {};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float xn = (vf[e] - mean) * inv * sc8[e] + of8[e];
          const uint4 w4 = *reinterpret_cast<const uint4*>(sBW + (e * 16 + l16) * 8);
          const half2* wh = reinterpret_cast<const half2*>(&w4);
#pragma unroll
          for (int h2 = 0; h2 < 4; ++h2) {
            const float2 wf = __half22float2(wh[h2]);
            accH[2 * h2]     = fmaf(xn, wf.x, accH[2 * h2]);
            accH[2 * h2 + 1] = fmaf(xn, wf.y, accH[2 * h2 + 1]);
          }
        }
#pragma unroll
        for (int h = 0; h < 8; ++h) {
#pragma unroll
          for (int off = 8; off; off >>= 1) accH[h] += __shfl_xor_sync(hwMask, accH[h], off);
        }
        if (l16 < 8) {
          const int h = l16;
          float val = (h == 0) ? accH[0] : (h == 1) ? accH[1] : (h == 2) ? accH[2] : (h == 3) ? accH[3]
                    : (h == 4) ? accH[4] : (h == 5) ? accH[5] : (h == 6) ? accH[6] : accH[7];
          const size_t rowOff = ((size_t)h * p.n + gi) * p.biasStride;
          p.biasOut[rowOff + gj] = __float2half(fmaxf(val * 1.4426950408889634f, -6e4f));
          if (gj == p.n - 1) {
            for (int pad = p.n; pad < p.biasStride; ++pad)
              p.biasOut[rowOff + pad] = __float2half(0.f);
          }
        }
      }
    }
  }
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
}
#endif

// =================================================================================================
// Shared SMEM Layout for Double-Buffered 3-WG OPM (FP8 and FP16) + Fused lnHeads H=8 (Track A11-1)
//   sLR:   2 * 56 KiB = 112 KiB (NST_LR=2)
//   sP:    3 * 16 KiB =  48 KiB (2 slabs x 8 KiB per WG -> Phase-2 overlap + 1-pass 64-pair epilogue!)
//   sW:    4 * 16 KiB =  64 KiB (NST_W3=4 -> ZERO WG0 stall on 4xW in opm16 + power-of-2 ring!)
//   sBias: 512 B + sBW 2 KiB (transposed) + bars 128 B -> Total = 232,064 B <= 232,448 B!
// =================================================================================================
constexpr int L_WG     = 64 * 128;                // 8 KiB
constexpr int R_B      = 256 * 128;               // 32 KiB
constexpr int LR_B3    = 3 * L_WG + R_B;          // 56 KiB
constexpr int NST_LR   = 2;
constexpr int P_WG     = 64 * 128;                // 8 KiB (1 slab)
constexpr int P_WG2    = 2 * P_WG;                // 16 KiB (2 slabs = 64 pairs x 128 bf16)
constexpr int W_B      = 128 * 128;               // 16 KiB
constexpr int NST_W3   = 4;
constexpr int O_LR3    = 0;
constexpr int O_P3     = O_LR3 + NST_LR * LR_B3;  // 112 KiB
constexpr int O_W3     = O_P3  + 3 * P_WG2;       // 160 KiB
constexpr int O_BI3    = O_W3  + NST_W3 * W_B;    // 224 KiB (229,376 B)
constexpr int O_BW     = O_BI3 + 128 * 4;         // 229,888 B (2,048 B transposed [8 e][16 l16][8 h])
constexpr int O_BR3    = O_BW + 128 * 8 * 2;      // 231,936 B
constexpr int SMEM_3WG = O_BR3 + 128;             // 232,064 B <= 232,448 B!
static_assert((2 * NST_LR + 2 * NST_W3) * 8 <= 128, "opm3Wg barriers");
static_assert(SMEM_3WG <= 232448, "opm3Wg shared memory");

// =================================================================================================
// Kernel 1: opm8Fused3WgP8K<FUSE_BIAS> (Track A11-1: FP8 24i x 8j, NST_W3=4, cross-cb P2/P1 overlap,
//           stmatrix FP8 staging, overlapped cp.async + XOR-swizzled epilogue + fused lnHeads H=8)
// =================================================================================================
template <bool FUSE_BIAS>
__global__ void __launch_bounds__(512, 1) opm8Fused3WgP8K(const __grid_constant__ Opm3WgParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sLR   = smem + O_LR3;
  uint8_t* sP    = smem + O_P3;
  uint8_t* sW    = smem + O_W3;
  float* sBias   = reinterpret_cast<float*>(smem + O_BI3);
  half*  sBW     = reinterpret_cast<half*>(smem + O_BW);
  uint64_t* lrFull  = reinterpret_cast<uint64_t*>(smem + O_BR3);
  uint64_t* lrEmpty = lrFull + NST_LR;
  uint64_t* wFull   = lrEmpty + NST_LR;
  uint64_t* wEmpty  = wFull + NST_W3;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid < 128) {
    sBias[tid] = p.bias[tid];
    if constexpr (FUSE_BIAS) {
      const int l16i = tid >> 3, ei = tid & 7;
      *reinterpret_cast<uint4*>(sBW + (ei * 16 + l16i) * 8) = *reinterpret_cast<const uint4*>(p.bW16 + tid * 16);
    }
  }
  if (tid == 0) {
    for (int s = 0; s < NST_LR; ++s) { barInit(lrFull + s, 1); barInit(lrEmpty + s, 12); }
    for (int s = 0; s < NST_W3; ++s) { barInit(wFull + s, 1);  barInit(wEmpty + s, 12); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  const int nS = p.Sp >> 7;

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (tid == 0) {
      int uLR = 0, uW = 0;
      auto loadW3 = [&](int cb, int wk) __attribute__((always_inline)) {
        const int ws = uW & 3;
        if (uW >= NST_W3) barWait(wEmpty + ws, ((uW >> 2) - 1) & 1);
        barExpect(wFull + ws, W_B);
        tma2d(su(sW + ws * W_B), &p.tmW, wFull + ws, cb * 256 + wk * 128, 0);
        ++uW;
      };
      for (int tile = (int)blockIdx.x; tile < p.totalTiles; tile += (int)gridDim.x) {
        int ib, jb; decodeTile2D(tile, p.nI, p.nJ, ib, jb);
        const int rRow0 = jb * 256;
        for (int cb = 0; cb < 4; ++cb) {
          const int lRow0 = (ib * 3 + 0) * 256 + cb * 64;
          const int lRow1 = (ib * 3 + 1) * 256 + cb * 64;
          const int lRow2 = (ib * 3 + 2) * 256 + cb * 64;
          for (int ks = 0; ks < nS; ++ks, ++uLR) {
            const int s = uLR & 1;
            if (uLR >= NST_LR) barWait(lrEmpty + s, ((uLR >> 1) - 1) & 1);
            const uint32_t st = su(sLR + s * LR_B3);
            barExpect(lrFull + s, LR_B3);
            tma2d(st,                    &p.tmL, lrFull + s, ks * 128, lRow0);
            tma2d(st + L_WG,             &p.tmL, lrFull + s, ks * 128, lRow1);
            tma2d(st + 2 * L_WG,         &p.tmL, lrFull + s, ks * 128, lRow2);
            tma2d(st + 3 * L_WG,         &p.tmR, lrFull + s, ks * 128, rRow0);
            tma2d(st + 3 * L_WG + 16384, &p.tmR, lrFull + s, ks * 128, rRow0 + 128);
            if (nS >= 2) {
              if (ks == nS - 2) loadW3(cb, 0);
              if (ks == nS - 1) loadW3(cb, 1);
            }
          }
          if (nS < 2) { loadW3(cb, 0); loadW3(cb, 1); }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const int g = lane >> 2, tig = lane & 3;
  uint8_t* myP0 = sP + cw * P_WG2;
  uint8_t* myP1 = myP0 + P_WG;
  const uint32_t lBase0 = su(sLR + cw * L_WG);
  const uint32_t rBase0 = su(sLR + 3 * L_WG);
  const uint32_t wBase0 = su(sW);
  int uLR = 0, uW = 0;

  auto stageP8 = [&](const uint32_t (&accP)[64], uint32_t& ovfP) __attribute__((always_inline)) {
    const uint32_t dnH = packH(p.down, p.down);
    const uint32_t dstPu = su((wiw >> 1) ? myP1 : myP0);
    const uint32_t cBase = (uint32_t)(wiw & 1) * 4u;
    const int sr = lane & 7, smq = lane >> 3;
    const uint32_t stOffE8 = (uint32_t)(sr * 128 + (((cBase + (uint32_t)smq) ^ (uint32_t)sr) << 4));
    const int shflIdx = (lane & ~3) | ((tig & 1) << 1) | (tig >> 1);
    auto packStm = [&](uint16_t qA, uint16_t qB) __attribute__((always_inline)) -> uint32_t {
      const uint32_t w = (uint32_t)qA | ((uint32_t)qB << 16);
      const uint32_t w1 = __shfl_xor_sync(0xffffffffu, w, 1);
      const uint32_t pr = (tig & 1) ? __byte_perm(w1, w, 0x7632) : __byte_perm(w, w1, 0x5410);
      return __shfl_sync(0xffffffffu, pr, shflIdx);
    };
#pragma unroll
    for (int jl = 0; jl < 8; ++jl) {
      uint16_t q0[4], q1[4];
#pragma unroll
      for (int e4 = 0; e4 < 4; ++e4) {
        const int k8 = jl * 4 + e4;
        const uint32_t s0 = hmul2(accP[k8 * 2 + 0], dnH);
        const uint32_t s1 = hmul2(accP[k8 * 2 + 1], dnH);
        ovfP = habsMax2(ovfP, s0);
        ovfP = habsMax2(ovfP, s1);
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(q0[e4]) : "r"(s0));
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(q1[e4]) : "r"(s1));
      }
      const uint32_t r0 = packStm(q0[0], q0[1]);
      const uint32_t r1 = packStm(q0[2], q0[3]);
      const uint32_t r2 = packStm(q1[0], q1[1]);
      const uint32_t r3 = packStm(q1[2], q1[3]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                   :: "r"(dstPu + stOffE8 + (uint32_t)(jl * 1024)), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
  };

  for (int tile = (int)blockIdx.x; tile < p.totalTiles; tile += (int)gridDim.x) {
    int ib, jb; decodeTile2D(tile, p.nI, p.nJ, ib, jb);
    const int iBase = ib * 24 + cw * 8, jBase = jb * 8;
    uint32_t accYH[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) accYH[i] = 0u;
    fence32u(accYH);
    uint32_t ovfH = 0u, ovfP = 0u, outOvf = 0u;
    int pendW0 = -1, pendW1 = -1;

    auto stepCb8 = [&](auto isFirstTag, auto isLastTag) __attribute__((always_inline)) {
      constexpr bool IS_FIRST = decltype(isFirstTag)::value;
      constexpr bool IS_LAST  = decltype(isLastTag)::value;
      uint32_t accP[64];
      int prevS;
      if constexpr (IS_FIRST) {
        const int s = uLR & 1;
        barWait(lrFull + s, (uLR >> 1) & 1);
        const uint64_t dl0 = desc128(lBase0 + (uint32_t)(s * LR_B3));
        const uint64_t dr0 = desc128(rBase0 + (uint32_t)(s * LR_B3));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaSS256E8_f16<0>(accP, dl0,     dr0);
        mmaSS256E8_f16<1>(accP, dl0 + 2, dr0 + 2);
        mmaSS256E8_f16<1>(accP, dl0 + 4, dr0 + 4);
        mmaSS256E8_f16<1>(accP, dl0 + 6, dr0 + 6);
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        prevS = s; ++uLR;
#pragma unroll 1
        for (int ks = 1; ks < nS; ++ks, ++uLR) {
          const int s2 = uLR & 1;
          barWait(lrFull + s2, (uLR >> 1) & 1);
          const uint64_t dl = desc128(lBase0 + (uint32_t)(s2 * LR_B3));
          const uint64_t dr = desc128(rBase0 + (uint32_t)(s2 * LR_B3));
          asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
          mmaSS256E8_f16<1>(accP, dl,     dr);
          mmaSS256E8_f16<1>(accP, dl + 2, dr + 2);
          mmaSS256E8_f16<1>(accP, dl + 4, dr + 4);
          mmaSS256E8_f16<1>(accP, dl + 6, dr + 6);
          asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (lane == 0) barArrive(lrEmpty + prevS);
          prevS = s2;
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fence64u(accP);
        if (lane == 0) barArrive(lrEmpty + prevS);
      } else {
        const int s0 = uLR & 1;
        barWait(lrFull + s0, (uLR >> 1) & 1);
        const uint64_t dl0 = desc128(lBase0 + (uint32_t)(s0 * LR_B3));
        const uint64_t dr0 = desc128(rBase0 + (uint32_t)(s0 * LR_B3));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaSS256E8_f16<0>(accP, dl0,     dr0);
        mmaSS256E8_f16<1>(accP, dl0 + 2, dr0 + 2);
        mmaSS256E8_f16<1>(accP, dl0 + 4, dr0 + 4);
        mmaSS256E8_f16<1>(accP, dl0 + 6, dr0 + 6);
        asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 2;\n" ::: "memory");
        if (lane == 0) barArrive(wEmpty + pendW0);
        prevS = s0; ++uLR;
        if (nS == 1) {
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fence32u(accYH);
          if (lane == 0) barArrive(wEmpty + pendW1);
          asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
          fence64u(accP);
          if (lane == 0) barArrive(lrEmpty + prevS);
        } else {
          const int s1 = uLR & 1;
          barWait(lrFull + s1, (uLR >> 1) & 1);
          const uint64_t dl1 = desc128(lBase0 + (uint32_t)(s1 * LR_B3));
          const uint64_t dr1 = desc128(rBase0 + (uint32_t)(s1 * LR_B3));
          asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
          mmaSS256E8_f16<1>(accP, dl1,     dr1);
          mmaSS256E8_f16<1>(accP, dl1 + 2, dr1 + 2);
          mmaSS256E8_f16<1>(accP, dl1 + 4, dr1 + 4);
          mmaSS256E8_f16<1>(accP, dl1 + 6, dr1 + 6);
          asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 2;\n" ::: "memory");
          fence32u(accYH);
          if (lane == 0) barArrive(wEmpty + pendW1);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (lane == 0) barArrive(lrEmpty + prevS);
          prevS = s1; ++uLR;
#pragma unroll 1
          for (int ks = 2; ks < nS; ++ks, ++uLR) {
            const int s2 = uLR & 1;
            barWait(lrFull + s2, (uLR >> 1) & 1);
            const uint64_t dl = desc128(lBase0 + (uint32_t)(s2 * LR_B3));
            const uint64_t dr = desc128(rBase0 + (uint32_t)(s2 * LR_B3));
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            mmaSS256E8_f16<1>(accP, dl,     dr);
            mmaSS256E8_f16<1>(accP, dl + 2, dr + 2);
            mmaSS256E8_f16<1>(accP, dl + 4, dr + 4);
            mmaSS256E8_f16<1>(accP, dl + 6, dr + 6);
            asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            if (lane == 0) barArrive(lrEmpty + prevS);
            prevS = s2;
          }
          asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
          fence64u(accP);
          if (lane == 0) barArrive(lrEmpty + prevS);
        }
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      }

      stageP8(accP, ovfP);

      const int ws0 = uW & 3;
      const int ws1 = (uW + 1) & 3;
      barWait(wFull + ws0, (uW >> 2) & 1);
      const uint64_t dp0 = desc128(su(myP0));
      const uint64_t dw0 = desc128(wBase0 + (uint32_t)(ws0 * W_B));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      mmaSS128E8_f16(accYH, dp0,     dw0);
      mmaSS128E8_f16(accYH, dp0 + 2, dw0 + 2);
      mmaSS128E8_f16(accYH, dp0 + 4, dw0 + 4);
      mmaSS128E8_f16(accYH, dp0 + 6, dw0 + 6);
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");

      barWait(wFull + ws1, ((uW + 1) >> 2) & 1);
      const uint64_t dp1 = desc128(su(myP1));
      const uint64_t dw1 = desc128(wBase0 + (uint32_t)(ws1 * W_B));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      mmaSS128E8_f16(accYH, dp1,     dw1);
      mmaSS128E8_f16(accYH, dp1 + 2, dw1 + 2);
      mmaSS128E8_f16(accYH, dp1 + 4, dw1 + 4);
      mmaSS128E8_f16(accYH, dp1 + 6, dw1 + 6);
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      uW += 2;
      if constexpr (!IS_LAST) {
        pendW0 = ws0; pendW1 = ws1;
      } else {
        const int ltid = (wiw << 5) | lane;
        const int grp16 = ltid >> 4, l16 = ltid & 15;
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lane == 0) barArrive(wEmpty + ws0);
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        prefetchPairHalf(p, myP0, 0, grp16, l16, iBase, jBase);
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fence32u(accYH);
        if (lane == 0) barArrive(wEmpty + ws1);
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        prefetchPairHalf(p, myP0, 32, grp16, l16, iBase, jBase);
      }
    };
    stepCb8(std::true_type{}, std::false_type{});
#pragma unroll 1
    for (int cb = 1; cb < 3; ++cb) stepCb8(std::false_type{}, std::false_type{});
    stepCb8(std::false_type{}, std::true_type{});

#pragma unroll
    for (int k = 0; k < 32; ++k) ovfH = habsMax2(ovfH, accYH[k]);

    opm3WgEpilogue<FUSE_BIAS, true>(p, myP0, sBias, sBW,
                                    nullptr, accYH, cw, wiw, lane, g, tig, iBase, jBase, outOvf);

    const uint32_t hBad = (((ovfH & 0x7c00u) == 0x7c00u) || ((ovfH & 0x7c000000u) == 0x7c000000u)) ? 1u : 0u;
    const uint32_t pBad = __hgtu2_mask(*reinterpret_cast<const __half2*>(&ovfP), __float2half2_rn(448.f));
    if ((hBad || pBad || (outOvf & 0x80008000u)) && p.pvOvf) atomicExch(p.pvOvf, 1u);
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// Kernel 2: opm16Fused3WgAf2K<FUSE_BIAS> (Track A11-1: FP16 24i x 8j, NST_W3=4 zero-stall WG0,
//           cross-cb P2/P1 WGMMA overlap, overlapped cp.async + XOR-swizzled epilogue + fused lnHeads H=8)
// =================================================================================================
#if LF_AF2_OPM16_OPT
// 3-stage sLR ring (168 KiB) + 1-slab sP (24 KiB) + 2-stage sW (32 KiB) = 232,064 B <= 232,448 B.
// Aliases held sLR[lastS] (56 KiB >= 48 KiB) for early pair prefetch overlapped behind cb=3 Phase-2 WGMMAs,
// hides 4-way accP overflow check behind in-flight WGMMA 3, and adapts column swath gJ to keep active Rt16 <= 16 MiB.
constexpr int NST_LR_16 = 3;
constexpr int NST_W_16  = 2;
constexpr int O_LR_16   = 0;
constexpr int O_P_16    = O_LR_16 + NST_LR_16 * LR_B3;  // 172,032 B (168 KiB)
constexpr int O_W_16    = O_P_16  + 3 * P_WG;           // 196,608 B (192 KiB)
constexpr int O_BI_16   = O_W_16  + NST_W_16 * W_B;     // 229,376 B (224 KiB)
constexpr int O_BW_16   = O_BI_16 + 128 * 4;            // 229,888 B
constexpr int O_BR_16   = O_BW_16 + 128 * 8 * 2;        // 231,936 B
constexpr int SMEM_16   = O_BR_16 + 128;                // 232,064 B == SMEM_3WG <= 232,448 B
static_assert((2 * NST_LR_16 + 2 * NST_W_16) * 8 <= 128, "opm16Opt barriers");
static_assert(SMEM_16 <= 232448, "opm16Opt shared memory");

template <bool FUSE_BIAS>
__global__ void __launch_bounds__(512, 1) opm16Fused3WgAf2K(const __grid_constant__ Opm3WgParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sLR   = smem + O_LR_16;
  uint8_t* sP    = smem + O_P_16;
  uint8_t* sW    = smem + O_W_16;
  float* sBias   = reinterpret_cast<float*>(smem + O_BI_16);
  half*  sBW     = reinterpret_cast<half*>(smem + O_BW_16);
  uint64_t* lrFull  = reinterpret_cast<uint64_t*>(smem + O_BR_16);
  uint64_t* lrEmpty = lrFull + NST_LR_16;
  uint64_t* wFull   = lrEmpty + NST_LR_16;
  uint64_t* wEmpty  = wFull + NST_W_16;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid < 128) {
    sBias[tid] = p.bias[tid];
    if constexpr (FUSE_BIAS) {
      const int l16i = tid >> 3, ei = tid & 7;
      *reinterpret_cast<uint4*>(sBW + (ei * 16 + l16i) * 8) = *reinterpret_cast<const uint4*>(p.bW16 + tid * 16);
    }
  }
  if (tid == 0) {
    for (int s = 0; s < NST_LR_16; ++s) { barInit(lrFull + s, 1); barInit(lrEmpty + s, 12); }
    for (int s = 0; s < NST_W_16; ++s)  { barInit(wFull + s, 1);  barInit(wEmpty + s, 12); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  const int nS = p.Sp >> 6;
  const int gJ = min(16, max(6, 32768 / p.Sp));

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (tid == 0) {
      int lrS = 0, lrPh = 0, lrCnt = 0, uW = 0;
      auto loadW2 = [&](int cb, int wk) __attribute__((always_inline)) {
        const int ws = uW & 1;
        if (uW >= NST_W_16) barWait(wEmpty + ws, ((uW >> 1) - 1) & 1);
        barExpect(wFull + ws, W_B);
        tma2d(su(sW + ws * W_B), &p.tmW, wFull + ws, cb * 256 + wk * 64, 0);
        ++uW;
      };
      for (int tile = (int)blockIdx.x; tile < p.totalTiles; tile += (int)gridDim.x) {
        int ib, jb; decodeTile2DAdaptive(tile, p.nI, p.nJ, ib, jb, gJ);
        const int rRow0 = jb * 256;
        for (int cb = 0; cb < 4; ++cb) {
          const int lRow0 = (ib * 3 + 0) * 256 + cb * 64;
          const int lRow1 = (ib * 3 + 1) * 256 + cb * 64;
          const int lRow2 = (ib * 3 + 2) * 256 + cb * 64;
          for (int ks = 0; ks < nS; ++ks) {
            const int s = lrS;
            if (lrCnt >= NST_LR_16) barWait(lrEmpty + s, lrPh ^ 1);
            const uint32_t st = su(sLR + s * LR_B3);
            barExpect(lrFull + s, LR_B3);
            tma2d(st,                    &p.tmL, lrFull + s, ks * 64, lRow0);
            tma2d(st + L_WG,             &p.tmL, lrFull + s, ks * 64, lRow1);
            tma2d(st + 2 * L_WG,         &p.tmL, lrFull + s, ks * 64, lRow2);
            tma2d(st + 3 * L_WG,         &p.tmR, lrFull + s, ks * 64, rRow0);
            tma2d(st + 3 * L_WG + 16384, &p.tmR, lrFull + s, ks * 64, rRow0 + 128);
            if (++lrS == 3) { lrS = 0; lrPh ^= 1; }
            ++lrCnt;
            if (nS >= 2) {
              if (ks == nS - 2) loadW2(cb, 0);
              if (ks == nS - 1) loadW2(cb, 1);
            }
          }
          if (nS < 2) { loadW2(cb, 0); loadW2(cb, 1); }
          loadW2(cb, 2);
          loadW2(cb, 3);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t myP_u  = su(sP + cw * P_WG);
  const uint32_t lBase0 = su(sLR + cw * L_WG);
  const uint32_t rBase0 = su(sLR + 3 * L_WG);
  const uint32_t wBase0 = su(sW);
  int lrS = 0, lrPh = 0, uW = 0;

  for (int tile = (int)blockIdx.x; tile < p.totalTiles; tile += (int)gridDim.x) {
    int ib, jb; decodeTile2DAdaptive(tile, p.nI, p.nJ, ib, jb, gJ);
    const int iBase = ib * 24 + cw * 8, jBase = jb * 8;
    uint32_t accYH[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) accYH[i] = 0u;
    fence32u(accYH);
    uint32_t ovfH = 0u, outOvf = 0u;
    int lastS = 0;

    auto stepCb16 = [&](auto isFirstTag, auto isLastTag) __attribute__((always_inline)) {
      constexpr bool IS_FIRST = decltype(isFirstTag)::value;
      constexpr bool IS_LAST  = decltype(isLastTag)::value;
      uint32_t accP[64];
      int prevS;
      if constexpr (IS_FIRST) {
        const int s = lrS;
        barWait(lrFull + s, lrPh);
        const uint64_t dl0 = desc128(lBase0 + (uint32_t)(s * LR_B3));
        const uint64_t dr0 = desc128(rBase0 + (uint32_t)(s * LR_B3));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaSS256F16_f16<0>(accP, dl0,     dr0);
        mmaSS256F16_f16<1>(accP, dl0 + 2, dr0 + 2);
        mmaSS256F16_f16<1>(accP, dl0 + 4, dr0 + 4);
        mmaSS256F16_f16<1>(accP, dl0 + 6, dr0 + 6);
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        prevS = s;
        if (++lrS == 3) { lrS = 0; lrPh ^= 1; }
#pragma unroll 1
        for (int ks = 1; ks < nS; ++ks) {
          const int s2 = lrS;
          barWait(lrFull + s2, lrPh);
          const uint64_t dl = desc128(lBase0 + (uint32_t)(s2 * LR_B3));
          const uint64_t dr = desc128(rBase0 + (uint32_t)(s2 * LR_B3));
          asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
          mmaSS256F16_f16<1>(accP, dl,     dr);
          mmaSS256F16_f16<1>(accP, dl + 2, dr + 2);
          mmaSS256F16_f16<1>(accP, dl + 4, dr + 4);
          mmaSS256F16_f16<1>(accP, dl + 6, dr + 6);
          asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (lane == 0) barArrive(lrEmpty + prevS);
          prevS = s2;
          if (++lrS == 3) { lrS = 0; lrPh ^= 1; }
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fence64u(accP);
        if (lane == 0) barArrive(lrEmpty + prevS);
      } else {
        const int s0 = lrS;
        barWait(lrFull + s0, lrPh);
        const uint64_t dl0 = desc128(lBase0 + (uint32_t)(s0 * LR_B3));
        const uint64_t dr0 = desc128(rBase0 + (uint32_t)(s0 * LR_B3));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaSS256F16_f16<0>(accP, dl0,     dr0);
        mmaSS256F16_f16<1>(accP, dl0 + 2, dr0 + 2);
        mmaSS256F16_f16<1>(accP, dl0 + 4, dr0 + 4);
        mmaSS256F16_f16<1>(accP, dl0 + 6, dr0 + 6);
        asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fence32u(accYH);
        if (lane == 0) barArrive(wEmpty + 1);
        prevS = s0;
        if (++lrS == 3) { lrS = 0; lrPh ^= 1; }
#pragma unroll 1
        for (int ks = 1; ks < nS; ++ks) {
          const int s2 = lrS;
          barWait(lrFull + s2, lrPh);
          const uint64_t dl = desc128(lBase0 + (uint32_t)(s2 * LR_B3));
          const uint64_t dr = desc128(rBase0 + (uint32_t)(s2 * LR_B3));
          asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
          mmaSS256F16_f16<1>(accP, dl,     dr);
          mmaSS256F16_f16<1>(accP, dl + 2, dr + 2);
          mmaSS256F16_f16<1>(accP, dl + 4, dr + 4);
          mmaSS256F16_f16<1>(accP, dl + 6, dr + 6);
          asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (lane == 0) barArrive(lrEmpty + prevS);
          prevS = s2;
          if (++lrS == 3) { lrS = 0; lrPh ^= 1; }
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fence64u(accP);
        if constexpr (IS_LAST) {
          lastS = prevS;
        } else {
          if (lane == 0) barArrive(lrEmpty + prevS);
        }
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      }

      if constexpr (IS_LAST) {
        const int ltid = (wiw << 5) | lane;
        const int grp16 = ltid >> 4, l16 = ltid & 15;
        asm volatile("barrier.cta.sync 4, 384;\n" ::: "memory");
        uint8_t* epBuf = sLR + lastS * LR_B3 + cw * P_WG2;
        prefetchPairHalf(p, epBuf, 0, grp16, l16, iBase, jBase);
        prefetchPairHalf(p, epBuf, 32, grp16, l16, iBase, jBase);
      }

      auto stageOne = [&](int targetW) __attribute__((always_inline)) {
        if (wiw == targetW) {
          const int sr = lane & 7, smq = lane >> 3;
          const uint32_t stOffLo = (uint32_t)(sr * 128 + ((smq ^ sr) << 4));
          const uint32_t stOffHi = (uint32_t)(sr * 128 + (((smq + 4) ^ sr) << 4));
          const uint32_t aLo = myP_u + stOffLo, aHi = myP_u + stOffHi;
#pragma unroll
          for (int jl = 0; jl < 8; ++jl) {
            const int b = jl * 8;
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                         :: "r"(aLo + (uint32_t)(jl * 1024)),
                            "r"(accP[b + 0]), "r"(accP[b + 2]), "r"(accP[b + 4]), "r"(accP[b + 6]) : "memory");
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                         :: "r"(aHi + (uint32_t)(jl * 1024)),
                            "r"(accP[b + 1]), "r"(accP[b + 3]), "r"(accP[b + 5]), "r"(accP[b + 7]) : "memory");
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      };

#pragma unroll
      for (int wk = 0; wk < 4; ++wk) {
        stageOne(wk);
        const int ws = wk & 1;
        barWait(wFull + ws, ((uW + wk) >> 1) & 1);
        const uint64_t dp0 = desc128(myP_u);
        const uint64_t dw  = desc128(wBase0 + (uint32_t)(ws * W_B));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaSS128F16_f16(accYH, dp0, dw); mmaSS128F16_f16(accYH, dp0 + 2, dw + 2);
        mmaSS128F16_f16(accYH, dp0 + 4, dw + 4); mmaSS128F16_f16(accYH, dp0 + 6, dw + 6);
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        if (wk < 3) {
          asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
          if (lane == 0) barArrive(wEmpty + ws);
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        }
      }
      uW += 4;

      {
        uint32_t ov0 = 0u, ov1 = 0u, ov2 = 0u, ov3 = 0u;
#pragma unroll
        for (int k = 0; k < 64; k += 4) {
          ov0 = habsMax2(ov0, accP[k + 0]);
          ov1 = habsMax2(ov1, accP[k + 1]);
          ov2 = habsMax2(ov2, accP[k + 2]);
          ov3 = habsMax2(ov3, accP[k + 3]);
        }
        ov0 = habsMax2(ov0, ov1);
        ov2 = habsMax2(ov2, ov3);
        ovfH = habsMax2(ovfH, habsMax2(ov0, ov2));
      }

      if constexpr (IS_LAST) {
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fence32u(accYH);
        if (lane == 0) barArrive(wEmpty + 1);
      }
    };
    stepCb16(std::true_type{}, std::false_type{});
#pragma unroll 1
    for (int cb = 1; cb < 3; ++cb) stepCb16(std::false_type{}, std::false_type{});
    stepCb16(std::false_type{}, std::true_type{});

    {
      uint32_t ov0 = 0u, ov1 = 0u, ov2 = 0u, ov3 = 0u;
#pragma unroll
      for (int k = 0; k < 32; k += 4) {
        ov0 = habsMax2(ov0, accYH[k + 0]);
        ov1 = habsMax2(ov1, accYH[k + 1]);
        ov2 = habsMax2(ov2, accYH[k + 2]);
        ov3 = habsMax2(ov3, accYH[k + 3]);
      }
      ov0 = habsMax2(ov0, ov1);
      ov2 = habsMax2(ov2, ov3);
      ovfH = habsMax2(ovfH, habsMax2(ov0, ov2));
    }

    uint8_t* epBuf = sLR + lastS * LR_B3 + cw * P_WG2;
    opm3WgEpilogue<FUSE_BIAS, true>(p, epBuf, sBias, sBW,
                                    nullptr, accYH, cw, wiw, lane, g, tig, iBase, jBase, outOvf);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(lrEmpty + lastS);

    const uint32_t hBad = (((ovfH & 0x7c00u) == 0x7c00u) || ((ovfH & 0x7c000000u) == 0x7c000000u)) ? 1u : 0u;
    if ((hBad || (outOvf & 0x80008000u)) && p.pvOvf) atomicExch(p.pvOvf, 1u);
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
template <bool FUSE_BIAS>
__global__ void __launch_bounds__(512, 1) opm16Fused3WgAf2K(const __grid_constant__ Opm3WgParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sLR   = smem + O_LR3;
  uint8_t* sP    = smem + O_P3;
  uint8_t* sW    = smem + O_W3;
  float* sBias   = reinterpret_cast<float*>(smem + O_BI3);
  half*  sBW     = reinterpret_cast<half*>(smem + O_BW);
  uint64_t* lrFull  = reinterpret_cast<uint64_t*>(smem + O_BR3);
  uint64_t* lrEmpty = lrFull + NST_LR;
  uint64_t* wFull   = lrEmpty + NST_LR;
  uint64_t* wEmpty  = wFull + NST_W3;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid < 128) {
    sBias[tid] = p.bias[tid];
    if constexpr (FUSE_BIAS) {
      const int l16i = tid >> 3, ei = tid & 7;
      *reinterpret_cast<uint4*>(sBW + (ei * 16 + l16i) * 8) = *reinterpret_cast<const uint4*>(p.bW16 + tid * 16);
    }
  }
  if (tid == 0) {
    for (int s = 0; s < NST_LR; ++s) { barInit(lrFull + s, 1); barInit(lrEmpty + s, 12); }
    for (int s = 0; s < NST_W3; ++s) { barInit(wFull + s, 1);  barInit(wEmpty + s, 12); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  const int nS = p.Sp >> 6;

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (tid == 0) {
      int uLR = 0, uW = 0;
      auto loadW3 = [&](int cb, int wk) __attribute__((always_inline)) {
        const int ws = uW & 3;
        if (uW >= NST_W3) barWait(wEmpty + ws, ((uW >> 2) - 1) & 1);
        barExpect(wFull + ws, W_B);
        tma2d(su(sW + ws * W_B), &p.tmW, wFull + ws, cb * 256 + wk * 64, 0);
        ++uW;
      };
      for (int tile = (int)blockIdx.x; tile < p.totalTiles; tile += (int)gridDim.x) {
        int ib, jb; decodeTile2D(tile, p.nI, p.nJ, ib, jb);
        const int rRow0 = jb * 256;
        for (int cb = 0; cb < 4; ++cb) {
          const int lRow0 = (ib * 3 + 0) * 256 + cb * 64;
          const int lRow1 = (ib * 3 + 1) * 256 + cb * 64;
          const int lRow2 = (ib * 3 + 2) * 256 + cb * 64;
          for (int ks = 0; ks < nS; ++ks, ++uLR) {
            const int s = uLR & 1;
            if (uLR >= NST_LR) barWait(lrEmpty + s, ((uLR >> 1) - 1) & 1);
            const uint32_t st = su(sLR + s * LR_B3);
            barExpect(lrFull + s, LR_B3);
            tma2d(st,                    &p.tmL, lrFull + s, ks * 64, lRow0);
            tma2d(st + L_WG,             &p.tmL, lrFull + s, ks * 64, lRow1);
            tma2d(st + 2 * L_WG,         &p.tmL, lrFull + s, ks * 64, lRow2);
            tma2d(st + 3 * L_WG,         &p.tmR, lrFull + s, ks * 64, rRow0);
            tma2d(st + 3 * L_WG + 16384, &p.tmR, lrFull + s, ks * 64, rRow0 + 128);
            if (nS >= 4) {
              if (ks == nS - 4) loadW3(cb, 0);
              if (ks == nS - 3) loadW3(cb, 1);
              if (ks == nS - 2) loadW3(cb, 2);
              if (ks == nS - 1) loadW3(cb, 3);
            } else if (nS == 3) {
              if (ks == 0) loadW3(cb, 0);
              if (ks == 1) loadW3(cb, 1);
              if (ks == 2) loadW3(cb, 2);
            } else if (nS == 2) {
              if (ks == 0) loadW3(cb, 0);
              if (ks == 1) loadW3(cb, 1);
            }
          }
          if (nS == 3) { loadW3(cb, 3); }
          else if (nS == 2) { loadW3(cb, 2); loadW3(cb, 3); }
          else if (nS < 2) { loadW3(cb, 0); loadW3(cb, 1); loadW3(cb, 2); loadW3(cb, 3); }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const int g = lane >> 2, tig = lane & 3;
  uint8_t* myP0 = sP + cw * P_WG2;
  const uint32_t myP0_u = su(myP0);
  const uint32_t myP1_u = myP0_u + (uint32_t)P_WG;
  const uint32_t lBase0 = su(sLR + cw * L_WG);
  const uint32_t rBase0 = su(sLR + 3 * L_WG);
  const uint32_t wBase0 = su(sW);
  int uLR = 0, uW = 0;

  for (int tile = (int)blockIdx.x; tile < p.totalTiles; tile += (int)gridDim.x) {
    int ib, jb; decodeTile2D(tile, p.nI, p.nJ, ib, jb);
    const int iBase = ib * 24 + cw * 8, jBase = jb * 8;
    uint32_t accYH[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) accYH[i] = 0u;
    fence32u(accYH);
    uint32_t ovfH = 0u, outOvf = 0u;
    int pendW0 = -1, pendW1 = -1;

    auto stepCb16 = [&](auto isFirstTag, auto isLastTag) __attribute__((always_inline)) {
      constexpr bool IS_FIRST = decltype(isFirstTag)::value;
      constexpr bool IS_LAST  = decltype(isLastTag)::value;
      uint32_t accP[64];
      int prevS;
      if constexpr (IS_FIRST) {
        const int s = uLR & 1;
        barWait(lrFull + s, (uLR >> 1) & 1);
        const uint64_t dl0 = desc128(lBase0 + (uint32_t)(s * LR_B3));
        const uint64_t dr0 = desc128(rBase0 + (uint32_t)(s * LR_B3));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaSS256F16_f16<0>(accP, dl0,     dr0);
        mmaSS256F16_f16<1>(accP, dl0 + 2, dr0 + 2);
        mmaSS256F16_f16<1>(accP, dl0 + 4, dr0 + 4);
        mmaSS256F16_f16<1>(accP, dl0 + 6, dr0 + 6);
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        prevS = s; ++uLR;
#pragma unroll 1
        for (int ks = 1; ks < nS; ++ks, ++uLR) {
          const int s2 = uLR & 1;
          barWait(lrFull + s2, (uLR >> 1) & 1);
          const uint64_t dl = desc128(lBase0 + (uint32_t)(s2 * LR_B3));
          const uint64_t dr = desc128(rBase0 + (uint32_t)(s2 * LR_B3));
          asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
          mmaSS256F16_f16<1>(accP, dl,     dr);
          mmaSS256F16_f16<1>(accP, dl + 2, dr + 2);
          mmaSS256F16_f16<1>(accP, dl + 4, dr + 4);
          mmaSS256F16_f16<1>(accP, dl + 6, dr + 6);
          asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (lane == 0) barArrive(lrEmpty + prevS);
          prevS = s2;
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fence64u(accP);
        if (lane == 0) barArrive(lrEmpty + prevS);
      } else {
        const int s0 = uLR & 1;
        barWait(lrFull + s0, (uLR >> 1) & 1);
        const uint64_t dl0 = desc128(lBase0 + (uint32_t)(s0 * LR_B3));
        const uint64_t dr0 = desc128(rBase0 + (uint32_t)(s0 * LR_B3));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaSS256F16_f16<0>(accP, dl0,     dr0);
        mmaSS256F16_f16<1>(accP, dl0 + 2, dr0 + 2);
        mmaSS256F16_f16<1>(accP, dl0 + 4, dr0 + 4);
        mmaSS256F16_f16<1>(accP, dl0 + 6, dr0 + 6);
        asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 2;\n" ::: "memory");
        if (lane == 0) barArrive(wEmpty + pendW0);
        prevS = s0; ++uLR;
        if (nS == 1) {
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fence32u(accYH);
          if (lane == 0) barArrive(wEmpty + pendW1);
          asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
          fence64u(accP);
          if (lane == 0) barArrive(lrEmpty + prevS);
        } else {
          const int s1 = uLR & 1;
          barWait(lrFull + s1, (uLR >> 1) & 1);
          const uint64_t dl1 = desc128(lBase0 + (uint32_t)(s1 * LR_B3));
          const uint64_t dr1 = desc128(rBase0 + (uint32_t)(s1 * LR_B3));
          asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
          mmaSS256F16_f16<1>(accP, dl1,     dr1);
          mmaSS256F16_f16<1>(accP, dl1 + 2, dr1 + 2);
          mmaSS256F16_f16<1>(accP, dl1 + 4, dr1 + 4);
          mmaSS256F16_f16<1>(accP, dl1 + 6, dr1 + 6);
          asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 2;\n" ::: "memory");
          fence32u(accYH);
          if (lane == 0) barArrive(wEmpty + pendW1);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (lane == 0) barArrive(lrEmpty + prevS);
          prevS = s1; ++uLR;
#pragma unroll 1
          for (int ks = 2; ks < nS; ++ks, ++uLR) {
            const int s2 = uLR & 1;
            barWait(lrFull + s2, (uLR >> 1) & 1);
            const uint64_t dl = desc128(lBase0 + (uint32_t)(s2 * LR_B3));
            const uint64_t dr = desc128(rBase0 + (uint32_t)(s2 * LR_B3));
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            mmaSS256F16_f16<1>(accP, dl,     dr);
            mmaSS256F16_f16<1>(accP, dl + 2, dr + 2);
            mmaSS256F16_f16<1>(accP, dl + 4, dr + 4);
            mmaSS256F16_f16<1>(accP, dl + 6, dr + 6);
            asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            if (lane == 0) barArrive(lrEmpty + prevS);
            prevS = s2;
          }
          asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
          fence64u(accP);
          if (lane == 0) barArrive(lrEmpty + prevS);
        }
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      }

#pragma unroll
      for (int k = 0; k < 64; ++k) ovfH = habsMax2(ovfH, accP[k]);

      auto stagePair = [&](int b0) __attribute__((always_inline)) {
        if ((wiw == b0) || (wiw == b0 + 1)) {
          const int sr = lane & 7, smq = lane >> 3;
          const uint32_t stOffLo = (uint32_t)(sr * 128 + ((smq ^ sr) << 4));
          const uint32_t stOffHi = (uint32_t)(sr * 128 + (((smq + 4) ^ sr) << 4));
          const uint32_t dst = (wiw == b0) ? myP0_u : myP1_u;
          const uint32_t aLo = dst + stOffLo, aHi = dst + stOffHi;
#pragma unroll
          for (int jl = 0; jl < 8; ++jl) {
            const int b = jl * 8;
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                         :: "r"(aLo + (uint32_t)(jl * 1024)),
                            "r"(accP[b + 0]), "r"(accP[b + 2]), "r"(accP[b + 4]), "r"(accP[b + 6]) : "memory");
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                         :: "r"(aHi + (uint32_t)(jl * 1024)),
                            "r"(accP[b + 1]), "r"(accP[b + 3]), "r"(accP[b + 5]), "r"(accP[b + 7]) : "memory");
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      };

      // Pair 0: warps 0 & 1 -> myP0 & myP1 -> pipelined WGMMA(0), WGMMA(1)
      stagePair(0);
      const int ws0 = uW & 3, ws1 = (uW + 1) & 3;
      barWait(wFull + ws0, (uW >> 2) & 1);
      {
        const uint64_t dp0 = desc128(myP0_u), dw0 = desc128(wBase0 + (uint32_t)(ws0 * W_B));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaSS128F16_f16(accYH, dp0, dw0); mmaSS128F16_f16(accYH, dp0 + 2, dw0 + 2);
        mmaSS128F16_f16(accYH, dp0 + 4, dw0 + 4); mmaSS128F16_f16(accYH, dp0 + 6, dw0 + 6);
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      }
      barWait(wFull + ws1, ((uW + 1) >> 2) & 1);
      {
        const uint64_t dp1 = desc128(myP1_u), dw1 = desc128(wBase0 + (uint32_t)(ws1 * W_B));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaSS128F16_f16(accYH, dp1, dw1); mmaSS128F16_f16(accYH, dp1 + 2, dw1 + 2);
        mmaSS128F16_f16(accYH, dp1 + 4, dw1 + 4); mmaSS128F16_f16(accYH, dp1 + 6, dw1 + 6);
        asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lane == 0) barArrive(wEmpty + ws0);
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      if (lane == 0) barArrive(wEmpty + ws1);
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      uW += 2;

      // Pair 1: warps 2 & 3 -> myP0 & myP1 -> pipelined WGMMA(2), WGMMA(3) overlapped with next cb!
      stagePair(2);
      const int ws2 = uW & 3, ws3 = (uW + 1) & 3;
      barWait(wFull + ws2, (uW >> 2) & 1);
      {
        const uint64_t dp0 = desc128(myP0_u), dw0 = desc128(wBase0 + (uint32_t)(ws2 * W_B));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaSS128F16_f16(accYH, dp0, dw0); mmaSS128F16_f16(accYH, dp0 + 2, dw0 + 2);
        mmaSS128F16_f16(accYH, dp0 + 4, dw0 + 4); mmaSS128F16_f16(accYH, dp0 + 6, dw0 + 6);
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      }
      barWait(wFull + ws3, ((uW + 1) >> 2) & 1);
      {
        const uint64_t dp1 = desc128(myP1_u), dw1 = desc128(wBase0 + (uint32_t)(ws3 * W_B));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaSS128F16_f16(accYH, dp1, dw1); mmaSS128F16_f16(accYH, dp1 + 2, dw1 + 2);
        mmaSS128F16_f16(accYH, dp1 + 4, dw1 + 4); mmaSS128F16_f16(accYH, dp1 + 6, dw1 + 6);
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      }
      uW += 2;
      if constexpr (!IS_LAST) {
        pendW0 = ws2; pendW1 = ws3;
      } else {
        const int ltid = (wiw << 5) | lane;
        const int grp16 = ltid >> 4, l16 = ltid & 15;
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lane == 0) barArrive(wEmpty + ws2);
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        prefetchPairHalf(p, myP0, 0, grp16, l16, iBase, jBase);
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fence32u(accYH);
        if (lane == 0) barArrive(wEmpty + ws3);
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        prefetchPairHalf(p, myP0, 32, grp16, l16, iBase, jBase);
      }
    };
    stepCb16(std::true_type{}, std::false_type{});
#pragma unroll 1
    for (int cb = 1; cb < 3; ++cb) stepCb16(std::false_type{}, std::false_type{});
    stepCb16(std::false_type{}, std::true_type{});

#pragma unroll
    for (int k = 0; k < 32; ++k) ovfH = habsMax2(ovfH, accYH[k]);

    opm3WgEpilogue<FUSE_BIAS, true>(p, myP0, sBias, sBW,
                                    nullptr, accYH, cw, wiw, lane, g, tig, iBase, jBase, outOvf);

    const uint32_t hBad = (((ovfH & 0x7c00u) == 0x7c00u) || ((ovfH & 0x7c000000u) == 0x7c000000u)) ? 1u : 0u;
    if ((hBad || (outOvf & 0x80008000u)) && p.pvOvf) atomicExch(p.pvOvf, 1u);
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#endif // LF_AF2_OPM16_OPT

// =================================================================================================
// Kernel 3: opmInAf2K<M, C, E8>
//   Fused LN(msa) + left/right projection (+ bias + mask + prescale) + transpose/interleave into Lt/Rt.
//   1 CTA = 1 iBlk (8 consecutive tokens) x 64 MSA rows, 4 warps (128 threads).
// =================================================================================================
template <int C>
constexpr size_t opmInSmem() {
  return (size_t)C * 72 * 2 + (size_t)64 * (C + 8) * 2 + (size_t)2 * 32 * 72 * 2 + (size_t)(2 * C + 64) * 4 + 64 * 4 + 128;
}

template <class M, int C, bool E8>
__global__ void __launch_bounds__(128, C == 64 ? 4 : 2)
opmInAf2K(const M* __restrict__ msa, const float* __restrict__ lnS, const float* __restrict__ lnO,
          const half* __restrict__ wl, const half* __restrict__ wr,
          const float* __restrict__ bl, const float* __restrict__ br,
          const float* __restrict__ mask, void* __restrict__ LtOut, void* __restrict__ RtOut,
          int S, int Sp, int L, float scL, float scR) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BT = 8, R = 64, O = 32, NC = 64, LDW = NC + 8, LDX = C + 8, TSTR = R + 8, TSTR8 = R + 16;
  extern __shared__ __align__(1024) uint8_t sm[];
  half* Ws = reinterpret_cast<half*>(sm);
  half* Xs = Ws + (size_t)C * LDW;
  half* sT = Xs + (size_t)R * LDX;
  uint8_t* sT8 = reinterpret_cast<uint8_t*>(sT);
  float* sLnS = reinterpret_cast<float*>(sT + (size_t)2 * O * TSTR);
  float* sLnO = sLnS + C;
  float* sBias = sLnO + C;
  float* sMask = sBias + NC;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int iBlk = (int)blockIdx.x, tok0 = iBlk * BT, s0 = (int)blockIdx.y * R;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

#pragma unroll
  for (int p = tid; p < C * (NC / 8); p += 128) {
    const int k = p / (NC / 8), q = p % (NC / 8);
    const half* src = (q < 4 ? wl : wr) + (size_t)k * O + (q & 3) * 8;
    cpAsync16(Ws + k * LDW + q * 8, src, true);
  }
  for (int i = tid; i < C; i += 128) { sLnS[i] = lnS[i]; sLnO[i] = lnO[i]; }
  if (tid < O) { sBias[tid] = bl[tid]; sBias[O + tid] = br[tid]; }
  asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();

  half* Lt16 = reinterpret_cast<half*>(LtOut);
  half* Rt16 = reinterpret_cast<half*>(RtOut);
  uint8_t* Lt8 = reinterpret_cast<uint8_t*>(LtOut);
  uint8_t* Rt8 = reinterpret_cast<uint8_t*>(RtOut);

  constexpr int EPL = C / 32;
  const int c0 = lane * EPL;
  float scv[EPL], ofv[EPL];
#pragma unroll
  for (int e = 0; e < EPL; ++e) { scv[e] = sLnS[c0 + e]; ofv[e] = sLnO[c0 + e]; }

#pragma unroll 1
  for (int t = 0; t < BT; ++t) {
    const int tok = tok0 + t;
    const bool tokOk = (tok < L);
    if (!tokOk) {
      if constexpr (E8) {
        const int ch = tid >> 2, seg = (tid & 3) * 16;
        const size_t lRow = (size_t)(iBlk * 4 + (ch >> 3)) * 64 + (ch & 7) * 8 + t;
        const size_t rRow = (size_t)tok * 32 + ch;
        *reinterpret_cast<uint4*>(Lt8 + lRow * Sp + s0 + seg) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(Rt8 + rRow * Sp + s0 + seg) = make_uint4(0, 0, 0, 0);
      } else {
        const int ch = tid >> 3, seg = (tid & 7) * 8;
#pragma unroll
        for (int p2 = 0; p2 < 2; ++p2) {
          const int c = ch + p2 * 16;
          const size_t lRow = (size_t)(iBlk * 4 + (c >> 3)) * 64 + (c & 7) * 8 + t;
          const size_t rRow = (size_t)tok * 32 + c;
          *reinterpret_cast<uint4*>(Lt16 + lRow * Sp + s0 + seg) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(Rt16 + rRow * Sp + s0 + seg) = make_uint4(0, 0, 0, 0);
        }
      }
      continue;
    }

    if (tid < R) {
      const int s = s0 + tid;
      sMask[tid] = (s < S) ? (mask ? mask[(size_t)s * L + tok] : 1.f) : 0.f;
    }

#pragma unroll 1
    for (int rr = 0; rr < 16; ++rr) {
      const int r = warp * 16 + rr;
      const int s = s0 + r;
      float v[EPL];
      if (s < S) {
        const size_t base = ((size_t)s * L + tok) * C + c0;
        if constexpr (std::is_same_v<M, __nv_bfloat16>) {
          if constexpr (EPL == 8) {
            const uint4 u = *reinterpret_cast<const uint4*>(msa + base);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float2 f = __bfloat1622float2(bp[e]);
              v[2 * e] = f.x; v[2 * e + 1] = f.y;
            }
          } else {
            const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(msa + base);
            const float2 f = __bfloat1622float2(b2);
            v[0] = f.x; v[1] = f.y;
          }
        } else {
          if constexpr (EPL == 8) {
            const float4 f0 = *reinterpret_cast<const float4*>(msa + base);
            const float4 f1 = *reinterpret_cast<const float4*>(msa + base + 4);
            v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
            v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
          } else {
            const float2 f0 = *reinterpret_cast<const float2*>(msa + base);
            v[0] = f0.x; v[1] = f0.y;
          }
        }
      } else {
#pragma unroll
        for (int e = 0; e < EPL; ++e) v[e] = 0.f;
      }
      float smv = 0.f;
#pragma unroll
      for (int e = 0; e < EPL; ++e) smv += v[e];
      for (int o = 16; o; o >>= 1) smv += __shfl_xor_sync(0xffffffffu, smv, o);
      const float mean = smv * (1.f / (float)C);
      float q2 = 0.f;
#pragma unroll
      for (int e = 0; e < EPL; ++e) { const float d = v[e] - mean; q2 += d * d; }
      for (int o = 16; o; o >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, o);
      const float inv = rsqrtf(q2 * (1.f / (float)C) + 1e-5f);
      if constexpr (EPL == 8) {
        uint4 h4;
        half2* hp = reinterpret_cast<half2*>(&h4);
#pragma unroll
        for (int e = 0; e < 4; ++e)
          hp[e] = __floats2half2_rn((v[2 * e] - mean) * inv * scv[2 * e] + ofv[2 * e],
                                    (v[2 * e + 1] - mean) * inv * scv[2 * e + 1] + ofv[2 * e + 1]);
        *reinterpret_cast<uint4*>(Xs + r * LDX + c0) = h4;
      } else {
        *reinterpret_cast<half2*>(Xs + r * LDX + c0) =
            __floats2half2_rn((v[0] - mean) * inv * scv[0] + ofv[0], (v[1] - mean) * inv * scv[1] + ofv[1]);
      }
    }
    __syncthreads();

    float acc[8][4] = {};
    constexpr int KS = C / 16;
    uint32_t xa[4], fb[4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      ldsm4(xa, Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        ldsm4t(fb, Ws + (ks * 16 + kl) * LDW + n2 * 16 + cl);
        mma16816(acc[2 * n2],     xa, fb[0], fb[1]);
        mma16816(acc[2 * n2 + 1], xa, fb[2], fb[3]);
      }
    }

    const int r0 = warp * 16 + g, r1 = r0 + 8;
    const float m0 = sMask[r0], m1 = sMask[r1];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = nt * 8 + tig * 2;
      const int side = col >> 5, ch = col & 31;
      const float sc = side ? scR : scL;
      const float2 bv = *reinterpret_cast<const float2*>(sBias + col);
      const float v00 = (acc[nt][0] + bv.x) * m0 * sc;
      const float v01 = (acc[nt][1] + bv.y) * m0 * sc;
      const float v10 = (acc[nt][2] + bv.x) * m1 * sc;
      const float v11 = (acc[nt][3] + bv.y) * m1 * sc;
      if constexpr (E8) {
        sT8[(side * O + ch)     * TSTR8 + r0] = static_cast<uint8_t>(__nv_fp8_e4m3(v00).__x);
        sT8[(side * O + ch + 1) * TSTR8 + r0] = static_cast<uint8_t>(__nv_fp8_e4m3(v01).__x);
        sT8[(side * O + ch)     * TSTR8 + r1] = static_cast<uint8_t>(__nv_fp8_e4m3(v10).__x);
        sT8[(side * O + ch + 1) * TSTR8 + r1] = static_cast<uint8_t>(__nv_fp8_e4m3(v11).__x);
      } else {
        sT[(side * O + ch)     * TSTR + r0] = __float2half(v00);
        sT[(side * O + ch + 1) * TSTR + r0] = __float2half(v01);
        sT[(side * O + ch)     * TSTR + r1] = __float2half(v10);
        sT[(side * O + ch + 1) * TSTR + r1] = __float2half(v11);
      }
    }
    __syncthreads();

    if constexpr (E8) {
      const int ch = tid >> 2, seg = (tid & 3) * 16;
      const size_t lRow = (size_t)(iBlk * 4 + (ch >> 3)) * 64 + (ch & 7) * 8 + t;
      const size_t rRow = (size_t)tok * 32 + ch;
      *reinterpret_cast<uint4*>(Lt8 + lRow * Sp + s0 + seg) = *reinterpret_cast<const uint4*>(sT8 + ch * TSTR8 + seg);
      *reinterpret_cast<uint4*>(Rt8 + rRow * Sp + s0 + seg) = *reinterpret_cast<const uint4*>(sT8 + (O + ch) * TSTR8 + seg);
    } else {
      const int ch = tid >> 3, seg = (tid & 7) * 8;
#pragma unroll
      for (int p2 = 0; p2 < 2; ++p2) {
        const int c = ch + p2 * 16;
        const size_t lRow = (size_t)(iBlk * 4 + (c >> 3)) * 64 + (c & 7) * 8 + t;
        const size_t rRow = (size_t)tok * 32 + c;
        *reinterpret_cast<uint4*>(Lt16 + lRow * Sp + s0 + seg) = *reinterpret_cast<const uint4*>(sT + c * TSTR + seg);
        *reinterpret_cast<uint4*>(Rt16 + rRow * Sp + s0 + seg) = *reinterpret_cast<const uint4*>(sT + (O + c) * TSTR + seg);
      }
    }
    __syncthreads();
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// Kernel 4: opmIn256WgmmaK<E8> (Track A6-5: 1-WG Hopper WGMMA m64n64k16.f32.f16.f16, 3 CTAs/SM!)
//   Fused LN(bf16 msa[S,L,256]) + left/right projection + bias + mask + scale + transpose -> Lt/Rt.
//   Eliminates lnGemmK + BOTH opmFusedOperandK launches and intermediate [S,L,32] HBM round-trips!
//   SMEM = 32 KB (sW) + 32 KB (sX aliased with sT) + 2.5 KB (LN/bias/mask) = 68,096 B (3 CTAs/SM).
// =================================================================================================
constexpr int SMEM_IN256 = 32768 + 32768 + (256 + 256 + 64 + 64) * 4;  // 68,096 B

template <bool E8>
__global__ void __launch_bounds__(128, 3)
opmIn256WgmmaK(const __nv_bfloat16* __restrict__ msa, const float* __restrict__ lnS, const float* __restrict__ lnO,
               const half* __restrict__ wl, const half* __restrict__ wr,
               const float* __restrict__ bl, const float* __restrict__ br,
               const float* __restrict__ mask, void* __restrict__ LtOut, void* __restrict__ RtOut,
               int S, int Sp, int L, float scL, float scR) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BT = 8, R = 64, O = 32, TSTR = R + 8, TSTR8 = R + 16;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm;                      // 32,768 B: 4 slabs x [64 n][64 k] half, SW128B
  uint8_t* sX = sm + 32768;              // 32,768 B: 4 slabs x [64 m][64 k] half, SW128B (aliased with sT)
  half* sT = reinterpret_cast<half*>(sX);
  uint8_t* sT8 = sX;
  float* sLnS  = reinterpret_cast<float*>(sm + 65536);
  float* sLnO  = sLnS + 256;
  float* sBias = sLnO + 256;
  float* sMask = sBias + 64;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int iBlk = (int)blockIdx.x, tok0 = iBlk * BT, s0 = (int)blockIdx.y * R;

  // Load wl[256][32] & wr[256][32] once per CTA directly into SW128B K-major sW[4 slabs][64 n][64 k].
  {
    const int kOff = warp, nLane = lane;
    const uint32_t nSwL = (uint32_t)(nLane & 7);
    const uint32_t nSwR = (uint32_t)((32 + nLane) & 7);
    half* sWh = reinterpret_cast<half*>(sW);
#pragma unroll 1
    for (int kb = 0; kb < 64; ++kb) {
      const int k = kb * 4 + kOff;
      const int slab = k >> 6, in64 = k & 63, c8 = in64 >> 3, in8 = in64 & 7;
      const half vL = wl[(size_t)k * 32 + nLane];
      const half vR = wr[(size_t)k * 32 + nLane];
      sWh[slab * 4096 + nLane * 64        + (((c8 ^ nSwL) << 3) + in8)] = vL;
      sWh[slab * 4096 + (32 + nLane) * 64 + (((c8 ^ nSwR) << 3) + in8)] = vR;
    }
  }
  for (int i = tid; i < 256; i += 128) { sLnS[i] = lnS[i]; sLnO[i] = lnO[i]; }
  if (tid < O) { sBias[tid] = bl[tid]; sBias[O + tid] = br[tid]; }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  half* Lt16 = reinterpret_cast<half*>(LtOut);
  half* Rt16 = reinterpret_cast<half*>(RtOut);
  uint8_t* Lt8 = reinterpret_cast<uint8_t*>(LtOut);
  uint8_t* Rt8 = reinterpret_cast<uint8_t*>(RtOut);

  const int c0 = lane * 8;
  const int xSlab = c0 >> 6, xC8 = (c0 & 63) >> 3;
  const uint64_t da0 = desc128(su(sX)), db0 = desc128(su(sW));

#pragma unroll 1
  for (int t = 0; t < BT; ++t) {
    const int tok = tok0 + t;
    if (tok >= L) {
      if constexpr (E8) {
        const int ch = tid >> 2, seg = (tid & 3) * 16;
        const size_t lRow = (size_t)(iBlk * 4 + (ch >> 3)) * 64 + (ch & 7) * 8 + t;
        const size_t rRow = (size_t)tok * 32 + ch;
        *reinterpret_cast<uint4*>(Lt8 + lRow * Sp + s0 + seg) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(Rt8 + rRow * Sp + s0 + seg) = make_uint4(0, 0, 0, 0);
      } else {
        const int ch = tid >> 3, seg = (tid & 7) * 8;
#pragma unroll
        for (int p2 = 0; p2 < 2; ++p2) {
          const int c = ch + p2 * 16;
          const size_t lRow = (size_t)(iBlk * 4 + (c >> 3)) * 64 + (c & 7) * 8 + t;
          const size_t rRow = (size_t)tok * 32 + c;
          *reinterpret_cast<uint4*>(Lt16 + lRow * Sp + s0 + seg) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(Rt16 + rRow * Sp + s0 + seg) = make_uint4(0, 0, 0, 0);
        }
      }
      continue;
    }

    if (tid < R) {
      const int s = s0 + tid;
      sMask[tid] = (s < S) ? (mask ? mask[(size_t)s * L + tok] : 1.f) : 0.f;
    }

    {
      float sc[8], of[8];
      *reinterpret_cast<float4*>(sc)     = *reinterpret_cast<const float4*>(sLnS + c0);
      *reinterpret_cast<float4*>(sc + 4) = *reinterpret_cast<const float4*>(sLnS + c0 + 4);
      *reinterpret_cast<float4*>(of)     = *reinterpret_cast<const float4*>(sLnO + c0);
      *reinterpret_cast<float4*>(of + 4) = *reinterpret_cast<const float4*>(sLnO + c0 + 4);
#pragma unroll 1
      for (int rr = 0; rr < 16; ++rr) {
        const int r = warp * 16 + rr;
        const int s = s0 + r;
        uint4 h4 = make_uint4(0u, 0u, 0u, 0u);
        if (s < S) {
          const uint4 u = *reinterpret_cast<const uint4*>(msa + ((size_t)s * L + tok) * 256 + c0);
          const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
          float v[8];
          float smv = 0.f;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __bfloat1622float2(bp[e]);
            v[2 * e] = f.x; v[2 * e + 1] = f.y;
            smv += f.x + f.y;
          }
          for (int o = 16; o; o >>= 1) smv += __shfl_xor_sync(0xffffffffu, smv, o);
          const float mean = smv * (1.f / 256.f);
          float q2 = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; q2 += d * d; }
          for (int o = 16; o; o >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, o);
          const float inv = rsqrtf(q2 * (1.f / 256.f) + 1e-5f);
          half2* hp = reinterpret_cast<half2*>(&h4);
#pragma unroll
          for (int e = 0; e < 4; ++e)
            hp[e] = __floats2half2_rn((v[2 * e]     - mean) * inv * sc[2 * e]     + of[2 * e],
                                      (v[2 * e + 1] - mean) * inv * sc[2 * e + 1] + of[2 * e + 1]);
        }
        const uint32_t sw = (uint32_t)((xC8 ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(sX + xSlab * 8192 + r * 128 + sw) = h4;
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    float acc[32];
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS64F16_f32<0>(acc, da0 + 0,    db0 + 0);
    mmaSS64F16_f32<1>(acc, da0 + 2,    db0 + 2);
    mmaSS64F16_f32<1>(acc, da0 + 4,    db0 + 4);
    mmaSS64F16_f32<1>(acc, da0 + 6,    db0 + 6);
    mmaSS64F16_f32<1>(acc, da0 + 512,  db0 + 512);
    mmaSS64F16_f32<1>(acc, da0 + 514,  db0 + 514);
    mmaSS64F16_f32<1>(acc, da0 + 516,  db0 + 516);
    mmaSS64F16_f32<1>(acc, da0 + 518,  db0 + 518);
    mmaSS64F16_f32<1>(acc, da0 + 1024, db0 + 1024);
    mmaSS64F16_f32<1>(acc, da0 + 1026, db0 + 1026);
    mmaSS64F16_f32<1>(acc, da0 + 1028, db0 + 1028);
    mmaSS64F16_f32<1>(acc, da0 + 1030, db0 + 1030);
    mmaSS64F16_f32<1>(acc, da0 + 1536, db0 + 1536);
    mmaSS64F16_f32<1>(acc, da0 + 1538, db0 + 1538);
    mmaSS64F16_f32<1>(acc, da0 + 1540, db0 + 1540);
    mmaSS64F16_f32<1>(acc, da0 + 1542, db0 + 1542);
    asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fence32(acc);
    __syncthreads();  // sX reads complete; safe to alias sT onto sX

    const int r0 = warp * 16 + g, r1 = r0 + 8;
    const float m0 = sMask[r0], m1 = sMask[r1];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = nt * 8 + tig * 2;
      const int side = col >> 5, ch = col & 31;
      const float sc = side ? scR : scL;
      const float2 bv = *reinterpret_cast<const float2*>(sBias + col);
      const float v00 = (acc[4 * nt + 0] + bv.x) * m0 * sc;
      const float v01 = (acc[4 * nt + 1] + bv.y) * m0 * sc;
      const float v10 = (acc[4 * nt + 2] + bv.x) * m1 * sc;
      const float v11 = (acc[4 * nt + 3] + bv.y) * m1 * sc;
      if constexpr (E8) {
        sT8[(side * O + ch)     * TSTR8 + r0] = static_cast<uint8_t>(__nv_fp8_e4m3(v00).__x);
        sT8[(side * O + ch + 1) * TSTR8 + r0] = static_cast<uint8_t>(__nv_fp8_e4m3(v01).__x);
        sT8[(side * O + ch)     * TSTR8 + r1] = static_cast<uint8_t>(__nv_fp8_e4m3(v10).__x);
        sT8[(side * O + ch + 1) * TSTR8 + r1] = static_cast<uint8_t>(__nv_fp8_e4m3(v11).__x);
      } else {
        sT[(side * O + ch)     * TSTR + r0] = __float2half(v00);
        sT[(side * O + ch + 1) * TSTR + r0] = __float2half(v01);
        sT[(side * O + ch)     * TSTR + r1] = __float2half(v10);
        sT[(side * O + ch + 1) * TSTR + r1] = __float2half(v11);
      }
    }
    __syncthreads();

    if constexpr (E8) {
      const int ch = tid >> 2, seg = (tid & 3) * 16;
      const size_t lRow = (size_t)(iBlk * 4 + (ch >> 3)) * 64 + (ch & 7) * 8 + t;
      const size_t rRow = (size_t)tok * 32 + ch;
      *reinterpret_cast<uint4*>(Lt8 + lRow * Sp + s0 + seg) = *reinterpret_cast<const uint4*>(sT8 + ch * TSTR8 + seg);
      *reinterpret_cast<uint4*>(Rt8 + rRow * Sp + s0 + seg) = *reinterpret_cast<const uint4*>(sT8 + (O + ch) * TSTR8 + seg);
    } else {
      const int ch = tid >> 3, seg = (tid & 7) * 8;
#pragma unroll
      for (int p2 = 0; p2 < 2; ++p2) {
        const int c = ch + p2 * 16;
        const size_t lRow = (size_t)(iBlk * 4 + (c >> 3)) * 64 + (c & 7) * 8 + t;
        const size_t rRow = (size_t)tok * 32 + c;
        *reinterpret_cast<uint4*>(Lt16 + lRow * Sp + s0 + seg) = *reinterpret_cast<const uint4*>(sT + c * TSTR + seg);
        *reinterpret_cast<uint4*>(Rt16 + rRow * Sp + s0 + seg) = *reinterpret_cast<const uint4*>(sT + (O + c) * TSTR + seg);
      }
    }
    __syncthreads();
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// Host Launchers
// =================================================================================================
static void mkMap2d(CUtensorMap* m, const void* ptr, uint64_t d0, uint64_t d1, uint32_t b0, uint32_t b1, bool u8) {
  uint64_t dims[2] = {d0, d1}, str[1] = {u8 ? d0 : d0 * 2};
  uint32_t box[2] = {b0, b1}, es[2] = {1, 1};
  CUresult r = lf_tu::tmaEncoder()(m, u8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<void*>(ptr),
                                   dims, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                   CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "opm90af2 mkMap2d failed (%d)\n", (int)r); exit(1); }
}

static void setSmem(const void* fn, int bytes, const char* name) {
  cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (err != cudaSuccess) { fprintf(stderr, "opm90af2 cudaFuncSetAttribute(%s, %d) failed: %s\n", name, bytes, cudaGetErrorString(err)); exit(1); }
}

static int currentDevice() {
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) { fprintf(stderr, "opm90af2 cudaGetDevice failed: %s\n", cudaGetErrorString(err)); exit(1); }
  return dev;
}

static int currentDeviceSms(int* outDev = nullptr) {
  static std::atomic<int> cache[64]{};
  const int dev = currentDevice();
  if (outDev) *outDev = dev;
  if (dev >= 0 && dev < 64) {
    int cached = cache[dev].load(std::memory_order_relaxed);
    if (cached > 0) return cached;
  }
  int sms = 0;
  cudaError_t err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  if (err != cudaSuccess || sms <= 0) { fprintf(stderr, "opm90af2 cudaDeviceGetAttribute(sms) failed: %s\n", cudaGetErrorString(err)); exit(1); }
  if (dev >= 0 && dev < 64) cache[dev].store(sms, std::memory_order_relaxed);
  return sms;
}

void tu_runOpm8_3WgP8(const uint8_t* Lt8, const uint8_t* Rt8, const uint8_t* w8KMajor,
                      const float* bias, const float* norm, float* pair,
                      int n, int Sp, float down, float up,
                      cudaStream_t stream, unsigned* pvOvf,
                      const float* bLnS, const float* bLnO, const half* bW16, half* biasOut, int biasStride) {
  int dev = -1;
  const int sms = currentDeviceSms(&dev);
  static thread_local int r0Dev = -1, r1Dev = -1;
  const int np24 = ((n + 23) / 24) * 24;
  Opm3WgParams p{};
  mkMap2d(&p.tmL, Lt8, (uint64_t)Sp, (uint64_t)(np24 / 8) * 256, 128, 64, true);
  mkMap2d(&p.tmR, Rt8, (uint64_t)Sp, (uint64_t)np24 * 32, 128, 128, true);
  mkMap2d(&p.tmW, w8KMajor, 1024, 128, 128, 128, true);
  p.pair = reinterpret_cast<__nv_bfloat16*>(pair);
  p.norm = norm; p.bias = bias; p.pvOvf = pvOvf;
  p.bLnS = bLnS; p.bLnO = bLnO; p.bW16 = bW16; p.biasOut = biasOut; p.biasStride = biasStride;
  p.n = n; p.Sp = Sp; p.nI = (n + 23) / 24; p.nJ = (n + 7) / 8;
  p.totalTiles = p.nI * p.nJ;
  p.down = down; p.up = up;
  const unsigned grid = (unsigned)std::min(p.totalTiles, sms);
  if (biasOut && bLnS && bLnO && bW16) {
    if (r1Dev != dev) { setSmem((const void*)opm8Fused3WgP8K<true>, SMEM_3WG, "opm8Fused3WgP8K<true>"); r1Dev = dev; }
    opm8Fused3WgP8K<true><<<grid, 512, SMEM_3WG, stream>>>(p);
  } else {
    if (r0Dev != dev) { setSmem((const void*)opm8Fused3WgP8K<false>, SMEM_3WG, "opm8Fused3WgP8K<false>"); r0Dev = dev; }
    opm8Fused3WgP8K<false><<<grid, 512, SMEM_3WG, stream>>>(p);
  }
}

void tu_runOpm16_3WgAf2(const half* Lt16, const half* Rt16, const half* wKMajor,
                        const float* bias, const float* norm, float* pair,
                        int n, int Sp, float down, float up,
                        cudaStream_t stream, unsigned* pvOvf,
                        const float* bLnS, const float* bLnO, const half* bW16, half* biasOut, int biasStride) {
  int dev = -1;
  const int sms = currentDeviceSms(&dev);
  static thread_local int r0Dev = -1, r1Dev = -1;
  const int np24 = ((n + 23) / 24) * 24;
  Opm3WgParams p{};
  mkMap2d(&p.tmL, Lt16, (uint64_t)Sp, (uint64_t)(np24 / 8) * 256, 64, 64, false);
  mkMap2d(&p.tmR, Rt16, (uint64_t)Sp, (uint64_t)np24 * 32, 64, 128, false);
  mkMap2d(&p.tmW, wKMajor, 1024, 128, 64, 128, false);
  p.pair = reinterpret_cast<__nv_bfloat16*>(pair);
  p.norm = norm; p.bias = bias; p.pvOvf = pvOvf;
  p.bLnS = bLnS; p.bLnO = bLnO; p.bW16 = bW16; p.biasOut = biasOut; p.biasStride = biasStride;
  p.n = n; p.Sp = Sp; p.nI = (n + 23) / 24; p.nJ = (n + 7) / 8;
  p.totalTiles = p.nI * p.nJ;
  p.down = down; p.up = up;
  const unsigned grid = (unsigned)std::min(p.totalTiles, sms);
  if (biasOut && bLnS && bLnO && bW16) {
    if (r1Dev != dev) { setSmem((const void*)opm16Fused3WgAf2K<true>, SMEM_3WG, "opm16Fused3WgAf2K<true>"); r1Dev = dev; }
    opm16Fused3WgAf2K<true><<<grid, 512, SMEM_3WG, stream>>>(p);
  } else {
    if (r0Dev != dev) { setSmem((const void*)opm16Fused3WgAf2K<false>, SMEM_3WG, "opm16Fused3WgAf2K<false>"); r0Dev = dev; }
    opm16Fused3WgAf2K<false><<<grid, 512, SMEM_3WG, stream>>>(p);
  }
}

void tu_runOpmInBf16_256(const __nv_bfloat16* msa, const float* lnS, const float* lnO,
                         const half* wl, const half* wr, const float* bl, const float* br,
                         const float* mask, void* Lt, void* Rt,
                         int S, int Sp, int L, int Lp, bool outE8, float scL, float scR,
                         cudaStream_t stream) {
  const int dev = currentDevice();
  static thread_local int r16Dev = -1, r8Dev = -1;
  const dim3 grid((unsigned)(Lp / 8), (unsigned)(Sp / 64));
  if (outE8) {
    if (r8Dev != dev) { setSmem((const void*)opmIn256WgmmaK<true>, SMEM_IN256, "opmIn256WgmmaK<E8>"); r8Dev = dev; }
    opmIn256WgmmaK<true><<<grid, 128, SMEM_IN256, stream>>>(msa, lnS, lnO, wl, wr, bl, br, mask, Lt, Rt, S, Sp, L, scL, scR);
  } else {
    if (r16Dev != dev) { setSmem((const void*)opmIn256WgmmaK<false>, SMEM_IN256, "opmIn256WgmmaK<F16>"); r16Dev = dev; }
    opmIn256WgmmaK<false><<<grid, 128, SMEM_IN256, stream>>>(msa, lnS, lnO, wl, wr, bl, br, mask, Lt, Rt, S, Sp, L, scL, scR);
  }
}

void tu_runOpmIn64(const void* msa, bool msaBf16, const float* lnS, const float* lnO,
                   const half* wl, const half* wr, const float* bl, const float* br,
                   const float* mask, void* Lt, void* Rt,
                   int S, int Sp, int L, int Lp, bool outE8, float scL, float scR,
                   cudaStream_t stream) {
  constexpr int sm = (int)opmInSmem<64>();
  const dim3 grid((unsigned)(Lp / 8), (unsigned)(Sp / 64));
  if (msaBf16) {
    if (outE8) opmInAf2K<__nv_bfloat16, 64, true><<<grid, 128, sm, stream>>>(
                   reinterpret_cast<const __nv_bfloat16*>(msa), lnS, lnO, wl, wr, bl, br, mask, Lt, Rt, S, Sp, L, scL, scR);
    else       opmInAf2K<__nv_bfloat16, 64, false><<<grid, 128, sm, stream>>>(
                   reinterpret_cast<const __nv_bfloat16*>(msa), lnS, lnO, wl, wr, bl, br, mask, Lt, Rt, S, Sp, L, scL, scR);
  } else {
    if (outE8) opmInAf2K<float, 64, true><<<grid, 128, sm, stream>>>(
                   reinterpret_cast<const float*>(msa), lnS, lnO, wl, wr, bl, br, mask, Lt, Rt, S, Sp, L, scL, scR);
    else       opmInAf2K<float, 64, false><<<grid, 128, sm, stream>>>(
                   reinterpret_cast<const float*>(msa), lnS, lnO, wl, wr, bl, br, mask, Lt, Rt, S, Sp, L, scL, scR);
  }
}

}  // namespace opm90af2
