#pragma once
// Hopper 16-bit wide-pair KV16_BUF packing (C in {256, 320, 384}, dense --no-fp8 --approx=2).
#ifndef LF_WIDE_KV16_PACK
#define LF_WIDE_KV16_PACK 0
#endif
#if LF_WIDE_KV16_PACK != 0 && LF_WIDE_KV16_PACK != 1
#error "LF_WIDE_KV16_PACK must be 0 or 1"
#endif
#ifndef LF_WIDE_KV16_PACK_MIN
#define LF_WIDE_KV16_PACK_MIN 577
#endif
#if LF_WIDE_KV16_PACK_MIN < 577
#error "LF_WIDE_KV16_PACK_MIN must be >= 577"
#endif
