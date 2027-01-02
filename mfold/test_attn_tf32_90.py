#!/usr/bin/env python3
"""GPU edge-case & accuracy test for mfold/src/attn_tf32_90.cuh (LF_MFOLD_ATTN_TF32_90)."""
import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HARNESS = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "af3/src/common.cuh"
#include "mfold/src/qwen3.cuh"

static void checkCase(const char* name, int rows, int maxSlots, int kvHeads,
                      const std::vector<int>& hLim, const std::vector<int>& hOwn,
                      bool passOwnNull, bool poisonUnused) {
  const int heads = 4 * kvHeads, D = 64;
  const int qStride = (heads + 2 * kvHeads) * D;
  const int kStride = kvHeads * D;
  const float scale = 1.f / sqrtf((float)D);
  const float qnan = std::numeric_limits<float>::quiet_NaN();

  std::mt19937 rng(12345u + (uint32_t)rows * 17u + (uint32_t)maxSlots);
  std::normal_distribution<float> dist(0.f, 0.25f);

  std::vector<float> hQkv((size_t)rows * qStride);
  std::vector<float> hK((size_t)maxSlots * kStride);
  std::vector<float> hV((size_t)maxSlots * kStride);
  for (auto& v : hQkv) v = dist(rng);
  for (auto& v : hK) v = dist(rng);
  for (auto& v : hV) v = dist(rng);

  if (poisonUnused) {
    int hi = 0;
    for (int l : hLim) if (l > hi) hi = l;
    std::vector<bool> used(maxSlots, false);
    for (int s = 0; s < hi && s < maxSlots; ++s) used[s] = true;
    if (!passOwnNull) for (int o : hOwn) if (o >= 0 && o < maxSlots) used[o] = true;
    for (int s = 0; s < maxSlots; ++s) if (!used[s]) {
      for (int c = 0; c < kStride; ++c) {
        hK[(size_t)s * kStride + c] = qnan;
        hV[(size_t)s * kStride + c] = qnan;
      }
    }
  }

  float *dQkv, *dK, *dV, *dRef, *dGot1, *dGot2;
  int *dLim, *dOwn = nullptr;
  const size_t outN = (size_t)rows * heads * D;
  CK(cudaMalloc(&dQkv, hQkv.size() * 4));
  CK(cudaMalloc(&dK, hK.size() * 4));
  CK(cudaMalloc(&dV, hV.size() * 4));
  CK(cudaMalloc(&dRef, outN * 4));
  CK(cudaMalloc(&dGot1, outN * 4));
  CK(cudaMalloc(&dGot2, outN * 4));
  CK(cudaMalloc(&dLim, (size_t)rows * 4));
  CK(cudaMemcpy(dQkv, hQkv.data(), hQkv.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dK, hK.data(), hK.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dV, hV.data(), hV.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dLim, hLim.data(), (size_t)rows * 4, cudaMemcpyHostToDevice));
  if (!passOwnNull) {
    CK(cudaMalloc(&dOwn, (size_t)rows * 4));
    CK(cudaMemcpy(dOwn, hOwn.data(), (size_t)rows * 4, cudaMemcpyHostToDevice));
  }

  // Exact FP32 reference (attnGqa4K)
  CK(cudaMemset(dRef, 0xa5, outN * 4));
  mfold::attnGqa4K<<<dim3(rows, kvHeads), dim3(64, 4), 0, STREAM>>>(
      dQkv, dK, dV, dRef, dLim, dOwn, heads, qStride, kStride, scale);

  // Confirm FAST=false (--f32) is ALWAYS refused by attn90::tryAttn!
  FAST = false;
  if (mfold::attn90::tryAttn(dQkv, dK, dV, dGot1, dLim, dOwn, rows, heads, kvHeads, D, qStride, kStride, scale)) {
    fprintf(stderr, "FAIL %s: tryAttn ran when FAST=false (--f32)\n", name);
    std::exit(1);
  }
  FAST = true;

  // Run twice with 0xa5 pre-fill to prove determinism & complete write
  CK(cudaMemset(dGot1, 0xa5, outN * 4));
  CK(cudaMemset(dGot2, 0xa5, outN * 4));
  bool ok1 = mfold::attn90::tryAttn(dQkv, dK, dV, dGot1, dLim, dOwn, rows, heads, kvHeads, D, qStride, kStride, scale);
  bool ok2 = mfold::attn90::tryAttn(dQkv, dK, dV, dGot2, dLim, dOwn, rows, heads, kvHeads, D, qStride, kStride, scale);
  if (!ok1 || !ok2) {
    fprintf(stderr, "FAIL %s: tryAttn returned false on sm_90a\n", name);
    std::exit(1);
  }
  CK(cudaStreamSynchronize(STREAM));

  std::vector<float> r(outN), g1(outN), g2(outN);
  CK(cudaMemcpy(r.data(), dRef, outN * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(g1.data(), dGot1, outN * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(g2.data(), dGot2, outN * 4, cudaMemcpyDeviceToHost));

  if (memcmp(g1.data(), g2.data(), outN * 4) != 0) {
    fprintf(stderr, "FAIL %s: non-deterministic output across identical runs\n", name);
    std::exit(1);
  }
  double s2 = 0, r2 = 0, maxAbs = 0;
  for (size_t i = 0; i < outN; ++i) {
    if (std::isnan(g1[i]) || std::isinf(g1[i])) {
      fprintf(stderr, "FAIL %s: NaN/Inf at %zu\n", name, i);
      std::exit(1);
    }
    double d = fabs((double)r[i] - (double)g1[i]);
    if (d > maxAbs) maxAbs = d;
    s2 += d * d;
    r2 += (double)r[i] * r[i];
  }
  double rel = (r2 > 0) ? sqrt(s2 / r2) : sqrt(s2);
  if (rel > 3e-3 || (r2 == 0 && maxAbs > 0)) {
    fprintf(stderr, "FAIL %s: relL2=%.3e maxAbs=%.3e\n", name, rel, maxAbs);
    std::exit(1);
  }
  cudaFree(dQkv); cudaFree(dK); cudaFree(dV); cudaFree(dRef); cudaFree(dGot1); cudaFree(dGot2);
  cudaFree(dLim); if (dOwn) cudaFree(dOwn);
}

int main() {
  FAST = true;
  GEMM16 = false;
  int cases = 0;
  if (mfold::attn90::available()) {
    // 1) Causal prefix + candidate rows with own (MarinFold exact pattern) across edge lengths
    for (int rows : {1, 7, 31, 32, 33, 63, 64, 65, 97, 205, 608}) {
      int pref = (rows > 8) ? (rows * 2 / 3) : rows;
      std::vector<int> lim(rows), own(rows, -1);
      for (int r = 0; r < rows; ++r) {
        if (r < pref) { lim[r] = r + 1; own[r] = -1; }
        else { lim[r] = pref; own[r] = r; }
      }
      checkCase("mfold_pattern", rows, rows + 37, 8, lim, own, false, true);
      ++cases;
    }
    // 2) own == nullptr
    {
      int rows = 73;
      std::vector<int> lim(rows), own(rows, -1);
      for (int r = 0; r < rows; ++r) lim[r] = r + 1;
      checkCase("own_null", rows, rows + 19, 8, lim, own, true, true);
      ++cases;
    }
    // 3) lim == 0 with own == -1 and with own >= 0 (mixed in one 32-row block)
    {
      int rows = 40;
      std::vector<int> lim(rows, 0), own(rows, -1);
      for (int r = 0; r < rows; ++r) {
        if (r % 3 == 0) { lim[r] = 0; own[r] = -1; }
        else if (r % 3 == 1) { lim[r] = 0; own[r] = 100 + r; }
        else { lim[r] = 70; own[r] = 100 + r; }
      }
      checkCase("mixed_lim0_own", rows, 160, 8, lim, own, false, true);
      ++cases;
    }
    // 4) All lim == 0, own == nullptr (tiles == 0)
    {
      int rows = 35;
      std::vector<int> lim(rows, 0), own(rows, -1);
      checkCase("all_lim0", rows, 32, 4, lim, own, true, true);
      ++cases;
    }
    // 5) Full-tile fast path (minLim >= 256)
    {
      int rows = 130;
      std::vector<int> lim(rows, 300), own(rows, -1);
      for (int r = 0; r < rows; ++r) own[r] = 300 + r;
      checkCase("full_tile_own", rows, 460, 8, lim, own, false, true);
      ++cases;
    }
  }
  printf("PASS: attn_tf32_90 cases=%d (available=%d)\n", cases, (int)mfold::attn90::available());
  return 0;
}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sm_90a")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    arch_flag = (f"-gencode=arch=compute_{args.arch[3:]},code={args.arch}"
                 if args.arch.endswith("a") else f"-arch={args.arch}")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp, "test_attn_tf32_90.cu")
        exe = Path(tmp, "test_attn_tf32_90")
        src.write_text(HARNESS, encoding="utf-8")
        cmd = [nvcc, "-O3", "-std=c++17", arch_flag, "-DLF_MFOLD_ATTN_TF32_90=1",
               f"-I{root}", str(src), "-lcublas", "-o", str(exe)]
        subprocess.run(cmd, check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
