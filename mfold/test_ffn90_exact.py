#!/usr/bin/env python3
"""GPU correctness and edge-case test for MarinFold LF_MFOLD_FFN90 kernels in mfold/src/ffn90.cuh.

Verifies (with 0xa5 output pre-fill before each launch):
  1. Bitwise identity of chunked packMlpUp128ChunkK and transpose2DChunkK against full-matrix references.
  2. Tight FP32 parity of addRmsNormVec4K against addK + rmsNormK across C=64..4096.
  3. On sm_90a: parity & repeatability of swigluTma90K and tryGemmTn90Ptr across edge shapes
     (rows=1,7,127,128,129,255,257,608; K=32,64,2048; I=128,256,8192), plus FORGET_HOOKS cleanup
     of all cached cublasLt plans, packed buffers, and workspace.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

HARNESS = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "af3/src/common.cuh"
#include "mfold/src/qwen3.cuh"

static void testChunkPackAndTranspose(int K, int I) {
  std::mt19937 rng(77 + K * 13 + I);
  std::normal_distribution<float> dist(0.f, 1.f);
  const int N = 2 * I;
  std::vector<float> hW((size_t)K * N);
  for (auto& v : hW) v = dist(rng);

  float *dW, *dPackFull, *dPackChunk, *dTrFull, *dTrChunk;
  CK(cudaMalloc(&dW, hW.size() * 4));
  CK(cudaMalloc(&dPackFull, hW.size() * 4));
  CK(cudaMalloc(&dPackChunk, hW.size() * 4));
  CK(cudaMalloc(&dTrFull, hW.size() * 4));
  CK(cudaMalloc(&dTrChunk, hW.size() * 4));
  CK(cudaMemcpy(dW, hW.data(), hW.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(dPackChunk, 0xa5, hW.size() * 4));
  CK(cudaMemset(dTrChunk, 0xa5, hW.size() * 4));

  dim3 grFull((unsigned)((N + 31) / 32), (unsigned)((K + 31) / 32));
  mfold::ffn90::packMlpUp128ChunkK<<<grFull, dim3(32, 32)>>>(dW, dPackFull, 0, K, K, I);
  mfold::ffn90::transpose2DChunkK<<<grFull, dim3(32, 32)>>>(dW, dTrFull, 0, K, K, N);

  const int chunkRows = 19;  // deliberately non-multiple of 32
  for (int k0 = 0; k0 < K; k0 += chunkRows) {
    int kr = std::min(chunkRows, K - k0);
    dim3 gr((unsigned)((N + 31) / 32), (unsigned)((kr + 31) / 32));
    mfold::ffn90::packMlpUp128ChunkK<<<gr, dim3(32, 32)>>>(dW + (size_t)k0 * N, dPackChunk, k0, kr, K, I);
    mfold::ffn90::transpose2DChunkK<<<gr, dim3(32, 32)>>>(dW + (size_t)k0 * N, dTrChunk, k0, kr, K, N);
  }
  CK(cudaDeviceSynchronize());

  std::vector<uint32_t> pf(hW.size()), pc(hW.size()), tf(hW.size()), tc(hW.size());
  CK(cudaMemcpy(pf.data(), dPackFull, hW.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(pc.data(), dPackChunk, hW.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(tf.data(), dTrFull, hW.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(tc.data(), dTrChunk, hW.size() * 4, cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < hW.size(); ++i) {
    if (pf[i] != pc[i] || tf[i] != tc[i]) {
      fprintf(stderr, "FAIL chunkPack/Transpose K=%d I=%d idx=%zu\n", K, I, i);
      std::exit(1);
    }
  }
  cudaFree(dW); cudaFree(dPackFull); cudaFree(dPackChunk); cudaFree(dTrFull); cudaFree(dTrChunk);
}

static void testAddRmsVec4(int rows, int C) {
  constexpr float eps = 1e-6f;
  std::mt19937 rng(200 + rows * 17 + C);
  std::normal_distribution<float> dist(0.f, 1.f);
  std::vector<float> hX((size_t)rows * C), hD((size_t)rows * C), hSc(C);
  for (auto& v : hX) v = dist(rng);
  for (auto& v : hD) v = dist(rng);
  for (auto& v : hSc) v = dist(rng);

  float *dX0, *dX1, *dD, *dY0, *dY1, *dSc;
  CK(cudaMalloc(&dX0, hX.size() * 4)); CK(cudaMalloc(&dX1, hX.size() * 4));
  CK(cudaMalloc(&dD, hD.size() * 4)); CK(cudaMalloc(&dY0, hX.size() * 4));
  CK(cudaMalloc(&dY1, hX.size() * 4)); CK(cudaMalloc(&dSc, C * 4));
  CK(cudaMemcpy(dX0, hX.data(), hX.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dX1, hX.data(), hX.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dD, hD.data(), hD.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dSc, hSc.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(dY1, 0xa5, hX.size() * 4));

  mfold::addK<<<blocks(hX.size()), 256>>>(dX0, dD, hX.size());
  mfold::rmsNormK<<<rows, 256>>>(dX0, dY0, dSc, rows, C, eps);
  mfold::ffn90::addRmsNormVec4K<<<rows, 256>>>(dX1, dD, dY1, dSc, C, eps);
  CK(cudaDeviceSynchronize());

  std::vector<float> x0(hX.size()), x1(hX.size()), y0(hX.size()), y1(hX.size());
  CK(cudaMemcpy(x0.data(), dX0, hX.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(x1.data(), dX1, hX.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(y0.data(), dY0, hX.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(y1.data(), dY1, hX.size() * 4, cudaMemcpyDeviceToHost));
  double maxX = 0, maxY = 0;
  for (size_t i = 0; i < hX.size(); ++i) {
    if (x0[i] != x1[i]) maxX = std::max(maxX, (double)fabsf(x0[i] - x1[i]));
    maxY = std::max(maxY, (double)fabsf(y0[i] - y1[i]));
  }
  if (maxX != 0.0 || maxY > 5e-6) {
    fprintf(stderr, "FAIL addRmsVec4 rows=%d C=%d maxX=%.3e maxY=%.3e\n", rows, C, maxX, maxY);
    std::exit(1);
  }
  cudaFree(dX0); cudaFree(dX1); cudaFree(dD); cudaFree(dY0); cudaFree(dY1); cudaFree(dSc);
}

static void testSwigluAndTn90(int rows, int K, int I) {
  std::mt19937 rng(300 + rows * 13 + K + I);
  std::normal_distribution<float> dist(0.f, 0.05f);
  std::vector<float> hX((size_t)rows * K), hW((size_t)K * 2 * I);
  for (auto& v : hX) v = dist(rng);
  for (auto& v : hW) v = dist(rng);

  float *dX, *dW, *dWt, *dMlp, *dMlpTn, *dRef, *dGot1, *dGot2;
  CK(cudaMalloc(&dX, hX.size() * 4));
  CK(cudaMalloc(&dW, hW.size() * 4));
  CK(cudaMalloc(&dWt, hW.size() * 4));
  CK(cudaMalloc(&dMlp, (size_t)rows * 2 * I * 4));
  CK(cudaMalloc(&dMlpTn, (size_t)rows * 2 * I * 4));
  CK(cudaMalloc(&dRef, (size_t)rows * I * 4));
  CK(cudaMalloc(&dGot1, (size_t)rows * I * 4));
  CK(cudaMalloc(&dGot2, (size_t)rows * I * 4));
  CK(cudaMemcpy(dX, hX.data(), hX.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW, hW.data(), hW.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(dGot1, 0xa5, (size_t)rows * I * 4));
  CK(cudaMemset(dGot2, 0xa5, (size_t)rows * I * 4));
  CK(cudaMemset(dMlpTn, 0xa5, (size_t)rows * 2 * I * 4));

  gemm(dX, dW, dMlp, rows, K, 2 * I);
  swigluK<float><<<blocks((size_t)rows * I), 256, 0, STREAM>>>(dMlp, dRef, rows, I);
  bool ok1 = mfold::ffn90::tryMlpUpSwiglu(dX, dW, dGot1, rows, K, I);
  bool ok2 = mfold::ffn90::tryMlpUpSwiglu(dX, dW, dGot2, rows, K, I);
  dim3 gr((unsigned)((2 * I + 31) / 32), (unsigned)((K + 31) / 32));
  mfold::ffn90::transpose2DChunkK<<<gr, dim3(32, 32), 0, STREAM>>>(dW, dWt, 0, K, K, 2 * I);
  bool okTn = mfold::ffn90::tryGemmTn90Ptr(dX, dWt, dMlpTn, rows, K, 2 * I);
  CK(cudaStreamSynchronize(STREAM));
  if (!ok1 || !ok2 || !okTn) {
    fprintf(stderr, "FAIL sm90a launch rows=%d K=%d I=%d ok=%d,%d,%d\n", rows, K, I, ok1, ok2, okTn);
    std::exit(1);
  }

  std::vector<float> ref((size_t)rows * I), g1((size_t)rows * I), g2((size_t)rows * I);
  std::vector<float> m0((size_t)rows * 2 * I), m1((size_t)rows * 2 * I);
  CK(cudaMemcpy(ref.data(), dRef, ref.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(g1.data(), dGot1, g1.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(g2.data(), dGot2, g2.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(m0.data(), dMlp, m0.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(m1.data(), dMlpTn, m1.size() * 4, cudaMemcpyDeviceToHost));
  double sumSq = 0, refSq = 0, tnSq = 0, tnRef = 0;
  size_t repDiffs = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (std::isnan(g1[i]) || std::isinf(g1[i])) { fprintf(stderr, "FAIL NaN/Inf\n"); std::exit(1); }
    if (g1[i] != g2[i]) ++repDiffs;
    double d = fabs((double)ref[i] - (double)g1[i]);
    sumSq += d * d; refSq += (double)ref[i] * ref[i];
  }
  for (size_t i = 0; i < m0.size(); ++i) {
    double d = fabs((double)m0[i] - (double)m1[i]);
    tnSq += d * d; tnRef += (double)m0[i] * m0[i];
  }
  double relL2 = sqrt(sumSq / std::max(refSq, 1e-30));
  double tnRel = sqrt(tnSq / std::max(tnRef, 1e-30));
  if (repDiffs != 0 || relL2 > 3e-3 || tnRel > 3e-3) {
    fprintf(stderr, "FAIL rows=%d K=%d I=%d relL2=%.3e tnRel=%.3e repDiffs=%zu\n",
            rows, K, I, relL2, tnRel, repDiffs);
    std::exit(1);
  }
  // Verify FORGET_HOOKS destroys all cublasLt plans, packed weights, and workspace cleanly!
  for (auto& fn : FORGET_HOOKS) fn();
  if (!mfold::ffn90::st().ltPlans.empty() || !mfold::ffn90::st().mlpPack.empty() ||
      mfold::ffn90::st().ltWs != nullptr) {
    fprintf(stderr, "FAIL FORGET_HOOKS did not clean up ffn90 state\n");
    std::exit(1);
  }
  cudaFree(dX); cudaFree(dW); cudaFree(dWt); cudaFree(dMlp); cudaFree(dMlpTn);
  cudaFree(dRef); cudaFree(dGot1); cudaFree(dGot2);
}

int main() {
  FAST = true;
  GEMM16 = false;
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  CB(cublasSetMathMode(H, CUBLAS_TF32_TENSOR_OP_MATH));

  testChunkPackAndTranspose(64, 128);
  testChunkPackAndTranspose(96, 256);

  int rmsCases = 0;
  for (int C : {64, 512, 2048, 4096})
    for (int rows : {1, 17, 212}) { testAddRmsVec4(rows, C); ++rmsCases; }

  int swigluCases = 0;
  if (mfold::ffn90::sm90aAvailable()) {
    for (int rows : {1, 7, 127, 128, 129, 255, 257}) {
      testSwigluAndTn90(rows, 32, 128); ++swigluCases;
      testSwigluAndTn90(rows, 64, 256); ++swigluCases;
    }
    testSwigluAndTn90(212, 2048, 8192); ++swigluCases;
    testSwigluAndTn90(608, 2048, 8192); ++swigluCases;
  }
  printf("PASS: chunkPack=2 addRmsVec4=%d swiglu+tn90+forget=%d (sm90a=%d)\n",
         rmsCases, swigluCases, (int)mfold::ffn90::sm90aAvailable());
  return 0;
}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sm_90a")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    arch_flag = (f"-gencode=arch=compute_{args.arch[3:]},code={args.arch}"
                 if args.arch.endswith("a") else f"-arch={args.arch}")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp, "test_ffn90_exact.cu")
        exe = Path(tmp, "test_ffn90_exact")
        src.write_text(HARNESS, encoding="utf-8")
        cmd = [nvcc, "-O3", "-std=c++17", arch_flag, "-DLF_MFOLD_FFN90=1",
               f"-I{root}", str(src), "-lcublas", "-lcublasLt", "-o", str(exe)]
        subprocess.run(cmd, check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
