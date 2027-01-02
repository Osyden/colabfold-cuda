// Standalone unit test for opt-in PLM Flash BK=48 and masked-LM optimizations:
//   - M4a: ESM2 Flash BK=48 modes 1 vs 2 (0-BYTE pack equivalence) & Flash vs SGEMM parity (N > 544)
//   - M3a: groupRoom() planning before plm.ids leaves plm.ids intact
//   - M3c: 4-layer synthetic ESM2 tower parity (OFF vs ON) covering wrapped BOS/EOS,
//          repeated final masks, and ESM2 zero-mask dropout norm (1 / (1 - 1/N))
// Compile with: -DLF_AF3_MAIN_TU=1 -DLF_NO_TOK48=1 -DLF_NO_FLASH90=1
#include "esmc.cuh"
#include "esm2.cuh"
#include "masked.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static uint64_t fnv1aBytes(const void* data, size_t nbytes) {
  const auto* p = reinterpret_cast<const unsigned char*>(data);
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= (uint64_t)p[i];
    h *= 1099511628211ull;
  }
  return h;
}

static double relRms(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    double d = (double)a[i] - (double)b[i];
    num += d * d;
    den += (double)a[i] * (double)a[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

static float maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  float mx = 0.f;
  for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
  return mx;
}

static void populateSyntheticEsm2(const esm2::Tower& t) {
  M.index.clear();
  M.segs.clear();
  std::vector<float> hostBuf;
  std::vector<unsigned char> resBuf;
  std::vector<Segment::Res> resRecs;
  std::mt19937 rng(7201);
  std::normal_distribution<float> nd(0.f, 0.08f);
  std::uniform_int_distribution<int> qd(-100, 100);
  auto putF = [&](const std::string& name, const std::vector<float>& v) {
    while (hostBuf.size() & 3u) hostBuf.push_back(0.f);
    const size_t off = hostBuf.size();
    hostBuf.insert(hostBuf.end(), v.begin(), v.end());
    M.index[name] = Entry{'f', off * sizeof(float), v.size(), 0.0, 0, off, -1};
  };
  auto putVec = [&](const std::string& name, int n, float fill, bool rand) {
    std::vector<float> v(n, fill);
    if (rand) for (auto& x : v) x = nd(rng) * 0.5f;
    putF(name, v);
  };
  auto putMat = [&](const std::string& name, int r, int c) {
    std::vector<float> v((size_t)r * c);
    float s = 1.0f / std::sqrt((float)r);
    for (auto& x : v) x = nd(rng) * 4.f * s;
    putF(name, v);
  };
  auto putInt8Mat = [&](const std::string& name, int r, int c) {
    constexpr int rowBlocks = 4;
    while (resBuf.size() & 15u) resBuf.push_back(0);
    const size_t codesOff = resBuf.size();
    const size_t elems = (size_t)r * c;
    resBuf.resize(codesOff + elems);
    auto* codes = reinterpret_cast<signed char*>(resBuf.data() + codesOff);
    for (size_t i = 0; i < elems; ++i) codes[i] = (signed char)qd(rng);
    while (resBuf.size() & 15u) resBuf.push_back(0);
    const size_t scalesOff = resBuf.size();
    const size_t nScales = (size_t)rowBlocks * c;
    resBuf.resize(scalesOff + nScales * sizeof(float));
    const float base = 0.01f / std::sqrt((float)r);
    for (size_t i = 0; i < nScales; ++i) {
      float sc = base * (0.5f + 0.01f * (float)(i % 100));
      std::memcpy(resBuf.data() + scalesOff + i * sizeof(float), &sc, sizeof(float));
    }
    const int recIdx = (int)resRecs.size();
    resRecs.push_back(Segment::Res{BRec{0, 0, 0, elems, 0, 0, 6, c, (size_t)r, rowBlocks}, codesOff, scalesOff});
    M.index[name] = Entry{'q', 0, elems, 0.0, 0, 0, recIdx};
  };
  M.index["e/esm2/embed/weights#1"] = Entry{'m', 0, 0, (double)t.C, 0, 0, -1};
  M.index["e/" + esm2::blockName(0, "fc1", "weights") + "#1"] = Entry{'m', 0, 0, (double)t.ffn, 0, 0, -1};
  putMat("e/esm2/embed/weights", 33, t.C);
  putVec("e/esm2/final_norm/scale", t.C, 1.0f, false);
  putVec("e/esm2/final_norm/offset", t.C, 0.0f, false);
  for (int l = 0; l < t.layers; ++l) {
    auto bn = [&](const char* mod, const char* leaf) { return "e/" + esm2::blockName(l, mod, leaf); };
    putVec(bn("attn_norm", "scale"), t.C, 1.0f, false);
    putVec(bn("attn_norm", "offset"), t.C, 0.0f, false);
    putVec(bn("ffn_norm", "scale"), t.C, 1.0f, false);
    putVec(bn("ffn_norm", "offset"), t.C, 0.0f, false);
    putInt8Mat(bn("q", "weights"), t.C, t.C);
    putInt8Mat(bn("k", "weights"), t.C, t.C);
    putInt8Mat(bn("v", "weights"), t.C, t.C);
    putVec(bn("q", "bias"), t.C, 0.f, true);
    putVec(bn("k", "bias"), t.C, 0.f, true);
    putVec(bn("v", "bias"), t.C, 0.f, true);
    putInt8Mat(bn("attn_out", "weights"), t.C, t.C);
    putVec(bn("attn_out", "bias"), t.C, 0.f, true);
    putInt8Mat(bn("fc1", "weights"), t.C, t.ffn);
    putVec(bn("fc1", "bias"), t.ffn, 0.f, true);
    putInt8Mat(bn("fc2", "weights"), t.ffn, t.C);
    putVec(bn("fc2", "bias"), t.C, 0.f, true);
  }
  Segment seg{};
  seg.bytes = hostBuf.size() * sizeof(float);
  seg.deviceBytes = seg.bytes;
  CK(cudaMalloc(&seg.device, seg.bytes));
  CK(cudaMemcpy(seg.device, hostBuf.data(), seg.bytes, cudaMemcpyHostToDevice));
  seg.residentRecs = std::move(resRecs);
  seg.residentBytes = resBuf.size();
  CK(cudaMalloc(&seg.resident, seg.residentBytes));
  CK(cudaMemcpy(seg.resident, resBuf.data(), seg.residentBytes, cudaMemcpyHostToDevice));
  M.segs.push_back(std::move(seg));
}

int main() {
  int argc = 1;
  char arg0[] = "test_plm_masked_opt";
  char* argv[] = {arg0, nullptr};
  processSettings(argc, argv);
  processSettingsHeld().approx = 1;
  FAST = true;
  lfmath::MANAGED = true;
  CB(cublasCreate(&H));
  CK(cudaStreamCreate(&STREAM));
  CB(cublasSetStream(H, STREAM));

  esm2::Tower t{};
  t.layers = 4; t.C = 256; t.heads = 4; t.ffn = 512; t.embedScale = 0.88f;
  populateSyntheticEsm2(t);
  int fails = 0;

  // 1. M4a Flash test (N > 544)
#if LF_ESM2_FLASH
  for (int n : {560, 640}) {
    const int N = n + 2;
    std::vector<int> tok(N);
    tok[0] = 0; tok[N - 1] = 2;
    for (int i = 0; i < n; ++i) tok[1 + i] = 4 + (i * 7 + 3) % 20;
    int* dIds = scratch<int>("t.ids", N);
    CK(cudaMemcpy(dIds, tok.data(), N * 4, cudaMemcpyHostToDevice));
    float* dFlash = scratch<float>("t.flash", (size_t)n * t.C);
    float* dRef = scratch<float>("t.ref", (size_t)n * t.C);
    processSettingsHeld().approx = 1;
    esm2::embedChain(t, dIds, n, dFlash, -1, {}, 1, false);
    processSettingsHeld().approx = 0;
    esm2::embedChain(t, dIds, n, dRef, -1, {}, 1, false);
    CK(cudaStreamSynchronize(STREAM));
    auto hF = download(dFlash, (size_t)n * t.C);
    auto hR = download(dRef, (size_t)n * t.C);
    double rr = relRms(hR, hF);
    float mx = maxAbsDiff(hR, hF);
    bool fin = true;
    for (float v : hF) if (!std::isfinite(v)) fin = false;
    uint64_t hHash = fnv1aBytes(hF.data(), hF.size() * sizeof(float));
    printf("M4a_FLASH mode=%d n=%d rrms=%.6f maxAbs=%.6f finite=%d hash=%016llx\n",
           LF_ESM2_FLASH, n, rr, mx, (int)fin, (unsigned long long)hHash);
    if (!fin || rr > 5e-3) ++fails;
  }
  processSettingsHeld().approx = 1;
#endif

  // 2. M3a UAF safety: plan room BEFORE plm.ids allocation
  {
    bool okRoom = esm2::groupRoom((size_t)1024 * t.C * 16 * 4);
    int* dIds = esm2::cacheScratch<int>("plm.ids", 128);
    std::vector<int> pat(128);
    for (int i = 0; i < 128; ++i) pat[i] = 4 + (i % 20);
    CK(cudaMemcpy(dIds, pat.data(), 128 * 4, cudaMemcpyHostToDevice));
    std::vector<int> got(128, -1);
    CK(cudaMemcpy(got.data(), dIds, 128 * 4, cudaMemcpyDeviceToHost));
    bool same = (pat == got) && okRoom;
    printf("M3a_ROOM_BEFORE_IDS ok=%d intact=%d\n", (int)okRoom, (int)same);
    if (!same) ++fails;
  }

  // 3. M3c synthetic 4-layer ESM2 masked parity (OFF vs ON, wrapped BOS/EOS, repeated final masks, zero-mask dropout norm)
#if (LF_PLM_MASKED_OPT & 2)
  const std::pair<int, int> cases[] = {{17, 4}, {17, 17}, {65, 16}, {137, 32}, {560, 4}};
  for (auto [n, copies] : cases) {
    const int N = n + 2;
    std::vector<int> wt(N);
    wt[0] = 0; wt[N - 1] = 2;
    for (int i = 0; i < n; ++i) wt[1 + i] = 4 + (i * 5 + 1) % 20;
    int* dWt = esm2::cacheScratch<int>("t.wt", N);
    int* dWtC = esm2::cacheScratch<int>("t.wtc", N + 1);
    int* dIds = esm2::cacheScratch<int>("t.mids", (size_t)copies * N);
    int* dMpos = esm2::cacheScratch<int>("t.mpos", copies);
    float* dRef = esm2::cacheScratch<float>("t.mref", (size_t)copies * n * t.C);
    float* dGot = esm2::cacheScratch<float>("t.mgot", (size_t)copies * t.C);
    CK(cudaMemcpy(dWt, wt.data(), N * 4, cudaMemcpyHostToDevice));
    masked_m3c::buildWtMaskIdsK<<<blocks(N + 1), 256, 0, STREAM>>>(dWt, dWtC, N);
    for (int first : {0, std::max(0, n - copies + 3)}) {  // includes tail batch with repeated final masks!
      masked::maskK<<<blocks(copies * N), 256, 0, STREAM>>>(dWt, dIds, N, first, copies, nullptr);
      masked_m3c::fillMaskPosK<<<blocks(copies), 256, 0, STREAM>>>(dMpos, N, first, copies);
      esm2::embedChain(t, dIds, n, dRef, -1, {}, copies, /*oneMask=*/true, nullptr, nullptr);
      esm2::embedChain(t, dIds, n, dGot, -1, {}, copies, /*oneMask=*/true, dWtC, dMpos);
      CK(cudaStreamSynchronize(STREAM));
      std::vector<float> hRefFull = download(dRef, (size_t)copies * n * t.C);
      std::vector<float> hGot = download(dGot, (size_t)copies * t.C);
      std::vector<float> hRef(hGot.size());
      for (int r = 0; r < copies; ++r) {
        int pos = std::min(first + r, n - 1);
        std::memcpy(hRef.data() + (size_t)r * t.C, hRefFull.data() + ((size_t)r * n + pos) * t.C, t.C * 4);
      }
      double rr = relRms(hRef, hGot);
      float mx = maxAbsDiff(hRef, hGot);
      bool fin = true;
      for (float v : hGot) if (!std::isfinite(v)) fin = false;
      printf("M3c_ESM2_PARITY n=%d copies=%d first=%d rrms=%.6f maxAbs=%.6f finite=%d\n", n, copies, first, rr, mx, (int)fin);
      const bool flashOn = (LF_ESM2_FLASH != 0) && (N > 544);
      if (!fin || (flashOn ? (rr > 1e-3) : (rr > 5e-4 || mx > 1e-3f))) ++fails;
    }
  }
#endif

  printf("PLM_MASKED_OPT_UNIT: %s (fails=%d)\n", fails == 0 ? "PASS" : "FAIL", fails);
  return fails == 0 ? 0 : 1;
}
