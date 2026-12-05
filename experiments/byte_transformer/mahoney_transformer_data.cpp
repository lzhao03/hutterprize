// Build with the pinned cmix-neif-2.0 src on the include path. These are the
// release's adaptive PPMd and its five match predictors, run on raw bytes.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

#include "models/ppmd.cpp"
#include "models/match.h"
#include "contexts/context-hash.h"

namespace fs = std::filesystem;
constexpr int vocabulary = 208;
using Byte = unsigned char;

int main(int argc, char** argv) {
  if (argc != 4) throw std::runtime_error("expected raw slice, alphabet, output directory");
  std::ifstream input(argv[1], std::ios::binary);
  std::ifstream alphabet_file(argv[2], std::ios::binary);
  std::array<Byte, vocabulary> alphabet{};
  alphabet_file.read(reinterpret_cast<char*>(alphabet.data()), alphabet.size());
  if (!input || !alphabet_file) throw std::runtime_error("cannot read input");
  std::array<Byte, 256> index{};
  index.fill(vocabulary);
  for (int i = 0; i < vocabulary; ++i) index[alphabet[i]] = i;

  auto ppm = std::make_unique<PPMD::ppmd_Model>();
  if (ppm->Init(25, 14000, 1, 0)) throw std::runtime_error("PPMd initialization failed");
  // The contest reaches the adaptive text-order table after the XML metadata.
  // This slice starts directly in text, with an empty dictionary and history.
  ppm->LtMeta = false;
  ppm->LtLim = ppm->LtLimOf(0, 0);

  static constexpr int params[5][2] = {{0, 8}, {1, 8}, {7, 4}, {11, 3}, {13, 2}};
  unsigned int bit_context = 1;
  unsigned long long longest = 0;
  std::vector<Byte> history(60000000);
  std::vector<ContextHash> contexts;
  std::vector<Match> matches;
  contexts.reserve(5);
  matches.reserve(5);
  for (auto& p : params) {
    auto& ctx = contexts.emplace_back(bit_context, p[0], p[1]);
    matches.emplace_back(history, ctx.GetContext(), bit_context, 200, 0.5,
                         std::min(2000000ULL, ctx.Size()), &longest);
  }

  fs::path out(argv[3]);
  std::ofstream tokens(out / "tokens.u8", std::ios::binary);
  std::ofstream match(out / "match.u8", std::ios::binary);
  std::ofstream priors(out / "prior.f16", std::ios::binary);
  std::array<unsigned short, vocabulary> row;
  std::array<float, vocabulary> weights;
  row.fill(_cvtss_sh(1.0f / vocabulary, _MM_FROUND_TO_NEAREST_INT));
  std::array<Byte, 2> suggestion{vocabulary, 0};
  Byte raw;
  size_t n = 0, ring = 0, match_hits = 0, clamped = 0;
  double bits = 0;
  while (input.read(reinterpret_cast<char*>(&raw), 1)) {
    Byte tok = index[raw];
    if (tok >= vocabulary) throw std::runtime_error("unrepresentable raw byte");
    tokens.put(tok);
    match.write(reinterpret_cast<const char*>(suggestion.data()), suggestion.size());
    priors.write(reinterpret_cast<const char*>(row.data()), sizeof(row));
    double target_p = _cvtsh_ss(row[tok]);
    clamped += target_p < 1.e-9;
    bits -= std::log2(std::max(target_p, 1.e-9));
    match_hits += suggestion[0] == tok;

    bit_context = 1;
    for (int shift = 7; shift >= 0; --shift) {
      int b = (raw >> shift) & 1;
      for (auto& m : matches) m.Perceive(b);
      bit_context = bit_context * 2 + b;
    }
    bit_context = raw;
    history[ring++] = raw;
    if (ring == history.size()) ring = 0;
    for (auto& ctx : contexts) ctx.Update();
    longest = 0;
    for (auto& m : matches) m.ByteUpdate();
    const auto best = std::max_element(matches.begin(), matches.end(),
        [](const Match& a, const Match& b) { return a.MatchLength() < b.MatchLength(); });
    suggestion = {index[best->MatchByte()], static_cast<Byte>(std::min(15, best->MatchLength() / 8))};

    ppm->ppmd_UpdateByte(raw);
    ppm->ppmd_PrepareByte();
    float total = 0;
    // Match ByteModel's raw-byte reduction order, including any padded classes.
    for (int c = 0; c < 256; ++c)
      if (index[c] < vocabulary) total += static_cast<float>(std::max(1U, ppm->sqp[c]));
    for (int i = 0; i < vocabulary; ++i)
      weights[i] = static_cast<float>(std::max(1U, ppm->sqp[alphabet[i]]));
    for (int i = 0; i < vocabulary; i += 8) {
      const auto f = _mm256_div_ps(_mm256_loadu_ps(&weights[i]), _mm256_set1_ps(total));
      const auto h = _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&row[i]), h);
    }
    if (++n % 5000000 == 0)
      std::cerr << n << " raw bytes, prior " << bits / n << " bpb\n";
  }
  tokens.close();
  priors.close();
  match.close();
  if (!input.eof() || !tokens || !priors || !match || !n)
    throw std::runtime_error("incomplete feature write");
  std::cout << "{\"rows\":" << n << ",\"prior_bpb\":" << bits/n
            << ",\"prior_target_floor_count\":" << clamped
            << ",\"match_accuracy\":" << double(match_hits)/n << "}\n";
  ppm->ReleaseHeap();
  ppmd_page::schluss();
}
