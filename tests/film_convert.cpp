// The Switch's colour conversion (convert.inl, convert_block_neon) against the plain one: every luma with every pair of tints, several alpha
// thresholds, both formats. On the PC with tests/neon_shim.hpp: bash scripts/film_convert_test.sh
#include "neon_shim.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <utility>
static std::uint16_t g_th0 = 0, g_th1 = 0;
#include "../runtime/src/ipu/convert.inl"
int main() {
    long blocks = 0, bad = 0;
    for (const auto [t0, t1] : {std::pair{0, 0}, {16, 100}, {255, 256}, {1, 511}, {300, 20}, {200, 255}}) {
        g_th0 = static_cast<std::uint16_t>(t0), g_th1 = static_cast<std::uint16_t>(t1);
        for (int cb = 0; cb < 256; ++cb)
            for (int cr = 0; cr < 256; ++cr) {
                std::uint8_t raw[384], a[1024], b[1024];
                for (int i = 0; i < 256; ++i) raw[i] = static_cast<std::uint8_t>(i * 7 + cr);  // all 256 lumas
                for (int i = 0; i < 64; ++i) raw[256 + i] = static_cast<std::uint8_t>(i & 1 ? cb : cb + i), raw[320 + i] = static_cast<std::uint8_t>(i & 2 ? cr : cr - i);
                for (int i = 0; i < 64; i += 3) raw[256 + i] = static_cast<std::uint8_t>(cb), raw[320 + i] = static_cast<std::uint8_t>(cr);
                convert_block<false>(raw, a), convert_block_neon<false>(raw, b);
                bad += std::memcmp(a, b, 1024) != 0;
                convert_block<true>(raw, a), convert_block_neon<true>(raw, b);
                bad += std::memcmp(a, b, 512) != 0;
                blocks += 2;
            }
    }
    std::printf("film_convert: %ld blocks, %ld differ\n", blocks, bad);
    return bad != 0;
}
