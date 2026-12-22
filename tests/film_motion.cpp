// The hand-written film routines (native_loops.hpp: motion, finish_block) against the game's own translated ones: the same random calls
// run both ways from the same memory; afterwards main memory, scratchpad, the cycle budget and every register a caller may rely on must be
// equal. Needs a game's units (SLES_520.36). Build and run: bash scripts/film_motion_test.sh
#include <ps2/generated.hpp>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace ps2 { extern std::uint32_t g_ee_native; }
using namespace ps2;

void register_generated_code();

int main() {
    register_generated_code();
    static const std::uint32_t kLuma[] = {0x105558, 0x105668, 0x1057F0, 0x105958, 0x105B50, 0x105CA0, 0x105E68, 0x106010}, kChroma[] = {0x1055D0, 0x105720, 0x1058A0, 0x105A50, 0x105BF0, 0x105D80, 0x105F40, 0x106130};
    std::mt19937 rng(1);
    const auto pick = [&](std::uint32_t n) { return static_cast<std::uint32_t>(rng() % n); };
    constexpr std::uint32_t kPlay = 0x800000, kPlaySize = 0x10000, kRecord = 0x7F0000;
    for (std::uint32_t i = 0; i < 4; ++i) { const std::uint32_t v = 0x00FF00FFu; std::memcpy(PS2_RAM + 0x1062F0 + i * 4, &v, 4); }
    std::vector<std::uint8_t> ram(kPlaySize), spr(0x4000), ram1(kPlaySize), spr1(0x4000);
    long bad = 0, done[18] = {}, fell[18] = {};
    double ms[18][2] = {};
    for (long n = 0; n < 180000; ++n) {
        const int what = static_cast<int>(n % 18);
        const bool chroma = what >= 8 && what < 16;
        for (auto &v : ram) if ((&v - ram.data()) % 7 == static_cast<long>(n % 7)) v = static_cast<std::uint8_t>(rng());  // new pixels, a seventh at a time
        const auto place = [&](std::uint32_t bytes, std::uint32_t align) {  // anywhere: main memory, a mirror of it, the scratchpad
            const std::uint32_t k = pick(4);
            if (k == 3 && bytes <= 0x4000) return 0x70000000u + pick((0x4000 - bytes) / align + 1) * align;
            return (k == 1 ? 0x20000000u : k == 2 ? 0x30000000u : 0u) + kPlay + pick((kPlaySize - bytes) / align + 1) * align;
        };
        if (n % 5 == 0) for (auto &v : spr) v = static_cast<std::uint8_t>(rng());
        Cpu start{};
        for (int r = 1; r < 32; ++r) start.r[r].d[0] = rng(), start.r[r].d[1] = rng();
        start.r[31].d[0] = 0x00105400;
        start.r[29].d[0] = 0x1F00000;
        start.budget = 100000;
        std::uint32_t entry, q[7] = {};
        if (what < 16) {
            const std::uint32_t field = pick(2) + 1, total = (chroma ? 8u : 16u) / (pick(3) ? 1 : 2), step = (chroma ? 8u : 16u) * field;
            q[1] = pick(chroma ? 8 : 16), q[4] = step;
            const bool below = (what & 1) != 0;
            q[2] = pick(4) ? pick(total) + (below ? 0 : 1) : total - (below ? 1 : 0);
            if (q[2] > total) q[2] = total;
            q[3] = pick(3) ? total - std::min(q[2], total) : 0;
            q[0] = place(2048, 16), q[5] = place(2048, chroma ? 8 : 16), q[6] = place(2048, chroma ? 8 : 16);
            if (n % 97 == 0) q[5] = 0x70003FF0;  // over the scratchpad's edge
            entry = chroma ? kChroma[what - 8] : kLuma[what];
            std::memcpy(PS2_RAM + kRecord, q, sizeof q);
            start.r[4].d[0] = kRecord;
            // what a mean is made with are pixels: 0 to 255 in 16 bits
            if (what & 4) {
                const std::uint32_t at = q[0];
                std::uint8_t *p = at >= 0x70000000u ? spr.data() + (at & 0x3FFF) : ram.data() + ((at & 0x0FFFFFFF) - kPlay);
                for (int i = 1; i < 2048; i += 2) p[i] = 0;
            }
        } else {
            entry = what == 16 ? 0x106248 : 0x1062A8;
            start.r[4].d[0] = place(384, 16), start.r[5].d[0] = place(768, 16), start.r[6].d[0] = place(768, 16);
        }
        Cpu end[2];
        for (int way = 0; way < 2; ++way) {
            std::memcpy(PS2_RAM + kPlay, ram.data(), kPlaySize);
            std::memcpy(PS2_SPR, spr.data(), 0x4000);
            g_ee_native = static_cast<std::uint32_t>(way);
            Cpu &c = end[way];
            c = start;
            if (way && n % 11 == 0) c.budget = start.budget - end[0].budget;  // exactly the time it takes: enough
            const auto t = std::chrono::steady_clock::now();
            call(c, entry, 0);
            if (c.pc != 0x00105400u) std::printf("%06X came back to %08X\n", entry, c.pc), std::exit(1);
            ms[what][way] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
            if (!way) std::memcpy(ram1.data(), PS2_RAM + kPlay, kPlaySize), std::memcpy(spr1.data(), PS2_SPR, 0x4000);
        }
        bool same = !std::memcmp(ram1.data(), PS2_RAM + kPlay, kPlaySize) && !std::memcmp(spr1.data(), PS2_SPR, 0x4000) && (n % 11 == 0 ? end[1].budget == 0 : end[0].budget == end[1].budget);
        for (int r : {16, 17, 18, 19, 20, 21, 22, 23, 26, 27, 28, 29, 30, 31}) same = same && !std::memcmp(&end[0].r[r], &end[1].r[r], 16);
        (end[1].r[12].d[0] == start.r[12].d[0] && end[1].r[8].d[0] == start.r[8].d[0] ? done : fell)[what]++;
        if (!same && ++bad <= 10)
            std::printf("DIFFERENT: %06X record %08X %u %u %u %u %08X %08X, r4 %08X r5 %08X r6 %08X, budget %d -> %d / %d, memory %d scratchpad %d\n", entry, q[0], q[1], q[2], q[3], q[4], q[5], q[6], start.r[4].w[0], start.r[5].w[0], start.r[6].w[0],
                        start.budget, end[0].budget, end[1].budget, std::memcmp(ram1.data(), PS2_RAM + kPlay, kPlaySize), std::memcmp(spr1.data(), PS2_SPR, 0x4000));
    }
    for (int k = 0; k < 18; ++k) std::printf("%06X: %ld by hand, %ld left to the translation; %.0f ns and %.0f ns a call\n", k < 8 ? kLuma[k] : k < 16 ? kChroma[k - 8] : k == 16 ? 0x106248 : 0x1062A8, done[k], fell[k], ms[k][0] * 1e6 / 10000, ms[k][1] * 1e6 / 10000);
    std::printf("%ld calls different\n", bad);
    return bad != 0;
}
