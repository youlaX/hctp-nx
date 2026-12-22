#pragma once

// Hand-written steps for the loops a game spends most of its time in (scripts/native_functions.py puts the calls into the generated
// units). Each one runs a loop ahead over the turns whose outcome is known and leaves registers, memory and cycle budget exactly as those
// turns would have; the generated code goes on from there and always does the last turn itself. When anything is out of the ordinary
// (an address outside main memory, overlapping copies, a budget that would run out, the write watch) it does nothing.
// PS2_EE_NATIVE=0 turns all of them off.

#include <ps2/generated.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace ps2 {
extern std::uint32_t g_ee_native;
}

namespace ps2::native {

inline void put32(Reg128 &r, std::uint32_t v) { r.sd[0] = static_cast<std::int32_t>(v); }
inline bool in_ram(std::uint64_t at, std::uint64_t bytes) { return at < kRamSize && bytes <= kRamSize - at; }
// how many turns of `cost` cycles fit so that no turn ends below zero (the generated loop would hand over to another thread there)
inline std::uint64_t turns(const Cpu &c, std::uint64_t want, std::int32_t cost) {
    return c.budget <= 0 ? 0 : std::min<std::uint64_t>(want, static_cast<std::uint64_t>(c.budget / cost));
}
// a copy going up in small steps gives what memmove gives, unless the target starts inside the source
inline bool plain_copy(std::uint64_t to, std::uint64_t from, std::uint64_t bytes) {
    return in_ram(to, bytes) && in_ram(from, bytes) && (to <= from || to >= from + bytes) && g_store_ram_end == kRamSize;
}

// HCTP 00162870: looks for a pair of bytes (r4, r3) in a table of four-byte entries at r8; r5 counts up to r7
inline void find_pair(Cpu &c) {
    if (!g_ee_native || c.r[4].d[0] > 255u || c.r[3].d[0] > 255u) return;
    const std::uint64_t at = c.r[8].d[0], i = c.r[5].d[0], n = c.r[7].d[0];
    if (n >= (1u << 23) || i >= n) return;
    const std::uint64_t left = n - i - 1;  // the last entry is the generated code's
    if (left < 4 || !in_ram(at, left * 4)) return;
    const std::uint8_t *const p = PS2_RAM + at;
    const std::uint32_t first = c.r[4].w[0], both = first | c.r[3].w[0] << 8;
    std::uint64_t done = 0;
    std::int32_t budget = c.budget;
    while (left - done >= 16) {
        std::uint32_t v[16], hit = 0, half = 0;
        std::memcpy(v, p + done * 4, sizeof v);
        for (int k = 0; k < 16; ++k) {
            hit += (v[k] & 0xFFFFu) == both;
            half += (v[k] & 0xFFu) == first;
        }
        const std::int32_t cost = 16 * 8 + static_cast<std::int32_t>(half) * 3;  // a first byte that fits costs the look at the second
        if (hit || budget < cost) break;
        budget -= cost;
        done += 16;
    }
    while (done < left) {
        std::uint16_t v;
        std::memcpy(&v, p + done * 4, sizeof v);
        const std::int32_t cost = (v & 0xFFu) == first ? 11 : 8;
        if (v == both || budget < cost) break;
        budget -= cost;
        ++done;
    }
    if (!done) return;
    c.budget = budget;
    put32(c.r[5], static_cast<std::uint32_t>(i + done));
    put32(c.r[8], static_cast<std::uint32_t>(at + done * 4));
}

// HCTP 00124D44: memcpy's 32-byte turns, r5 to r7, r6 bytes left
inline void copy32(Cpu &c) {
    if (!g_ee_native || c.r[6].d[0] < 64u || c.r[6].d[0] >= kRamSize) return;
    const std::uint64_t to = c.r[7].d[0], from = c.r[5].d[0], k = turns(c, c.r[6].d[0] / 32 - 1, 11), bytes = k * 32;
    if (!k || ((to | from) & 15u) || !plain_copy(to, from, bytes)) return;
    std::memmove(PS2_RAM + to, PS2_RAM + from, bytes);
    put32(c.r[5], static_cast<std::uint32_t>(from + bytes));
    put32(c.r[7], static_cast<std::uint32_t>(to + bytes));
    put32(c.r[6], static_cast<std::uint32_t>(c.r[6].d[0] - bytes));
    c.budget -= static_cast<std::int32_t>(k) * 11;
}

// HCTP 00124DAC: memcpy's single bytes, r5 to r3, r6 + 1 bytes left (r4 is -1, where r6 stops)
inline void copy_bytes(Cpu &c) {
    if (!g_ee_native || c.r[6].d[0] < 8u || c.r[6].d[0] >= kRamSize || c.r[4].d[0] != ~0ull) return;
    const std::uint64_t to = c.r[3].d[0], from = c.r[5].d[0], k = turns(c, c.r[6].d[0], 7);
    if (!k || !plain_copy(to, from, k)) return;
    std::memmove(PS2_RAM + to, PS2_RAM + from, k);
    put32(c.r[5], static_cast<std::uint32_t>(from + k));
    put32(c.r[3], static_cast<std::uint32_t>(to + k));
    put32(c.r[6], static_cast<std::uint32_t>(c.r[6].d[0] - k));
    c.budget -= static_cast<std::int32_t>(k) * 7;
}

// HCTP 001415D0, 00141614, 00141644: the other memcpy, `step` bytes a turn from r5 - step to r4 - step while r4 is not past r24
template <std::uint32_t step>
inline void copy_to_end(Cpu &c) {
    const std::uint64_t to = c.r[4].d[0], from = c.r[5].d[0], end = c.r[24].d[0];
    if (!g_ee_native || to < step || from < step || end >= kRamSize || to + step > end) return;
    const std::uint64_t k = turns(c, (end - to) / step, 6), bytes = k * step;
    if (k < 2 || ((to | from) & (step - 1)) || !plain_copy(to - step, from - step, bytes)) return;
    std::memmove(PS2_RAM + (to - step), PS2_RAM + (from - step), bytes);
    put32(c.r[4], static_cast<std::uint32_t>(to + bytes));
    put32(c.r[5], static_cast<std::uint32_t>(from + bytes));
    c.budget -= static_cast<std::int32_t>(k) * 6;
}

// HCTP 003E30C8 and 003E31D0: the movie library's search for a start code (00 00 01). Nothing happens at a byte that is not 0 while no 0
// has been seen (r3 = 0): on to the next 0 at once. at: r17 or r16, the byte in r2; copy: 003E31D0 also moves the bytes to r17.
template <bool copy>
inline void start_code(Cpu &c) {
    if (!g_ee_native || c.r[3].d[0] || !c.r[2].d[0] || c.r[20].d[0] != 1u) return;
    Reg128 &source = c.r[copy ? 16 : 17];
    const std::uint64_t at = source.d[0], end = c.r[18].d[0];
    constexpr std::int32_t cost = copy ? 12 : 10;
    if (end >= kRamSize || at + 8 >= end) return;
    std::uint64_t k = turns(c, end - at - 1, cost);
    if (!k || static_cast<std::uint8_t>(c.r[2].w[0]) != PS2_RAM[at]) return;
    if (const void *zero = std::memchr(PS2_RAM + at, 0, k)) k = static_cast<std::uint64_t>(static_cast<const std::uint8_t *>(zero) - (PS2_RAM + at));
    if (!k) return;
    if constexpr (copy) {
        const std::uint64_t to = c.r[17].d[0];
        if (to >= kRamSize || !in_ram(to, k) || (to > at && to <= at + k) || g_store_ram_end != kRamSize) return;
        std::memmove(PS2_RAM + to, PS2_RAM + at, k);
        put32(c.r[17], static_cast<std::uint32_t>(to + k));
    }
    put32(source, static_cast<std::uint32_t>(at + k));
    c.r[2].sd[0] = static_cast<std::int8_t>(PS2_RAM[at + k]);
    c.budget -= static_cast<std::int32_t>(k) * cost;
}

// ---- The film player's motion compensation (Sony's libmpeg). A block of the new picture starts as a piece of an earlier one, or the mean
// of two, at half-pixel steps. These do a whole call; false = the generated code does it (an unusual address, or a budget that would run
// out on the way, where the generated code hands over to another thread). Registers: only temporaries are left different.

// main memory (also through its uncached mirrors) or the scratchpad, `bytes` of it in one piece; null for anything else
inline std::uint8_t *film_memory(std::uint32_t at, std::uint32_t bytes) {
    if (at >> 14 == 0x70000000u >> 14) return (at & 0x3FFFu) + bytes <= 0x4000u ? PS2_SPR + (at & 0x3FFFu) : nullptr;
    const std::uint32_t top = at >> 28, p = at & 0x0FFFFFFFu;
    if ((top != 0 && top != 2 && top != 3) || p >= kRamSize || bytes > kRamSize - p) return nullptr;
    return PS2_RAM + p;
}

// _rix_abc / _ri0_abc: r4 points at { to, x shift, rows, rows in the block below, step, from, from one block to the right }.
// Chroma: 8 pixels wide, both colours; else 16. Mean: with what `to` holds. HalfX, HalfY: with the pixel to the right, below.
template <bool Chroma, bool Mean, bool HalfX, bool HalfY> bool motion(Cpu &c) {
    if (!g_ee_native || g_store_ram_end != kRamSize) return false;
    std::uint32_t q[7];
    const std::uint8_t *const at = film_memory(c.r[4].w[0], sizeof q);
    if (!at) return false;
    std::memcpy(q, at, sizeof q);
    const std::uint32_t shift = q[1] & 15u, step = q[4];
    constexpr std::uint32_t kWide = Chroma ? 8 : 16, kCross = Chroma ? 320 : 128, kPlanes = Chroma ? 2 : 1;
    if (q[2] > 16u || q[3] > 16u || step - 1u >= 64u || (q[0] & 15u) || (!Chroma && ((q[5] | q[6]) & 15u)) || (step & (Chroma ? 7u : 15u))) return false;
    const std::uint32_t upper = HalfY ? q[2] : std::max(1u, q[2]), rows = upper + q[3], parts = q[3] ? 2 : 1;
    // cycles of the generated code: the start, a plane's start, a row, the end of a part (and of a plane)
    constexpr int kStart = Chroma ? (Mean || HalfX || HalfY ? (Mean && !HalfX && !HalfY ? 8 : 10) : 8)
                                  : (HalfY ? (HalfX ? 25 : 17) : (HalfX ? 11 : 9));
    constexpr int kRow = Chroma ? (HalfY ? (HalfX ? 21 : 15) : (HalfX ? 18 : 11)) + (Mean ? 6 : 0)
                                : (HalfY ? (HalfX ? 29 : 20) : (HalfX ? 24 : 12)) + (Mean ? 10 : 0);
    const int cost = kStart + 2 + static_cast<int>(kPlanes) * (kRow * static_cast<int>(rows) + (Chroma && HalfY ? 7 : 6) * static_cast<int>(parts) + (Chroma ? (HalfY ? (HalfX ? 14 : 8) + 9 : 2 + 8) : 0));
    if (c.budget < cost) return false;
    const std::uint32_t reach = (rows + (HalfY ? 1u : 0u)) * step + kCross + 64u + 16u;
    const std::uint8_t *const left = film_memory(q[5], reach), *const right = film_memory(q[6], reach);
    std::uint8_t *const to = film_memory(q[0], rows * step * 2u + 128u + 32u);
    if (!left || !right || !to) return false;
    for (std::uint32_t plane = 0; plane < kPlanes; ++plane) {
        std::uint8_t two[2][48];  // this row and the one above
        const auto fetch = [&](std::uint32_t row, std::uint8_t *line) {
            const std::uint32_t from = row * step + plane * 64u + (row >= upper + (HalfY ? 1u : 0u) ? kCross : 0u);
            std::memcpy(line, left + from, kWide);
            std::memcpy(line + kWide, right + from, kWide);
            if constexpr (Chroma) std::memcpy(line + 16, line, 16);
        };
        if constexpr (HalfY) fetch(0, two[0]);
        for (std::uint32_t row = 0; row < rows; ++row) {
            std::uint8_t *const a = two[HalfY ? row & 1u : 0u] + shift, *const b = two[HalfY ? ~row & 1u : 0u] + shift;
            fetch(HalfY ? row + 1 : row, b - shift);
            std::uint16_t line[kWide];
            const int round = !Chroma && Mean && row ? 1 : 2;  // _rix_111 loses its 2 after the first row (001060E4): the same here
            if constexpr (HalfX && HalfY)
                for (std::uint32_t x = 0; x < kWide; ++x) line[x] = static_cast<std::uint16_t>((a[x] + a[x + 1] + b[x] + b[x + 1] + round) >> 2);
            else if constexpr (HalfX)
                for (std::uint32_t x = 0; x < kWide; ++x) line[x] = static_cast<std::uint16_t>((b[x] + b[x + 1] + 1) >> 1);
            else if constexpr (HalfY)
                for (std::uint32_t x = 0; x < kWide; ++x) line[x] = static_cast<std::uint16_t>((a[x] + b[x] + 1) >> 1);
            else
                for (std::uint32_t x = 0; x < kWide; ++x) line[x] = b[x];
            std::uint8_t *const out = to + plane * 128u + row * step * 2u;
            if constexpr (Mean) {
                std::uint16_t old[kWide];
                std::memcpy(old, out, sizeof old);
                for (std::uint32_t x = 0; x < kWide; ++x) line[x] = static_cast<std::uint16_t>((old[x] + line[x] + 1) >> 1);
            }
            std::memcpy(out, line, sizeof line);
        }
    }
    c.budget -= cost;
    return true;
}

// _copyAddRefImage (Add) and _copyRefImage: the finished block, 384 pixels of 16 bits at r5 (with the differences at r6 added), as bytes at r4
template <bool Add> bool finish_block(Cpu &c) {
    constexpr int cost = Add ? 4 + 17 * 24 + 2 : 4 + 12 * 24 + 2 + 6;
    if (!g_ee_native || g_store_ram_end != kRamSize || c.budget < cost || ((c.r[4].w[0] | c.r[5].w[0] | (Add ? c.r[6].w[0] : 0u)) & 15u)) return false;
    std::uint8_t *const to = film_memory(c.r[4].w[0], 384);
    const std::uint8_t *const from = film_memory(c.r[5].w[0], 768), *const more = Add ? film_memory(c.r[6].w[0], 768) : from;
    if (!to || !from || !more) return false;
    for (int k = 0; k < 24; ++k) {
        std::int16_t v[16], d[16];
        std::uint8_t out[16];
        std::memcpy(v, from + k * 32, sizeof v);
        if constexpr (Add) {
            std::memcpy(d, more + k * 32, sizeof d);
            for (int x = 0; x < 16; ++x) v[x] = static_cast<std::int16_t>(static_cast<std::uint16_t>(v[x]) + static_cast<std::uint16_t>(d[x]));
        }
        for (int x = 0; x < 16; ++x) out[x] = static_cast<std::uint8_t>(std::max<std::int16_t>(0, std::min<std::int16_t>(255, v[x])));
        std::memcpy(to + k * 16, out, sizeof out);
    }
    c.budget -= cost;
    return true;
}

// the routine of the game at this address, as above; false for any other
inline bool motion_at(Cpu &c, std::uint32_t address) {
    switch (address) {
    case 0x00105558u: return motion<false, false, false, false>(c);
    case 0x001055D0u: return motion<true, false, false, false>(c);
    case 0x00105668u: return motion<false, false, false, true>(c);
    case 0x00105720u: return motion<true, false, false, true>(c);
    case 0x001057F0u: return motion<false, false, true, false>(c);
    case 0x001058A0u: return motion<true, false, true, false>(c);
    case 0x00105958u: return motion<false, false, true, true>(c);
    case 0x00105A50u: return motion<true, false, true, true>(c);
    case 0x00105B50u: return motion<false, true, false, false>(c);
    case 0x00105BF0u: return motion<true, true, false, false>(c);
    case 0x00105CA0u: return motion<false, true, false, true>(c);
    case 0x00105D80u: return motion<true, true, false, true>(c);
    case 0x00105E68u: return motion<false, true, true, false>(c);
    case 0x00105F40u: return motion<true, true, true, false>(c);
    case 0x00106010u: return motion<false, true, true, true>(c);
    case 0x00106130u: return motion<true, true, true, true>(c);
    default: return false;
    }
}

// _slice0's turn, as many macroblocks as can be done here (runtime/src/ipu/film.inl). true: another thread is to run, the game's code
// goes on at its turn afterwards.
bool film_strip(Cpu &c);

}  // namespace ps2::native
