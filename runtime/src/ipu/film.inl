// The film player's macroblock loop (Sony's libmpeg, _slice0) as one hand-written decoder; part of ipu.cpp, whose reader and block decoder
// it uses. The game's own loop gives the video chip two to seven commands a macroblock, waits for each, moves pieces of the older pictures
// to the scratchpad and calls a routine per block; here a macroblock is read, predicted and written in one go.
//
// Called where the game's loop turns (00106B20, scripts/native_functions.py). It does whole macroblocks as long as everything is usual
// and leaves the game's variables as its loop would, so that the game's code can go on at any turn: the end of a strip, damaged data, too
// little data, a kind of picture not handled here (field pictures, dual prime, concealment vectors) all stay with it.
// The game finishes a macroblock one turn late (its scratchpad has two halves). What is done here is finished at once; the last one before
// the game's code goes on is left there as a block without prediction that gives the same pixels again.
// PS2_FILM_NATIVE=0 turns it off (PS2_EE_NATIVE=0 too, with all other hand-written loops). PS2_FILM_HASH=1 logs a sum of every picture that goes to the colour conversion, to compare the two ways.

typedef std::uint8_t U8x16 __attribute__((vector_size(16)));
typedef std::uint8_t U8x8 __attribute__((vector_size(8)));
typedef std::uint16_t U16x8 __attribute__((vector_size(16)));
typedef std::int16_t S16x8 __attribute__((vector_size(16)));

inline U8x16 load16(const std::uint8_t *p) { U8x16 v; std::memcpy(&v, p, 16); return v; }
inline U8x16 mean2(U8x16 a, U8x16 b) {  // (a + b + 1) >> 1
#if defined(__aarch64__) || defined(PS2_NEON_SHIM)
    return (U8x16)vrhaddq_u8((uint8x16_t)a, (uint8x16_t)b);
#elif defined(__SSE2__) || defined(__AVX2__)
    return (U8x16)_mm_avg_epu8((__m128i)a, (__m128i)b);
#else
    for (int i = 0; i < 16; ++i) a[i] = static_cast<std::uint8_t>((a[i] + b[i] + 1) >> 1);
    return a;
#endif
}
inline U16x8 wide_low(U8x16 v) { return __builtin_convertvector(__builtin_shufflevector(v, v, 0, 1, 2, 3, 4, 5, 6, 7), U16x8); }
inline U16x8 wide_high(U8x16 v) { return __builtin_convertvector(__builtin_shufflevector(v, v, 8, 9, 10, 11, 12, 13, 14, 15), U16x8); }
inline U8x16 mean4(U8x16 a, U8x16 b, U8x16 c, U8x16 d, std::uint16_t round) {  // (a + b + c + d + round) >> 2
    const U16x8 low = (wide_low(a) + wide_low(b) + wide_low(c) + wide_low(d) + round) >> 2, high = (wide_high(a) + wide_high(b) + wide_high(c) + wide_high(d) + round) >> 2;
    return __builtin_shufflevector(__builtin_convertvector(low, U8x8), __builtin_convertvector(high, U8x8), 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
// sixteen pixels of a row that begins in one block and goes on in the block to its right, from pixel `shift` (0 to 16)
inline U8x16 across(U8x16 left, U8x16 right, unsigned shift) {
#if defined(__aarch64__) || defined(PS2_NEON_SHIM)
    static const std::uint8_t kCount[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const uint8x16x2_t both = {{(uint8x16_t)left, (uint8x16_t)right}};
    return (U8x16)vqtbl2q_u8(both, vaddq_u8(vld1q_u8(kCount), vdupq_n_u8(static_cast<std::uint8_t>(shift))));
#else
    std::uint8_t both[48];
    std::memcpy(both, &left, 16), std::memcpy(both + 16, &right, 16), std::memcpy(both + 32, &right, 16);
    return load16(both + shift);
#endif
}

struct FilmImage {  // a picture: columns of 16 x 16 macroblocks, each 256 luma, 64 blue and 64 red bytes
    std::uint32_t at = 0, high = 0;  // where, and how many macroblocks high
};

struct Film {
    std::uint32_t total = 0, field_pick[4] = {}, type = 0, motion = 0, dct = 0;
    std::int32_t address = 0, step = 0;  // the macroblock, and how far away the next coded one is
    std::int32_t vector[8] = {};         // [r * 4 + s * 2 + t]
};

// One prediction: `rows` rows (8 or 16) at (x, y), y counted in rows of the picture, every `skip`-th of them, to `to` (a macroblock's
// layout) from its row `first`. False: it would leave main memory.
template <bool Chroma>
bool film_rows(std::uint8_t *to, const FilmImage &from, int x, int y, int skip, int first, int rows, bool half_x, bool half_y, bool mean) {
    constexpr int kSize = Chroma ? 8 : 16, kBits = Chroma ? 3 : 4;
    const std::int64_t column = (x >> kBits) * static_cast<std::int64_t>(from.high) * 384;
    const auto where = [&](int line) { return from.at + column + (line >> kBits) * std::int64_t{384} + (line & (kSize - 1)) * kSize + (Chroma ? 256 : 0); };
    const int last = y + (rows - 1 + half_y) * skip;
    const std::int64_t next = static_cast<std::int64_t>(from.high) * 384;
    if (where(y) < 0 || where(last) + next + 128 > static_cast<std::int64_t>(kRamSize)) return false;
    const unsigned shift = static_cast<unsigned>(x) & (kSize - 1);
    for (int plane = 0; plane < (Chroma ? 2 : 1); ++plane) {
        const std::uint8_t *const ram = PS2_RAM + plane * 64;
        const auto fetch = [&](int line, U8x16 &a, U8x16 &b) {  // a row, and the same one pixel further on
            const std::uint8_t *const p = ram + where(line);
            if constexpr (Chroma) {
                std::uint64_t two[2];
                std::memcpy(two, p, 8), std::memcpy(two + 1, p + next, 8);
                typedef std::uint64_t U64x2 __attribute__((vector_size(16)));
                const U8x16 v = (U8x16)(U64x2){two[0], two[1]};
                a = shift ? across(v, v, shift) : v;
                if (half_x) b = across(v, v, shift + 1);
            } else {
                const U8x16 l = load16(p);
                if (!shift && !half_x) { a = l; return; }
                const U8x16 r = load16(p + next);
                a = across(l, r, shift);
                if (half_x) b = across(l, r, shift + 1);
            }
        };
        U8x16 a{}, b{}, a2{}, b2{};
        fetch(y, a, b);
        for (int row = 0; row < rows; ++row) {
            U8x16 v;
            if (half_y) {
                fetch(y + (row + 1) * skip, a2, b2);
                // the game's routine for a mean at half steps both ways loses its rounding after the first row (001060E4): the same here
                v = half_x ? mean4(a, b, a2, b2, !Chroma && mean && row ? 1 : 2) : mean2(a, a2);
                a = a2, b = b2;
            } else {
                if (row) fetch(y + row * skip, a, b);
                v = half_x ? mean2(a, b) : a;
            }
            std::uint8_t *const out = to + (Chroma ? 256 + plane * 64 : 0) + (first + row * skip) * kSize;
            if (mean) {
                U8x16 old{};
                std::memcpy(&old, out, kSize);
                v = mean2(old, v);
            }
            std::memcpy(out, &v, kSize);
        }
    }
    return true;
}

// _getRef0 and the routines it picks: one vector's luma and chroma. field: 8 rows, every second one, to rows `line`, from rows `pick`.
bool film_predict(std::uint8_t *to, const FilmImage &from, int mx, int my, int px, int py, bool field, int pick, int line, bool mean) {
    if (field) my >>= 1;
    const int cx = (mx + (mx < 0)) >> 1, cy = (my + (my < 0)) >> 1, skip = field ? 2 : 1, rows = field ? 8 : 16;
    return film_rows<false>(to, from, px + (mx >> 1), py + (my >> 1) * skip + pick, skip, line, rows, mx & 1, my & 1, mean) &&
           film_rows<true>(to, from, (px >> 1) + (cx >> 1), (py >> 1) + (cy >> 1) * skip + pick, skip, line, rows / 2, cx & 1, cy & 1, mean);
}

inline void film_finish(std::uint8_t *to, const std::uint8_t *pred, const std::int16_t *raw) {
    for (int k = 0; k < 384; k += 16) {
        S16x8 a, b;
        std::memcpy(&a, raw + k, 16), std::memcpy(&b, raw + k + 8, 16);
        if (pred) {
            const U8x16 p = load16(pred + k);
            a += (S16x8)wide_low(p), b += (S16x8)wide_high(p);
        }
        const S16x8 zero{}, top = zero + 255;
        a = __builtin_elementwise_min(__builtin_elementwise_max(a, zero), top), b = __builtin_elementwise_min(__builtin_elementwise_max(b, zero), top);
        const U8x16 v = __builtin_shufflevector(__builtin_convertvector((U16x8)a, U8x8), __builtin_convertvector((U16x8)b, U8x8), 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        std::memcpy(to + k, &v, 16);
    }
}

struct Unusual {};  // the game's code does this one

// _motionVector and _calcMV for one of the two directions
void film_vector(std::int32_t &v, unsigned size, bool halve, bool full) {
    const int code = static_cast<std::int16_t>(decode(tables().motion) & 0xFFFFu);
    const int rest = size && code ? static_cast<int>(get(size)) : 0, limit = 16 << size;
    int at = halve ? v >> 1 : v;
    if (full) at >>= 1;
    if (code > 0) {
        at += ((code - 1) << size) + rest + 1;
        if (at >= limit) at -= 2 * limit;
    } else if (code < 0) {
        at -= ((-code - 1) << size) + rest + 1;
        if (at < -limit) at += 2 * limit;
    }
    if (full) at <<= 1;
    v = halve ? at << 1 : at;
}

unsigned long long g_film_blocks = 0, g_film_turns = 0;  // done here, and turns the game's code did

bool film_wanted() {
    static const bool on = !std::getenv("PS2_DUMP_IPU") && !std::getenv("PS2_DUMP_IPU_BITS") && !std::getenv("PS2_TRACE_IPU") && !std::getenv("PS2_TRACE_DMA") && os::env("PS2_FILM_NATIVE") != "0";
    return on && g_ee_native && g_store_ram_end == kRamSize && !g_watch_on;
}

// cycles the game's own loop takes for a macroblock without and with a coded block, about (its opening film, PS2_FILM_TIMES=1, 1.18 million
// macroblocks): the game's clock goes on as before
constexpr int kFilmPlain = 1510, kFilmCoded = 2110;

// PS2_FILM_TIMES=1 with PS2_EE_NATIVE=0: what the game's own loop takes for a macroblock, for the two numbers above
void film_times(Cpu &c) {
    static std::int64_t budget = 0, sum[2] = {}, count[2] = {};
    static std::uint32_t address = 0;
    const std::uint32_t at = ld32(c.r[29].w[0] + 64u), own = c.r[16].w[0];
    const std::int64_t used = budget - c.budget;
    if (at == address + 1 && used > 0) {
        const int skipped = ld32(own + 1740u + (ld32(own + 2064u) ^ 1u) * 320u) != 0;
        sum[skipped] += used;
        if (!(++count[skipped] % 20000)) std::fprintf(stderr, "[film] cycles a turn: with a block %lld (%lld), without %lld (%lld)\n", (long long)(sum[0] / std::max<std::int64_t>(count[0], 1)), (long long)count[0], (long long)(sum[1] / std::max<std::int64_t>(count[1], 1)), (long long)count[1]);
    }
    address = at, budget = c.budget;
}

// The game's variables that matter, all in main memory (its stack and its decoder's record)
bool film_strip(Cpu &c) {
    if (static const bool times = std::getenv("PS2_FILM_TIMES") != nullptr; times) film_times(c);
    if (!film_wanted()) return false;
    part::Scope mark(part::kIpu);
    std::uint8_t *const own = native::film_memory(c.r[16].w[0], 4260), *const stack = native::film_memory(c.r[29].w[0], 176);
    if (!own || !stack) return false;
    const auto get32 = [](const std::uint8_t *p) { std::uint32_t v; std::memcpy(&v, p, 4); return v; };
    const auto put32 = [](std::uint8_t *p, std::uint32_t v) { std::memcpy(p, &v, 4); };
    ++g_film_turns;
    for (;;) {  // again after another thread or an interrupt has run
        if (g_busy || g_decoding || g_out_held || g_starved || !g_out.empty() || (dmac::read(kD3Chcr) & 0x100u) || (dmac::read(0x1000D400u) & 0x100u) || (g_ctrl & kEcd)) return false;
        const auto field = [&](unsigned at) { return get32(own + at); };
        const std::uint32_t kind = field(336);  // I, P, B
        if (kind - 1u > 2u || field(372) != 3u || field(384) || field(284)) return false;
        Film s;
        s.total = c.r[19].w[0];
        std::memcpy(s.vector, stack, 32), std::memcpy(s.field_pick, stack + 32, 16);
        s.address = static_cast<std::int32_t>(get32(stack + 64)), s.step = static_cast<std::int32_t>(get32(stack + 68));
        s.type = get32(stack + 72), s.motion = get32(stack + 76), s.dct = get32(stack + 80);
        std::uint32_t side = field(2064), scale = field(436), fresh = field(432);
        const int across_mb = static_cast<int>(field(300));
        const bool newer = field(2120) != 0, frame_only = field(380) != 0;
        if (across_mb <= 0 || across_mb > 256 || side > 1u || s.address < 0) return false;
        const auto image = [&](unsigned at) {
            FilmImage i;
            if (const std::uint8_t *p = native::film_memory(field(at), 20)) i.at = get32(p), i.high = get32(p + 16);
            const std::uint32_t top = i.at >> 28;
            if ((top != 0 && top != 2 && top != 3) || i.high > 256u) i.high = 0;
            i.at &= 0x0FFFFFFFu;
            return i;
        };
        const FilmImage to = image(448), before = image(440), after = image(444);
        if (!to.high || (to.at & 15u)) return false;

        // the block of the turn before, which the game finishes now
        if (s.address) {
            const std::uint32_t half = (side ^ 1u) * 320u;
            Cpu &r = c;
            const Reg128 r4 = r.r[4], r5 = r.r[5], r6 = r.r[6];
            bool done = true;
            const std::uint32_t jobs = field(1736 + half) ? field(1724 + half) : 0;
            const bool plain = field(1728 + half) != 0;
            if (jobs > 4u || (!plain && !field(1736 + half))) done = false;
            for (std::uint32_t k = 0; done && k < jobs; ++k) {
                r.r[4].sd[0] = static_cast<std::int32_t>(c.r[16].w[0] + 1424u + half + 28u * k + 72u);
                done = native::motion_at(r, field(1464 + half + 4 * k));
                r.r[4].sd[0] = static_cast<std::int32_t>(c.r[16].w[0] + 1424u + half + 28u * k + 184u);
                done = done && native::motion_at(r, field(1480 + half + 4 * k));
            }
            if (done) {
                r.r[4].sd[0] = static_cast<std::int32_t>(field(1720 + half));
                r.r[5].sd[0] = static_cast<std::int32_t>(plain ? field(1428 + half) : field(2076));
                r.r[6].sd[0] = static_cast<std::int32_t>(field(1428 + half));
                done = plain || field(1740 + half) ? native::finish_block<false>(r) : native::finish_block<true>(r);
            }
            r.r[4] = r4, r.r[5] = r5, r.r[6] = r6;
            if (!done) return false;
        }

        std::uint8_t *last = nullptr;
        bool go_on = true;
        const std::uint32_t control = g_ctrl;
        g_ctrl = (g_ctrl & ~(0x07000000u | kScd)) | (kind << 24);
        while (go_on && c.budget >= 0) {
            const Film kept = s;
            const std::uint32_t kept_scale = scale, kept_fresh = fresh;
            const std::size_t kept_bit = g_bit;
            const std::array<std::int16_t, 3> kept_dc = {g_dc[0], g_dc[1], g_dc[2]};
            std::uint8_t *dest = nullptr;
            try {
                go_on = atomic([&] {
                    if (!s.step) {
                        if (!peek(23)) throw Unusual{};  // the strip ends
                        for (;;) {
                            const std::uint32_t v = decode(tables().mbai) & 0xFFFFu;
                            if (v == 34u) continue;
                            s.step += v == 35u ? 33 : static_cast<int>(v);
                            if (v != 35u) break;
                        }
                    }
                    if (static_cast<std::uint32_t>(s.address) >= s.total || s.step <= 0) throw Unusual{};
                    const int column = s.address % across_mb, row = s.address / across_mb;
                    const std::int64_t place = to.at + (static_cast<std::int64_t>(column) * to.high + row) * 384;
                    if (place + 384 > static_cast<std::int64_t>(kRamSize)) throw Unusual{};
                    alignas(16) std::int16_t raw[384];
                    bool coded = false;
                    if (s.step == 1) {  // _decMB0
                        s.type = decode(kind == 1 ? tables().mb_i : kind == 2 ? tables().mb_p : tables().mb_b) & 0xFFFFu;
                        const bool intra = s.type & 1u;
                        if (s.type & 12u) s.motion = frame_only ? 2u : get(2);
                        if ((s.type & 12u) && s.motion != 1u && s.motion != 2u) throw Unusual{};
                        s.dct = !frame_only && (s.type & 3u) ? get(1) : 0u;
                        if (s.type & 16u) scale = get(5);
                        for (unsigned way = 0; way < 2; ++way) {  // forward, backward
                            if (!(s.type & (way ? 4u : 8u))) continue;
                            const unsigned h = field((newer ? 356u : 344u) + way * 8u) - 1u, v = newer ? field(360u + way * 8u) - 1u : h;
                            const bool full = !newer && field(340u + way * 8u);
                            if (h > 14u || v > 14u) throw Unusual{};
                            const bool fields = newer && s.motion == 1u;
                            for (unsigned k = 0; k < (fields ? 2u : 1u); ++k) {
                                if (fields) s.field_pick[k * 2 + way] = get(1);
                                film_vector(s.vector[k * 4 + way * 2], h, false, full);
                                film_vector(s.vector[k * 4 + way * 2 + 1], v, fields, full);
                            }
                            if (newer && !fields) s.vector[4 + way * 2] = s.vector[way * 2], s.vector[4 + way * 2 + 1] = s.vector[way * 2 + 1];
                        }
                        coded = s.type & 3u;
                        if (coded) decode_macroblock(raw, intra, s.dct != 0, fresh != 0, scale & 31u);
                        fresh = intra ? 0u : 1u;
                        if (intra) std::memset(s.vector, 0, sizeof s.vector);
                        if (kind == 2 && !(s.type & 9u)) s.vector[0] = s.vector[1] = s.vector[4] = s.vector[5] = 0, s.motion = 2u;
                    } else {  // _skipMB0
                        if (kind == 1) throw Unusual{};
                        fresh = 1u;
                        if (kind == 2) s.vector[0] = s.vector[1] = s.vector[4] = s.vector[5] = 0;
                        s.motion = 2u;
                        s.type &= ~1u;
                    }
                    dest = PS2_RAM + place;
                    if (s.type & 1u) {
                        film_finish(dest, nullptr, raw);
                    } else {  // _getAllRefs, _doMC
                        alignas(16) std::uint8_t pred[384];
                        const int px = column * 16, py = row * 16;
                        bool any = false;
                        for (unsigned way = 0; way < 2; ++way) {
                            if (way ? !(s.type & 4u) : !(s.type & 8u) && kind != 2) continue;
                            const FilmImage &from = way ? after : before;
                            const std::int32_t *v = s.vector + way * 2;
                            const bool whole = s.motion == 2u || (!way && !(s.type & 8u));
                            if (!from.high || (from.at & 15u)) throw Unusual{};
                            if (whole ? !film_predict(pred, from, v[0], v[1], px, py, false, 0, 0, any)
                                      : !film_predict(pred, from, v[0], v[1], px, py, true, static_cast<int>(s.field_pick[way]), 0, any) ||
                                        !film_predict(pred, from, v[4], v[5], px, py, true, static_cast<int>(s.field_pick[2 + way]), 1, any)) throw Unusual{};
                            any = true;
                        }
                        if (!any) throw Unusual{};
                        if (coded) film_finish(dest, pred, raw);
                        else std::memcpy(dest, pred, 384);
                    }
                    c.budget -= coded ? kFilmCoded : kFilmPlain;
                });
            } catch (const Unusual &) {
                go_on = false;
            } catch (const BadCode &) {
                go_on = false;
            }
            if (!go_on) {
                g_bit = kept_bit;
                std::copy(kept_dc.begin(), kept_dc.end(), g_dc);
                s = kept, scale = kept_scale, fresh = kept_fresh;
                break;
            }
            last = dest;
            ++s.address, --s.step, side ^= 1u;
            ++g_film_blocks;
            commit();
            top_up();
        }
        if (!last) {
            g_ctrl = control;
            return false;
        }
        // the game's variables as after its own turns
        std::memcpy(stack, s.vector, 32), std::memcpy(stack + 32, s.field_pick, 16);
        put32(stack + 64, static_cast<std::uint32_t>(s.address)), put32(stack + 68, static_cast<std::uint32_t>(s.step));
        put32(stack + 72, s.type), put32(stack + 76, s.motion), put32(stack + 80, s.dct);
        put32(own + 2064, side), put32(own + 436, scale), put32(own + 432, fresh);
        put32(own + 2072, get32(PS2_RAM + 0x40A008u));  // the last command was BDEC
        put32(own + 2104, peek_now()), put32(own + 2108, 32u);
        g_last = kBdec;
        g_interrupt = true;
        const std::uint32_t half = (side ^ 1u) * 320u;
        if (std::uint8_t *const again = native::film_memory(field(1428 + half), 768)) {
            for (int k = 0; k < 384; ++k) {
                const std::uint16_t v = last[k];
                std::memcpy(again + k * 2, &v, 2);
            }
        }
        put32(own + 1720 + half, static_cast<std::uint32_t>(last - PS2_RAM));
        put32(own + 1724 + half, 0), put32(own + 1728 + half, 1), put32(own + 1732 + half, 0), put32(own + 1736 + half, 0), put32(own + 1740 + half, 0);
        if (c.budget >= 0) return false;
        if (preempt(c)) return true;
    }
}
