// Part of ipu.cpp (and of tests/film_convert.cpp): needs g_th0 and g_th1, the alpha thresholds of SETTH.

// The colour conversion of one 16 x 16 macroblock (4:2:0 in, RGB32 or RGB16 out), written straight to the output. The formulas are the
// plain ones; the chroma terms are worked out once per chroma sample instead of once per pixel, and the output is a template choice.
template <bool Rgb16>
void convert_block(const std::uint8_t *raw, std::uint8_t *dst) {
    const int th0 = g_th0, th1 = g_th1;
    for (int y = 0; y < 16; ++y) {
        const std::uint8_t *luma = raw + y * 16, *cb_row = raw + 256 + (y / 2) * 8, *cr_row = raw + 320 + (y / 2) * 8;
        for (int x = 0; x < 16; x += 2) {
            const int cb = cb_row[x / 2] - 128, cr = cr_row[x / 2] - 128;
            const int add_r = 204 * cr + 64, add_g = -50 * cb - 104 * cr + 64, add_b = 258 * cb + 64;
            for (int k = 0; k < 2; ++k) {
                const int lum = 149 * std::max(0, luma[x + k] - 16);
                const int r = std::clamp((lum + add_r) >> 7, 0, 255);
                const int g = std::clamp((lum + add_g) >> 7, 0, 255);
                const int b = std::clamp((lum + add_b) >> 7, 0, 255);
                int a = 0x80;
                if (r < th0 && g < th0 && b < th0) a = 0;
                else if (r < th1 && g < th1 && b < th1) a = 0x40;
                if constexpr (Rgb16) {
                    const std::uint16_t p = static_cast<std::uint16_t>((r >> 3) | ((g >> 3) << 5) | ((b >> 3) << 10) | (a & 0x80 ? 0x8000 : 0));
                    std::memcpy(dst, &p, 2);
                    dst += 2;
                } else {
                    dst[0] = static_cast<std::uint8_t>(r);
                    dst[1] = static_cast<std::uint8_t>(g);
                    dst[2] = static_cast<std::uint8_t>(b);
                    dst[3] = static_cast<std::uint8_t>(a);
                    dst += 4;
                }
            }
        }
    }
}

#if defined(__AVX2__)
// The same conversion eight pixels at a time (integer arithmetic only, so the same values in every pixel, checked against the plain
// version above on random macroblocks and thresholds). One row of 16 pixels is two vectors; the chroma terms are shared by two pixels.
template <bool Rgb16>
void convert_block_avx2(const std::uint8_t *raw, std::uint8_t *dst) {
    const __m256i th0 = _mm256_set1_epi32(g_th0), th1 = _mm256_set1_epi32(g_th1);
    const __m256i zero = _mm256_setzero_si256(), c255 = _mm256_set1_epi32(255), c128 = _mm256_set1_epi32(128);
    const __m256i first_four = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3), last_four = _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7);
    const __m256i a_full = _mm256_set1_epi32(0x80), a_half = _mm256_set1_epi32(0x40);
    for (int y = 0; y < 16; ++y) {
        const std::uint8_t *luma = raw + y * 16;
        const __m256i cb8 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(raw + 256 + (y / 2) * 8))), c128);
        const __m256i cr8 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(raw + 320 + (y / 2) * 8))), c128);
        __m256i out[2];
        for (int half = 0; half < 2; ++half) {
            const __m256i pick = half ? last_four : first_four;
            const __m256i cb = _mm256_permutevar8x32_epi32(cb8, pick), cr = _mm256_permutevar8x32_epi32(cr8, pick);
            const __m256i sixty4 = _mm256_set1_epi32(64);
            const __m256i add_r = _mm256_add_epi32(_mm256_mullo_epi32(cr, _mm256_set1_epi32(204)), sixty4);
            const __m256i add_g = _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(cb, _mm256_set1_epi32(-50)), _mm256_mullo_epi32(cr, _mm256_set1_epi32(-104))), sixty4);
            const __m256i add_b = _mm256_add_epi32(_mm256_mullo_epi32(cb, _mm256_set1_epi32(258)), sixty4);
            const __m256i y8 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(luma + half * 8)));
            const __m256i lum = _mm256_mullo_epi32(_mm256_max_epi32(_mm256_sub_epi32(y8, _mm256_set1_epi32(16)), zero), _mm256_set1_epi32(149));
            const __m256i r = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(lum, add_r), 7), zero), c255);
            const __m256i g = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(lum, add_g), 7), zero), c255);
            const __m256i b = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(lum, add_b), 7), zero), c255);
            const __m256i below0 = _mm256_and_si256(_mm256_and_si256(_mm256_cmpgt_epi32(th0, r), _mm256_cmpgt_epi32(th0, g)), _mm256_cmpgt_epi32(th0, b));
            const __m256i below1 = _mm256_and_si256(_mm256_and_si256(_mm256_cmpgt_epi32(th1, r), _mm256_cmpgt_epi32(th1, g)), _mm256_cmpgt_epi32(th1, b));
            const __m256i a = _mm256_andnot_si256(below0, _mm256_blendv_epi8(a_full, a_half, below1));
            if constexpr (Rgb16) {
                const __m256i p = _mm256_or_si256(
                    _mm256_or_si256(_mm256_srli_epi32(r, 3), _mm256_slli_epi32(_mm256_srli_epi32(g, 3), 5)),
                    _mm256_or_si256(_mm256_slli_epi32(_mm256_srli_epi32(b, 3), 10), _mm256_slli_epi32(_mm256_and_si256(a, a_full), 8)));
                out[half] = p;
            } else {
                out[half] = _mm256_or_si256(_mm256_or_si256(r, _mm256_slli_epi32(g, 8)), _mm256_or_si256(_mm256_slli_epi32(b, 16), _mm256_slli_epi32(a, 24)));
            }
        }
        if constexpr (Rgb16) {
            const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(out[0], out[1]), 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst), packed);
            dst += 32;
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst), out[0]);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 32), out[1]);
            dst += 64;
        }
    }
}
#endif

#if defined(__aarch64__) || defined(PS2_NEON_SHIM)
// The same conversion sixteen pixels at a time on NEON, in 16 bits (PS2_IPU_CHECK=1 compares each block with convert_block; on the PC
// tests/film_convert.cpp does, with every pair of luma and chroma). A pixel is (149 * light + tint) >> 7, held to 0..255. 149 * light is at
// most 35611 and fits 16 bits without a sign; the tint is added with vsqaddq_u16, which stops at 0 and at 65535, and what stops there would
// have become 0 or 255 anyway. Blue's tint, 258 * cb + 64, is too large for one step: 2 * cb + 64 first, then 256 * cb (where the first
// step stops at 0 cb is below -32, so the sum is below 0 too).
template <bool Rgb16>
void convert_block_neon(const std::uint8_t *raw, std::uint8_t *dst) {
    const unsigned t0 = g_th0, t1 = g_th1;
    const uint8x16_t th0 = vdupq_n_u8(static_cast<std::uint8_t>(t0 > 255 ? 255 : t0)), th1 = vdupq_n_u8(static_cast<std::uint8_t>(t1 > 255 ? 255 : t1));
    const uint8x16_t all0 = vdupq_n_u8(t0 > 255 ? 0xFF : 0), all1 = vdupq_n_u8(t1 > 255 ? 0xFF : 0);
    const uint8x16_t a_full = vdupq_n_u8(0x80), a_half = vdupq_n_u8(0x40), c16 = vdupq_n_u8(16);
    const uint8x8_t c149 = vdup_n_u8(149), c128 = vdup_n_u8(128);
    for (int row = 0; row < 8; ++row) {
        const int16x8_t cb = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(raw + 256 + row * 8), c128)), cr = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(raw + 320 + row * 8), c128));
        const int16x8_t c64 = vdupq_n_s16(64);
        const int16x8_t red = vaddq_s16(vmulq_n_s16(cr, 204), c64), green = vaddq_s16(vaddq_s16(vmulq_n_s16(cb, -50), vmulq_n_s16(cr, -104)), c64);
        const int16x8_t blue = vaddq_s16(vshlq_n_s16(cb, 1), c64), blue2 = vshlq_n_s16(cb, 8);
        const int16x8_t r0 = vzip1q_s16(red, red), r1 = vzip2q_s16(red, red), g0 = vzip1q_s16(green, green), g1 = vzip2q_s16(green, green);
        const int16x8_t b0 = vzip1q_s16(blue, blue), b1 = vzip2q_s16(blue, blue), b20 = vzip1q_s16(blue2, blue2), b21 = vzip2q_s16(blue2, blue2);
        for (int line = 0; line < 2; ++line) {
            const uint8x16_t light = vqsubq_u8(vld1q_u8(raw + (row * 2 + line) * 16), c16);
            const uint16x8_t l0 = vmull_u8(vget_low_u8(light), c149), l1 = vmull_u8(vget_high_u8(light), c149);
            const uint8x16_t r = vcombine_u8(vqshrn_n_u16(vsqaddq_u16(l0, r0), 7), vqshrn_n_u16(vsqaddq_u16(l1, r1), 7));
            const uint8x16_t g = vcombine_u8(vqshrn_n_u16(vsqaddq_u16(l0, g0), 7), vqshrn_n_u16(vsqaddq_u16(l1, g1), 7));
            const uint8x16_t b = vcombine_u8(vqshrn_n_u16(vsqaddq_u16(vsqaddq_u16(l0, b0), b20), 7), vqshrn_n_u16(vsqaddq_u16(vsqaddq_u16(l1, b1), b21), 7));
            const uint8x16_t top = vmaxq_u8(vmaxq_u8(r, g), b);
            const uint8x16_t below0 = vorrq_u8(vcltq_u8(top, th0), all0), below1 = vorrq_u8(vcltq_u8(top, th1), all1);
            const uint8x16_t a = vbicq_u8(vbslq_u8(below1, a_half, a_full), below0);
            if constexpr (Rgb16) {
                const auto pack = [](uint8x8_t r, uint8x8_t g, uint8x8_t b, uint8x8_t a) {
                    const uint16x8_t rg = vorrq_u16(vmovl_u8(vshr_n_u8(r, 3)), vshlq_n_u16(vmovl_u8(vshr_n_u8(g, 3)), 5));
                    return vorrq_u16(rg, vorrq_u16(vshlq_n_u16(vmovl_u8(vshr_n_u8(b, 3)), 10), vshlq_n_u16(vmovl_u8(vshr_n_u8(a, 7)), 15)));
                };
                vst1q_u8(dst, vreinterpretq_u8_u16(pack(vget_low_u8(r), vget_low_u8(g), vget_low_u8(b), vget_low_u8(a))));
                vst1q_u8(dst + 16, vreinterpretq_u8_u16(pack(vget_high_u8(r), vget_high_u8(g), vget_high_u8(b), vget_high_u8(a))));
                dst += 32;
            } else {
                vst4q_u8(dst, (uint8x16x4_t{{r, g, b, a}}));
                dst += 64;
            }
        }
    }
}
#endif

void convert_to(const std::uint8_t *raw, bool rgb16, std::uint8_t *dst) {
#if defined(__AVX2__) && !defined(PS2_NEON_SHIM)
    if (rgb16) convert_block_avx2<true>(raw, dst);
    else convert_block_avx2<false>(raw, dst);
#elif defined(__aarch64__) || defined(PS2_NEON_SHIM)
    if (rgb16) convert_block_neon<true>(raw, dst);
    else convert_block_neon<false>(raw, dst);
    static const bool check = std::getenv("PS2_IPU_CHECK") != nullptr;
    if (check) {
        static unsigned long calls = 0, bad = 0;
        std::uint8_t ref[1024];
        if (rgb16) convert_block<true>(raw, ref);
        else convert_block<false>(raw, ref);
        ++calls;
        if (std::memcmp(ref, dst, rgb16 ? 512 : 1024) && ++bad <= 5) std::fprintf(stderr, "[ipu check] convert differs (call %lu, rgb16 %d)\n", calls, rgb16 ? 1 : 0);
        if ((calls & 0xFFFFF) == 0) std::fprintf(stderr, "[ipu check] convert: %lu calls, %lu differ\n", calls, bad);
    }
#else
    if (rgb16) convert_block<true>(raw, dst);
    else convert_block<false>(raw, dst);
#endif
}
