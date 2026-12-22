// The few NEON instructions the video code uses, spelled out one lane at a time after Arm's reference (what saturates, what is signed), so
// that the Switch's side of ipu.cpp, film.inl and idct.cpp can be run and compared on the PC. Only for tests: compile with -DPS2_NEON_SHIM.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
typedef std::uint8_t uint8x16_t __attribute__((vector_size(16)));
typedef std::uint8_t uint8x8_t __attribute__((vector_size(8)));
typedef std::uint16_t uint16x8_t __attribute__((vector_size(16)));
typedef std::uint16_t uint16x4_t __attribute__((vector_size(8)));
typedef std::int16_t int16x8_t __attribute__((vector_size(16)));
typedef std::int16_t int16x4_t __attribute__((vector_size(8)));
typedef std::uint32_t uint32x4_t __attribute__((vector_size(16)));
typedef std::int32_t int32x4_t __attribute__((vector_size(16)));
typedef std::int32_t int32x2_t __attribute__((vector_size(8)));
typedef std::int64_t int64x2_t __attribute__((vector_size(16)));
typedef double float64x2_t __attribute__((vector_size(16)));
struct uint8x16x2_t { uint8x16_t val[2]; };
struct uint8x16x4_t { uint8x16_t val[4]; };
#define SHIM static inline
template <typename V, typename F> SHIM V shim_each(int n, F f) { V v{}; for (int i = 0; i < n; ++i) v[i] = f(i); return v; }
template <typename V, typename T> SHIM V shim_load(const T *p) { V v; std::memcpy(&v, p, sizeof v); return v; }
SHIM uint8x16_t vld1q_u8(const std::uint8_t *p) { return shim_load<uint8x16_t>(p); }
SHIM uint8x8_t vld1_u8(const std::uint8_t *p) { return shim_load<uint8x8_t>(p); }
SHIM int32x4_t vld1q_s32(const int *p) { return shim_load<int32x4_t>(p); }
SHIM float64x2_t vld1q_f64(const double *p) { return shim_load<float64x2_t>(p); }
SHIM void vst1q_u8(std::uint8_t *p, uint8x16_t v) { std::memcpy(p, &v, 16); }
SHIM void vst1q_s16(std::int16_t *p, int16x8_t v) { std::memcpy(p, &v, 16); }
SHIM void vst1q_f64(double *p, float64x2_t v) { std::memcpy(p, &v, 16); }
SHIM void vst4q_u8(std::uint8_t *p, uint8x16x4_t v) { for (int i = 0; i < 16; ++i) for (int k = 0; k < 4; ++k) p[i * 4 + k] = v.val[k][i]; }
SHIM uint8x16_t vdupq_n_u8(std::uint8_t x) { return shim_each<uint8x16_t>(16, [&](int) { return x; }); }
SHIM uint8x8_t vdup_n_u8(std::uint8_t x) { return shim_each<uint8x8_t>(8, [&](int) { return x; }); }
SHIM int16x8_t vdupq_n_s16(std::int16_t x) { return shim_each<int16x8_t>(8, [&](int) { return x; }); }
SHIM float64x2_t vdupq_n_f64(double x) { return float64x2_t{x, x}; }
SHIM uint8x8_t vget_low_u8(uint8x16_t v) { return shim_each<uint8x8_t>(8, [&](int i) { return v[i]; }); }
SHIM uint8x8_t vget_high_u8(uint8x16_t v) { return shim_each<uint8x8_t>(8, [&](int i) { return v[i + 8]; }); }
SHIM uint8x16_t vcombine_u8(uint8x8_t a, uint8x8_t b) { return shim_each<uint8x16_t>(16, [&](int i) { return i < 8 ? a[i] : b[i - 8]; }); }
SHIM uint16x8_t vcombine_u16(uint16x4_t a, uint16x4_t b) { return shim_each<uint16x8_t>(8, [&](int i) { return i < 4 ? a[i] : b[i - 4]; }); }
SHIM int16x8_t vcombine_s16(int16x4_t a, int16x4_t b) { return shim_each<int16x8_t>(8, [&](int i) { return i < 4 ? a[i] : b[i - 4]; }); }
SHIM int32x4_t vcombine_s32(int32x2_t a, int32x2_t b) { return int32x4_t{a[0], a[1], b[0], b[1]}; }
SHIM uint16x8_t vsubl_u8(uint8x8_t a, uint8x8_t b) { return shim_each<uint16x8_t>(8, [&](int i) { return static_cast<std::uint16_t>(a[i] - b[i]); }); }
SHIM uint16x8_t vmull_u8(uint8x8_t a, uint8x8_t b) { return shim_each<uint16x8_t>(8, [&](int i) { return static_cast<std::uint16_t>(a[i] * b[i]); }); }
SHIM uint16x8_t vmovl_u8(uint8x8_t a) { return shim_each<uint16x8_t>(8, [&](int i) { return a[i]; }); }
SHIM uint16x4_t vmovn_u32(uint32x4_t a) { return shim_each<uint16x4_t>(4, [&](int i) { return static_cast<std::uint16_t>(a[i]); }); }
SHIM int16x4_t vmovn_s32(int32x4_t a) { return shim_each<int16x4_t>(4, [&](int i) { return static_cast<std::int16_t>(a[i]); }); }
SHIM int32x2_t vmovn_s64(int64x2_t a) { return int32x2_t{static_cast<std::int32_t>(a[0]), static_cast<std::int32_t>(a[1])}; }
SHIM int16x8_t vreinterpretq_s16_u16(uint16x8_t a) { return (int16x8_t)a; }
SHIM uint8x16_t vreinterpretq_u8_u16(uint16x8_t a) { return (uint8x16_t)a; }
SHIM int16x8_t vaddq_s16(int16x8_t a, int16x8_t b) { return (int16x8_t)((uint16x8_t)a + (uint16x8_t)b); }
SHIM int16x8_t vmulq_n_s16(int16x8_t a, std::int16_t b) { return shim_each<int16x8_t>(8, [&](int i) { return static_cast<std::int16_t>(static_cast<std::uint32_t>(a[i] * b)); }); }
SHIM int16x8_t vshlq_n_s16(int16x8_t a, int n) { return shim_each<int16x8_t>(8, [&](int i) { return static_cast<std::int16_t>(static_cast<std::uint32_t>(static_cast<std::int32_t>(a[i])) << n); }); }
SHIM uint16x8_t vshlq_n_u16(uint16x8_t a, int n) { return shim_each<uint16x8_t>(8, [&](int i) { return static_cast<std::uint16_t>(a[i] << n); }); }
SHIM uint8x8_t vshr_n_u8(uint8x8_t a, int n) { return shim_each<uint8x8_t>(8, [&](int i) { return static_cast<std::uint8_t>(a[i] >> n); }); }
SHIM int16x8_t vzip1q_s16(int16x8_t a, int16x8_t b) { return shim_each<int16x8_t>(8, [&](int i) { return i & 1 ? b[i / 2] : a[i / 2]; }); }
SHIM int16x8_t vzip2q_s16(int16x8_t a, int16x8_t b) { return shim_each<int16x8_t>(8, [&](int i) { return i & 1 ? b[4 + i / 2] : a[4 + i / 2]; }); }
SHIM uint8x16_t vqsubq_u8(uint8x16_t a, uint8x16_t b) { return shim_each<uint8x16_t>(16, [&](int i) { return static_cast<std::uint8_t>(a[i] > b[i] ? a[i] - b[i] : 0); }); }
SHIM uint16x8_t vsqaddq_u16(uint16x8_t a, int16x8_t b) { return shim_each<uint16x8_t>(8, [&](int i) { const int s = a[i] + b[i]; return static_cast<std::uint16_t>(s < 0 ? 0 : s > 65535 ? 65535 : s); }); }
SHIM uint8x8_t vqshrn_n_u16(uint16x8_t a, int n) { return shim_each<uint8x8_t>(8, [&](int i) { const int s = a[i] >> n; return static_cast<std::uint8_t>(s > 255 ? 255 : s); }); }
SHIM uint8x16_t vmaxq_u8(uint8x16_t a, uint8x16_t b) { return shim_each<uint8x16_t>(16, [&](int i) { return a[i] > b[i] ? a[i] : b[i]; }); }
SHIM uint8x16_t vcltq_u8(uint8x16_t a, uint8x16_t b) { return shim_each<uint8x16_t>(16, [&](int i) { return static_cast<std::uint8_t>(a[i] < b[i] ? 255 : 0); }); }
SHIM uint8x16_t vorrq_u8(uint8x16_t a, uint8x16_t b) { return a | b; }
SHIM uint16x8_t vorrq_u16(uint16x8_t a, uint16x8_t b) { return a | b; }
SHIM uint16x8_t vandq_u16(uint16x8_t a, uint16x8_t b) { return a & b; }
SHIM uint8x16_t vbicq_u8(uint8x16_t a, uint8x16_t b) { return a & ~b; }
SHIM uint8x16_t vbslq_u8(uint8x16_t pick, uint8x16_t a, uint8x16_t b) { return (pick & a) | (~pick & b); }
SHIM uint8x16_t vaddq_u8(uint8x16_t a, uint8x16_t b) { return a + b; }
SHIM uint8x16_t vrhaddq_u8(uint8x16_t a, uint8x16_t b) { return shim_each<uint8x16_t>(16, [&](int i) { return static_cast<std::uint8_t>((a[i] + b[i] + 1) >> 1); }); }
SHIM uint8x16_t vqtbl2q_u8(uint8x16x2_t t, uint8x16_t at) { return shim_each<uint8x16_t>(16, [&](int i) { return at[i] < 32 ? t.val[at[i] >> 4][at[i] & 15] : std::uint8_t{0}; }); }
SHIM uint32x4_t vtstq_s32(int32x4_t a, int32x4_t b) { return shim_each<uint32x4_t>(4, [&](int i) { return a[i] & b[i] ? ~0u : 0u; }); }
SHIM std::uint16_t vaddvq_u16(uint16x8_t a) { std::uint16_t s = 0; for (int i = 0; i < 8; ++i) s = static_cast<std::uint16_t>(s + a[i]); return s; }
SHIM float64x2_t vaddq_f64(float64x2_t a, float64x2_t b) { return a + b; }
SHIM float64x2_t vmulq_f64(float64x2_t a, float64x2_t b) { return a * b; }
SHIM float64x2_t vminq_f64(float64x2_t a, float64x2_t b) { return float64x2_t{std::fmin(a[0], b[0]), std::fmin(a[1], b[1])}; }
SHIM float64x2_t vmaxq_f64(float64x2_t a, float64x2_t b) { return float64x2_t{std::fmax(a[0], b[0]), std::fmax(a[1], b[1])}; }
SHIM float64x2_t vrndmq_f64(float64x2_t a) { return float64x2_t{std::floor(a[0]), std::floor(a[1])}; }
SHIM int64x2_t vcvtq_s64_f64(float64x2_t a) { return int64x2_t{static_cast<std::int64_t>(a[0]), static_cast<std::int64_t>(a[1])}; }
#undef SHIM
