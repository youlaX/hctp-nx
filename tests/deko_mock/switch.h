#pragma once
// PC stand-in for the few libnx calls of the deko3d layer (tests/deko_mock)
#include <chrono>
#include <cstdint>
typedef std::uint32_t u32;
typedef std::uint64_t u64;
struct NWindow { int none; };
inline u64 armGetSystemTick() { return static_cast<u64>(std::chrono::steady_clock::now().time_since_epoch().count()); }
inline u64 armTicksToNs(u64 t) { return t; }
inline NWindow *nwindowGetDefault() { static NWindow w; return &w; }
