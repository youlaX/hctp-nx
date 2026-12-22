#include "ps2/part.hpp"

#include "ps2/cpu.hpp"
#include "ps2/os.hpp"

#include <iterator>
#include <string>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef __SWITCH__
#include <pthread.h>
#endif

namespace ps2 { std::uint32_t g_skip_effects = 0, g_ee_native = 1; }  // the second: native_loops.hpp

namespace ps2 { extern Cpu g_cpu; }

// The entrances at half the pictures and full speed (scripts/intro_lock.py puts the calls into the game's code): PS2_INTRO_FPS=25 leaves
// the drawing out of every second step of the game while an entrance runs. PS2_INTRO_LOG=1 says every 100 steps which signals were seen
// and what the two halves of a step took.
namespace ps2 { std::uint64_t frames_run(); }
namespace ps2::hitch { double thread_cpu_ms(); }
namespace ps2::intro {
namespace {
using Clock = std::chrono::steady_clock;
constexpr unsigned kHold = 10;  // steps an entrance still counts as running after its last sign
bool g_on = false, g_log = false, g_left_out = false, g_locked = false;
bool g_next_held = false, g_held = false;  // the picture being drawn, and the one on the screen, was left out
unsigned g_since[3] = {kHold, kHold, kHold}, g_seen[3] = {}, g_steps = 0, g_out = 0;
Clock::time_point g_draw_from{}, g_step_from{};
double g_draw_ms = 0, g_all_ms = 0, g_cpu_ms = 0;
double cpu_ms() { return ps2::hitch::thread_cpu_ms(); }  // of this thread
std::uint64_t g_first_frame = 0;
std::vector<std::pair<std::uint32_t, double>> g_objects;  // PS2_INTRO_LOG: the Draw methods and their time
std::uint32_t g_object = 0;
Clock::time_point g_object_from{};
void note(std::uint32_t draw) {
    const auto now = Clock::now();
    if (g_object) {
        auto it = std::find_if(g_objects.begin(), g_objects.end(), [](const auto &o) { return o.first == g_object; });
        if (it == g_objects.end()) it = g_objects.insert(it, {g_object, 0.0});
        it->second += std::chrono::duration<double, std::milli>(now - g_object_from).count();
    }
    g_object = draw;
    g_object_from = now;
}
void setup() {
    static bool done = false;
    if (done) return;
    done = true;
    const char *fps = std::getenv("PS2_INTRO_FPS"), *log = std::getenv("PS2_INTRO_LOG");
    g_on = fps && std::atoi(fps) > 0 && std::atoi(fps) < 50;
    g_log = log && *log == '1';
    if (g_on) std::fprintf(stderr, "[intro] entrances draw every second picture (PS2_INTRO_FPS=0 draws them all)\n");
}
}  // namespace

void seen(unsigned what) {
    g_since[what] = 0;
    ++g_seen[what];
}

void step() {
    setup();
    const bool running = g_since[0] < kHold;
    for (unsigned &n : g_since) n += n < kHold;
    if (g_on && running != g_locked) {
        g_locked = running;
        std::fprintf(stderr, "[intro] entrance %s at frame %llu\n", running ? "starts" : "ends", static_cast<unsigned long long>(ps2::frames_run()));
    }
    g_left_out = g_on && running && !g_left_out;
    // the effects objects (GmDrawType1, 2) run every step, a white flash in them moves on inside its Draw; only their particles are left out
    static const std::uint32_t always = ps2::g_skip_effects, extra = std::getenv("PS2_INTRO_EFFECTS") ? static_cast<std::uint32_t>(std::atoi(std::getenv("PS2_INTRO_EFFECTS"))) : 8u;
    ps2::g_skip_effects = always | (g_left_out ? extra : 0u);
    if (g_log) {
        const auto now = Clock::now();
        if (g_step_from != Clock::time_point{}) g_all_ms += std::chrono::duration<double, std::milli>(now - g_step_from).count();
        g_step_from = g_draw_from = now;
        g_out += g_left_out;
        if (++g_steps == 100) {
            const std::uint64_t f = ps2::frames_run();
            std::fprintf(stderr, "[intro] frames %llu-%llu: 100 steps, seen %u %u %u, %u without drawing; per step %.2f ms (%.2f ms of processor time), of it drawing %.2f ms\n",
                         static_cast<unsigned long long>(g_first_frame), static_cast<unsigned long long>(f), g_seen[0], g_seen[1], g_seen[2], g_out, g_all_ms / 100, (cpu_ms() - g_cpu_ms) / 100, g_draw_ms / 100);
            std::sort(g_objects.begin(), g_objects.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
            std::string line;
            char one[40];
            for (std::size_t i = 0; i < g_objects.size() && i < 14; ++i) line += (std::snprintf(one, sizeof one, " %06X %.3f", g_objects[i].first, g_objects[i].second / 100), one);
            std::fprintf(stderr, "[intro]   objects, ms a step:%s\n", line.c_str());
            g_objects.clear();
            g_first_frame = f;
            g_cpu_ms = cpu_ms();
            g_steps = g_out = 0;
            g_draw_ms = g_all_ms = 0;
            for (unsigned &n : g_seen) n = 0;
        }
    }
}

// `draw` is the Draw method of the object whose turn it is (SLES_520.36). These only make packets for the picture. What moves on inside its
// Draw is not among them: CFadeControl (the fades took twice as long), the effects objects (a white flash), and the flash and the film screens to be safe.
bool leave_out(std::uint32_t draw) {
    if (g_log) note(draw);
    if (!g_left_out) return false;
    // PS2_INTRO_KEEP=<addresses, 6 digits, commas>: Draw methods that run in every step all the same (to find one that moves something on)
    static const std::string keep = std::getenv("PS2_INTRO_KEEP") ? std::getenv("PS2_INTRO_KEEP") : "";
    if (!keep.empty()) {
        char name[8];
        std::snprintf(name, sizeof name, "%06X", draw);
        if (keep.find(name) != std::string::npos) return false;
    }
    switch (draw) {
    case 0x001BB7E0u: case 0x001C4EC0u:  // CChar
    case 0x001BA210u:                    // CCharDrawShadow
    case 0x00222C60u: case 0x002238C0u:  // CStage
    case 0x002238F0u: case 0x00223930u:  // CStageLv0, CStageTrans
    case 0x0021D380u: case 0x0021D410u:  // CRope, CRing
    case 0x0022EB10u:                    // AnimeObj
    case 0x00222F30u: case 0x00223910u:  // CStageShadow
    case 0x00215710u: case 0x00216A20u:  // C3DAudience
    case 0x00230770u: case 0x00230C50u:  // CTitan
        return true;
    default:
        return false;
    }
}

void drawn() {
    if (g_log) note(0);
    if (g_log) g_draw_ms += std::chrono::duration<double, std::milli>(Clock::now() - g_draw_from).count();
}

// Synch puts the picture of the step before on the screen and starts the drawing of this step's
void swapped() {
    g_held = g_next_held;
    g_next_held = g_left_out;
}
bool picture_held() { return g_held; }
}  // namespace ps2::intro

namespace ps2::part {

namespace {

void sample() {
    static const char *const kNames[kParts] = {"game code", "events", "IOP and sound", "hardware registers", "VIF", "GIF", "DMA", "IPU", "idle",
                                               "waiting for the window", "waiting for the sound"};
    std::uint64_t seen[kParts] = {}, total = 0;
    std::unordered_map<std::uint32_t, std::uint32_t> pcs;
    int print_n = 0;
    auto since = std::chrono::steady_clock::now();
    for (;;) {
        std::this_thread::sleep_for(std::chrono::microseconds(250));
        const std::uint8_t now = g_now.load(std::memory_order_relaxed);
        if (now < kParts) ++seen[now];
        if (now == 0) ++pcs[g_cpu.pc & ~0xFFu];
        ++total;
        if (std::chrono::steady_clock::now() - since < std::chrono::seconds(2)) continue;
        char line[512];
        int n = std::snprintf(line, sizeof line, "[parts] emulation thread:");
        for (int i = 0; i < kParts && n > 0 && n < static_cast<int>(sizeof line); ++i)
            if (seen[i]) n += std::snprintf(line + n, sizeof line - n, " %s %.0f%%", kNames[i], 100.0 * static_cast<double>(seen[i]) / static_cast<double>(total));
        std::fprintf(stderr, "%s\n", line);
        if ((++print_n & 1) == 0 && !pcs.empty()) {
            std::vector<std::pair<std::uint32_t, std::uint32_t>> top(pcs.begin(), pcs.end());
            std::sort(top.begin(), top.end(), [](auto a, auto b) { return a.second > b.second; });
            char pline[512];
            int pn = std::snprintf(pline, sizeof pline, "[hot-pc]");
            for (std::size_t i = 0; i < top.size() && i < 10 && pn > 0 && pn < static_cast<int>(sizeof pline); ++i)
                pn += std::snprintf(pline + pn, sizeof pline - pn, " %08X:%.1f%%", top[i].first, 100.0 * static_cast<double>(top[i].second) / static_cast<double>(seen[0] ? seen[0] : 1));
            std::fprintf(stderr, "%s\n", pline);
            pcs.clear();
        }
        for (std::uint64_t &s : seen) s = 0;
        total = 0;
        since = std::chrono::steady_clock::now();
    }
}

// PS2_SKIP_EFFECTS=crowd,flares,...: drawing functions of the game that return at once (scripts/optional_effects.py puts the tests into
// the game's code and has the list)
void skip_effects(const std::string &list) {
    static const char *const names[] = {"crowd", "flares", "flashes", "particles", "stageshadow", "titantron", "blur", "shadows", "halfcrowd"};
    for (unsigned i = 0; i < std::size(names); ++i)
        if (("," + list + ",").find("," + std::string(names[i]) + ",") != std::string::npos) ps2::g_skip_effects |= 1u << i;
    if (ps2::g_skip_effects) std::fprintf(stderr, "[effects] left out: %s\n", list.c_str());
}

}  // namespace

void start() {
    g_marking = true;
    skip_effects(os::env("PS2_SKIP_EFFECTS"));
    ps2::g_ee_native = os::env("PS2_EE_NATIVE") != "0";
    if (os::env("PS2_PARTS") != "1" || g_on) return;
    std::fprintf(stderr, "[parts] sampling the emulation thread every 250 us\n");
#ifdef __SWITCH__
    // a thread of our own making with a stack of known size (libnx's default is 128 KiB)
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 256u << 10);
    pthread_t thread;
    const bool started = pthread_create(&thread, &attr, [](void *) -> void * {
        sample();
        return nullptr;
    }, nullptr) == 0;
    pthread_attr_destroy(&attr);
    if (!started) {
        std::fprintf(stderr, "[parts] cannot start the sampling thread\n");
        return;
    }
    pthread_detach(thread);
#else
    std::thread(sample).detach();
#endif
    g_on = true;
}

}  // namespace ps2::part
