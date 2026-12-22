// Switch only: the CPU, GPU and memory clocks while the game runs (PS2_CPU_MHZ, PS2_GPU_MHZ, PS2_MEM_MHZ in launch.txt).
//
// The same way OpenTrickyNX and flatout2-sw do it: Horizon's clock services (clkrst from 8.0.0 on, pcv before), the nearest rate the
// console offers at or below the one asked for, a thread that puts the clock back when the system resets it (docking, the home menu),
// and the old clocks back when the game ends. The GPU's default is 460.8 MHz, the highest rate Nintendo itself uses in the hand. When a
// clock manager (sys-clk, Horizon OC) runs, its profile decides about CPU and memory, unless PS2_CLOCK_FORCE=1; the GPU is still raised to
// that official rate when it is lower (Horizon OC left it at 307 MHz for the first seconds of build 8's log), never above it and never down.
#ifdef __SWITCH__

#include "switch_clock.hpp"

#include <ps2/system.hpp>
#include <switch.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr double kOfficialGpuMhz = 460.8;

struct Clock {
    const char *setting, *name;
    PcvModule module;
    PcvModuleId id;
    std::uint32_t cap_hz;  // the most this code asks for, whatever the setting says
    double default_mhz;
    ClkrstSession session{};
    bool open = false;
    std::uint32_t old_hz = 0, set_hz = 0;
    bool raised = false;
};

Clock g_clocks[3] = {
    {"PS2_CPU_MHZ", "CPU", PcvModule_CpuBus, PcvModuleId_CpuBus, 1785000000u, 1785},
    {"PS2_GPU_MHZ", "GPU", PcvModule_GPU, PcvModuleId_GPU, 921600000u, kOfficialGpuMhz},
    {"PS2_MEM_MHZ", "memory", PcvModule_EMC, PcvModuleId_EMC, 1600000000u, 1600},
};
int g_service = -1;  // 1 clkrst, 0 pcv, -1 none
std::atomic<bool> g_stop{false};
Thread g_keeper;
bool g_keeper_up = false;
std::atomic<bool> g_boosted{false};  // the loading boost is on: it holds the GPU at its lowest rate

Result get_rate(Clock &c, std::uint32_t *hz) { return g_service ? clkrstGetClockRate(&c.session, hz) : pcvGetClockRate(c.module, hz); }
Result set_rate(Clock &c, std::uint32_t hz) { return g_service ? clkrstSetClockRate(&c.session, hz) : pcvSetClockRate(c.module, hz); }

// the highest rate the console lists that is not above the one wanted
std::uint32_t nearest(Clock &c, std::uint32_t want) {
    std::uint32_t rates[64], best = 0;
    s32 count = 0;
    PcvClockRatesListType type;
    const Result rc = g_service ? clkrstGetPossibleClockRates(&c.session, rates, 64, &type, &count) : pcvGetPossibleClockRates(c.module, rates, 64, &type, &count);
    if (R_FAILED(rc) || count <= 0 || type != PcvClockRatesListType_Discrete) return want;
    for (s32 i = 0; i < count; ++i)
        if (rates[i] <= want && rates[i] > best) best = rates[i];
    return best ? best : want;
}

// another process serves this name: registering it fails with "already registered"
bool service_running(const char *name) {
    Handle h;
    const Result rc = smRegisterService(&h, smEncodeName(name), false, 1);
    if (R_SUCCEEDED(rc)) {
        smUnregisterService(smEncodeName(name));
        svcCloseHandle(h);
        return false;
    }
    return rc == MAKERESULT(21, 4);
}

void keep(void *) {
    std::uint32_t told[3] = {};
    while (!g_stop.load()) {
        svcSleepThread(1000000000ll);
        for (int i = 0; i < 3; ++i) {  // every change of rate goes into the log, so that a speed in it can be judged
            std::uint32_t hz = 0;
            if (R_FAILED(get_rate(g_clocks[i], &hz)) || hz / 1000000u == told[i]) continue;
            told[i] = hz / 1000000u;
            std::fprintf(stderr, "[clock] now %s %u MHz (frame %llu)\n", g_clocks[i].name, told[i], static_cast<unsigned long long>(ps2::frames_run()));
        }
        if (g_stop.load() || appletGetFocusState() != AppletFocusState_InFocus) continue;
        for (Clock &c : g_clocks) {
            std::uint32_t hz = 0;
            // a higher rate is someone else's (docked, or a clock manager): theirs while it lasts
            if (!c.set_hz || R_FAILED(get_rate(c, &hz)) || hz >= c.set_hz || (g_boosted.load() && c.id == PcvModuleId_GPU)) continue;
            set_rate(c, c.set_hz);
            c.raised = true;
            static int told_back = 0;
            if (told_back++ < 40) std::fprintf(stderr, "[clock] %s was at %u MHz, back to %u MHz\n", c.name, hz / 1000000u, c.set_hz / 1000000u);
        }
    }
}

}  // namespace

namespace { void set_boost(bool on); }

void switch_clock_start() {
    std::uint32_t want[3];
    bool any = false;
    for (int i = 0; i < 3; ++i) {
        const char *e = std::getenv(g_clocks[i].setting);
        const double mhz = e && *e ? std::atof(e) : g_clocks[i].default_mhz;
        want[i] = mhz > 0 ? static_cast<std::uint32_t>(mhz * 1e6 + 1000.0) : 0;  // 460.8 must not come out a hertz short of the console's rate
        if (want[i] > g_clocks[i].cap_hz) want[i] = g_clocks[i].cap_hz;
        any |= want[i] != 0;
    }
    if (!any) {
        std::fprintf(stderr, "[clock] PS2_*_MHZ=0: the system's clocks\n");
        return;
    }
    const char *force = std::getenv("PS2_CLOCK_FORCE");
    const char *manager = service_running("hoc:clk") ? "Horizon OC" : service_running("sys:clk") ? "sys-clk" : nullptr;
    if (manager && !(force && force[0] == '1')) {
        std::fprintf(stderr, "[clock] %s is running: its profile sets CPU and memory (PS2_CLOCK_FORCE=1 overrides)\n", manager);
        want[0] = want[2] = 0;  // these are only written to the log
        want[1] = std::min(want[1], static_cast<std::uint32_t>(kOfficialGpuMhz * 1e6 + 1000.0));
    }
    if (hosversionAtLeast(8, 0, 0) && R_SUCCEEDED(clkrstInitialize())) g_service = 1;
    else if (R_SUCCEEDED(pcvInitialize())) g_service = 0;
    else {
        std::fprintf(stderr, "[clock] neither clkrst nor pcv is available: clocks unchanged\n");
        return;
    }
    for (int i = 0; i < 3; ++i) {
        Clock &c = g_clocks[i];
        if (g_service) {
            if (const Result rc = clkrstOpenSession(&c.session, c.id, 3); R_FAILED(rc)) {
                std::fprintf(stderr, "[clock] %s: no clkrst session (0x%X)\n", c.name, rc);
                continue;
            }
            c.open = true;
        }
        get_rate(c, &c.old_hz);
        if (!want[i]) {
            std::fprintf(stderr, "[clock] %s at %u MHz, left to the system\n", c.name, c.old_hz / 1000000u);
            continue;
        }
        const std::uint32_t hz = nearest(c, want[i]);
        if (c.old_hz >= hz) {
            c.set_hz = hz;  // the keeper raises it again should it fall later
            std::fprintf(stderr, "[clock] %s already at %u MHz (asked for %u)\n", c.name, c.old_hz / 1000000u, want[i] / 1000000u);
            continue;
        }
        const Result rc = set_rate(c, hz);
        std::uint32_t now = 0;
        get_rate(c, &now);
        c.set_hz = hz, c.raised = R_SUCCEEDED(rc);
        std::fprintf(stderr, "[clock] %s %u -> %u MHz (asked for %u)%s\n", c.name, c.old_hz / 1000000u, now / 1000000u, want[i] / 1000000u,
                     R_FAILED(rc) ? ": refused" : "");
    }
    std::atexit(switch_clock_restore);
    if (const char *b = std::getenv("PS2_LOAD_BOOST"); b && b[0] == '1') set_boost(true);  // until the game's first frame
    // a high priority: at the lowest, the busy emulation threads on its core would starve it
    if (R_SUCCEEDED(threadCreate(&g_keeper, keep, nullptr, nullptr, 0x4000, 0x2C, -2)) && R_SUCCEEDED(threadStart(&g_keeper))) g_keeper_up = true;
}

namespace {
void set_boost(bool on) {
    if (on == g_boosted) return;
    const Result rc = appletSetCpuBoostMode(on ? ApmCpuBoostMode_FastLoad : ApmCpuBoostMode_Normal);
    g_boosted = on && R_SUCCEEDED(rc);
    static int told = 0;
    if (told++ < 40) std::fprintf(stderr, "[clock] loading boost %s%s (frame %llu)\n", on ? "on" : "off", R_FAILED(rc) ? ": refused" : "", static_cast<unsigned long long>(ps2::frames_run()));
    // the boost also puts the GPU at its lowest rate, and the end of it at the system's: back to the one launch.txt asks for
    Clock &gpu = g_clocks[1];
    std::uint32_t hz = 0;
    if (!g_boosted && g_service >= 0 && gpu.set_hz && R_SUCCEEDED(get_rate(gpu, &hz)) && hz < gpu.set_hz) set_rate(gpu, gpu.set_hz), gpu.raised = true;
}
}  // namespace

void switch_clock_load_boost() {
    static const bool on = std::getenv("PS2_LOAD_BOOST") && std::getenv("PS2_LOAD_BOOST")[0] == '1';
    if (!on) return;
    constexpr int kWindow = 25;
    static int frames = 0, quiet = 0, hold = 0;
    static std::uint64_t movie = 0, shapes = 0, start = 0;
    static double before = 0;
    if (!start) {
        start = armGetSystemTick();
        set_boost(false);  // the program is up (switch_clock_start turned it on)
        return;
    }
    if (++frames < kWindow) return;
    const std::uint64_t now = armGetSystemTick(), m = ps2::movie_commands(), s = ps2::primitives_drawn();
    const double fps = kWindow * 1e9 / static_cast<double>(armTicksToNs(now - start));
    // Only for loading. The boost puts the GPU at 76 MHz: a film's pictures then take it 25 ms each (39 of 50 frames a second, build 6), and
    // the wrestlers' entrances, which play films too, slowed down with it.
    const bool plays = m != movie, simple = s - shapes < 400u * kWindow;
    if (hold) --hold;
    if (plays || !simple) quiet = 0, set_boost(false);
    else if (!g_boosted) {
        if (fps < 40.0 && !hold) before = fps, quiet = 0, set_boost(true);
    } else if (++quiet == 2 && fps < before + 2.0) set_boost(false), hold = 20;  // no faster: it was not the CPU that was slow
    else if (quiet >= 4 && fps >= 40.0) set_boost(false);
    frames = 0, start = now, movie = m, shapes = s;
}

void switch_clock_restore() {
    if (g_boosted) set_boost(false);
    if (g_service < 0) return;
    g_stop.store(true);
    if (g_keeper_up) {
        threadWaitForExit(&g_keeper);
        threadClose(&g_keeper);
        g_keeper_up = false;
    }
    for (Clock &c : g_clocks) {
        std::uint32_t hz = 0;  // only what was raised here, and nobody has changed since
        if (c.raised && c.old_hz && c.old_hz < c.set_hz && R_SUCCEEDED(get_rate(c, &hz)) && hz == c.set_hz) set_rate(c, c.old_hz);
        if (c.open) clkrstCloseSession(&c.session);
        c.open = false;
        c.set_hz = 0;
    }
    if (g_service) clkrstExit();
    else pcvExit();
    g_service = -1;
}

extern "C" {
void __libnx_init_time(void);
void __libnx_init_cwd(void);
void __attribute__((weak)) __nx_win_init(void);
void __attribute__((weak)) userAppInit(void);
extern u32 __nx_applet_type;

void __appInit(void) {
    Result rc = smInitialize();
    if (R_FAILED(rc)) diagAbortWithResult(MAKERESULT(Module_Libnx, LibnxError_InitFail_SM));

    if (!hosversionGet()) {
        rc = setsysInitialize();
        if (R_SUCCEEDED(rc)) {
            SetSysFirmwareVersion fw;
            rc = setsysGetFirmwareVersion(&fw);
            if (R_SUCCEEDED(rc))
                hosversionSet(MAKEHOSVERSION(fw.major, fw.minor, fw.micro));
            setsysExit();
        }
    }

    rc = appletInitialize();
    if (R_FAILED(rc)) diagAbortWithResult(MAKERESULT(Module_Libnx, LibnxError_InitFail_AM));

    if (__nx_applet_type != AppletType_None) {
        rc = hidInitialize();
        if (R_FAILED(rc)) diagAbortWithResult(MAKERESULT(Module_Libnx, LibnxError_InitFail_HID));
    }

    if (R_SUCCEEDED(timeInitialize())) {
        __libnx_init_time();
    }

    rc = fsInitialize();
    if (R_FAILED(rc)) diagAbortWithResult(MAKERESULT(Module_Libnx, LibnxError_InitFail_FS));

    fsdevMountSdmc();
    __libnx_init_cwd();

    if (&__nx_win_init) __nx_win_init();
    if (&userAppInit) userAppInit();
}
}

#endif
