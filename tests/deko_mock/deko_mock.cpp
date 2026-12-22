// A stand-in for libdeko3d on the PC: it draws nothing, but keeps the state a command buffer holds and writes, for every submitted list, a
// fingerprint of the complete state at each draw, dispatch, copy and barrier. The renderer's two ways of recording a frame
// (PS2_DEKO_NATIVE=1 and 0) must give the same fingerprints: scripts/deko_mock.sh builds and compares them.
// A buffer's address counts as its block's size and the place in it, an image as the n-th image made, so that the two ways may lay their
// memory out differently. The copies are carried out, and what the draws' records and the frame's data (storage buffer 3, as long as
// mock_frame_data says) hold is fingerprinted when a list is handed over, and again when its fence is waited for: a block changed or
// freed while the GPU may still read it is reported ("[mock] RACE").
// DEKO_MOCK_OUT=<file>: one line a list, and one ("M") a submission; DEKO_MOCK_LIST=<n>: every event of list n in full on stderr.
#include <deko3d.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {
std::uint64_t mix(std::uint64_t h, const void *p, std::size_t n) {
    const auto *b = static_cast<const unsigned char *>(p);
    for (; n >= 8; n -= 8, b += 8) { std::uint64_t v; std::memcpy(&v, b, 8); h = (h ^ v) * 0x9E3779B97F4A7C15ull; h ^= h >> 29; }
    for (; n; --n) h = (h ^ *b++) * 0x100000001B3ull;
    return h;
}
template <typename T> std::uint64_t of(const T &v) { return mix(0xCBF29CE484222325ull, &v, sizeof v); }
struct State {  // zero: not set in this list
    std::uint64_t shader[3], raster, multisample, color, write, depth, blend[8], constant, scissor, viewport, targets, attributes, vertex_buffers;
    std::uint64_t uniform[3][16], storage[3][16], texture[3][32], image[3][8];
};
struct Counts { std::uint64_t calls, draws, dispatches, barriers, copies; } g_total{};
std::FILE *out() { static std::FILE *f = std::getenv("DEKO_MOCK_OUT") ? std::fopen(std::getenv("DEKO_MOCK_OUT"), "w") : nullptr; return f; }
long wanted() { static long n = std::getenv("DEKO_MOCK_LIST") ? std::atol(std::getenv("DEKO_MOCK_LIST")) : -1; return n; }
long g_list = 0;
int stage(DkStage s) { return s == DkStage_Vertex ? 0 : s == DkStage_Fragment ? 1 : s == DkStage_Compute ? 2 : (std::abort(), 0); }
}

namespace dk::detail {
struct MemBlock { void *cpu; DkGpuAddr gpu; std::uint32_t size; std::uint32_t image; };  // image: 1 for the first image block, 0 for a buffer
}
namespace {
struct Range { DkGpuAddr at; std::uint32_t bytes; };
struct Copy { DkGpuAddr from, to; std::uint32_t bytes; };
std::map<DkGpuAddr, DkMemBlock> g_blocks;
DkMemBlock block_of(DkGpuAddr a) {
    auto it = g_blocks.upper_bound(a);
    if (it == g_blocks.begin()) { std::fprintf(stderr, "[mock] no memory at %llx\n", static_cast<unsigned long long>(a)); std::abort(); }
    --it;
    if (a >= it->first + it->second->size) { std::fprintf(stderr, "[mock] no memory at %llx\n", static_cast<unsigned long long>(a)); std::abort(); }
    return it->second;
}
char *bytes_at(DkGpuAddr a) { DkMemBlock b = block_of(a); return static_cast<char *>(b->cpu) + (a - b->gpu); }
std::uint64_t place(DkGpuAddr a) {
    DkMemBlock b = block_of(a);
    return (b->image ? 0xAAull << 56 | std::uint64_t{b->image} << 32 : std::uint64_t{b->size} << 32) | (a - b->gpu);
}
std::uint32_t g_data_bytes = 0, g_data_block = 0, g_params_block = 0;
struct List {
    std::vector<Range> records, data;  // in the order of first use
    std::vector<Copy> copies;
    std::vector<std::uint64_t> calls;
    bool invalidated = false, invalidate_first = false, copied = false, visible = true;
};
std::vector<List> g_lists(1);
struct Running { std::vector<Range> reads; std::uint64_t hash = 0; bool on = false; } g_running;
long g_races = 0;
std::uint64_t contents(const std::vector<Range> &v) { std::uint64_t h = 5; for (const Range &r : v) h = mix(h, bytes_at(r.at), std::min<std::uint64_t>(r.bytes, block_of(r.at)->size - (r.at - block_of(r.at)->gpu))); return h; }
void finish_running(const char *when) {
    if (!g_running.on) return;
    g_running.on = false;
    if (contents(g_running.reads) != g_running.hash && ++g_races < 20) std::fprintf(stderr, "[mock] RACE: memory of submission %ld changed before the GPU was done (%s)\n", g_list, when);
}
void use(std::vector<Range> &v, Range r) { for (const Range &o : v) if (o.at == r.at && o.bytes == r.bytes) return; v.push_back(r); }
}
namespace dk::detail {
struct CmdBuf {
    State s{};
    std::uint64_t hash = 0;
    std::uint32_t events = 0, calls = 0;
    bool blending = true, stale = false;  // stale: a dispatch wrote memory the shaders may still hold old pieces of
    void read() { if (stale && ++g_races < 20) std::fprintf(stderr, "[mock] STALE: shaders read after a dispatch without DkInvalidateFlags_Shader\n"); stale = false; }
    List list;
    void event(const char *what, std::uint64_t h) {
        ++events;
        hash = mix(hash, &h, 8);
        if (g_list != wanted()) return;
        std::fprintf(stderr, "[mock] %u %s %016llx", events, what, static_cast<unsigned long long>(h));
        const auto *w = reinterpret_cast<const std::uint64_t *>(&s);
        if (what[0] == 'd') for (std::size_t i = 0; i < sizeof s / 8; ++i) if (w[i]) std::fprintf(stderr, " %zu:%04llx", i, static_cast<unsigned long long>(w[i] & 0xFFFF));
        std::fputc('\n', stderr);
    }
};
}

extern "C" {
DkDevice dkDeviceCreate(DkDeviceMaker const *) { return reinterpret_cast<DkDevice>(1); }
void dkDeviceDestroy(DkDevice) {}
DkMemBlock dkMemBlockCreate(DkMemBlockMaker const *m) {
    static DkGpuAddr next = 0x400000000ull;
    static std::uint32_t images = 0;
    auto *b = new dk::detail::MemBlock{_aligned_malloc(m->size, 4096), next, m->size, m->flags & DkMemBlockFlags_Image ? ++images : 0u};
    g_blocks[next] = b;
    std::memset(b->cpu, 0, m->size);
    next += (m->size + 0x1FFFFull) & ~0xFFFFull;
    return b;
}
void dkMemBlockDestroy(DkMemBlock b) {
    if (g_running.on) for (const Range &r : g_running.reads) if (r.at >= b->gpu && r.at < b->gpu + b->size) { if (++g_races < 20) std::fprintf(stderr, "[mock] RACE: a block of %u bytes freed while the GPU may read it\n", b->size); g_running.on = false; break; }
    g_blocks.erase(b->gpu);
    _aligned_free(b->cpu);
    delete b;
}
void *dkMemBlockGetCpuAddr(DkMemBlock b) { return b->cpu; }
DkGpuAddr dkMemBlockGetGpuAddr(DkMemBlock b) { return b->gpu; }
DkResult dkFenceWait(DkFence *, int64_t) { finish_running("fence"); return DkResult_Success; }
void mock_frame_data(std::uint32_t data_bytes, std::uint64_t data_block, std::uint64_t params_block) {  // from gpu.cpp, before each list
    const auto round = [](std::uint64_t n) { return static_cast<std::uint32_t>((n + 4095) & ~4095ull); };
    g_data_bytes = data_bytes, g_data_block = round(data_block), g_params_block = round(params_block);
}
DkQueue dkQueueCreate(DkQueueMaker const *) { return reinterpret_cast<DkQueue>(1); }
void dkQueueDestroy(DkQueue) {}
void dkQueueFlush(DkQueue) {}
bool dkQueueIsInErrorState(DkQueue) { return false; }
int dkQueueAcquireImage(DkQueue, DkSwapchain) { static int n = 0; return n++ % 3; }
void dkQueuePresentImage(DkQueue, DkSwapchain, int) {}
DkSwapchain dkSwapchainCreate(DkSwapchainMaker const *) { return reinterpret_cast<DkSwapchain>(1); }
void dkSwapchainDestroy(DkSwapchain) {}
void dkImageLayoutInitialize(DkImageLayout *o, DkImageLayoutMaker const *m) { std::memset(o, 0, sizeof *o); std::memcpy(o, m->dimensions, sizeof m->dimensions); }
uint64_t dkImageLayoutGetSize(DkImageLayout const *o) { std::uint32_t d[2]; std::memcpy(d, o, 8); return std::uint64_t{d[0]} * d[1] * 4u; }
void dkImageInitialize(DkImage *o, DkImageLayout const *, DkMemBlock mem, uint32_t offset) { std::memset(o, 0, sizeof *o); const DkGpuAddr at = mem->gpu + offset; std::memcpy(o, &at, 8); }
void dkImageDescriptorInitialize(DkImageDescriptor *o, DkImageView const *, bool, bool) { std::memset(o, 0, sizeof *o); }
void dkSamplerDescriptorInitialize(DkSamplerDescriptor *o, DkSampler const *) { std::memset(o, 0, sizeof *o); }
void dkShaderInitialize(DkShader *o, DkShaderMaker const *m) { std::memset(o, 0, sizeof *o); const std::uint64_t h = mix(mix(9, m->control, 256), static_cast<const char *>(m->codeMem->cpu) + m->codeOffset, 256); std::memcpy(o, &h, 8); }
bool dkShaderIsValid(DkShader const *) { return true; }

DkCmdBuf dkCmdBufCreate(DkCmdBufMaker const *) { return new dk::detail::CmdBuf; }
void dkCmdBufDestroy(DkCmdBuf c) { delete c; }
void dkCmdBufAddMemory(DkCmdBuf, DkMemBlock, uint32_t, uint32_t) {}
static void restart(DkCmdBuf c) { c->s = {}; c->hash = 0; c->events = c->calls = 0; c->list = {}; c->stale = false; }
void dkCmdBufClear(DkCmdBuf c) { restart(c); }
DkCmdList dkCmdBufFinishList(DkCmdBuf c) {
    if (out()) std::fprintf(out(), "%ld %u %016llx %u\n", g_list, c->events, static_cast<unsigned long long>(c->hash), c->calls), std::fflush(out());
    ++g_list;
    g_lists.push_back(std::move(c->list));
    if (g_lists.size() > 4096) g_lists[g_lists.size() - 4096] = {};
    const DkCmdList l = g_lists.size() - 1;
    restart(c);
    return l;
}
void dkQueueSubmitCommands(DkQueue, DkCmdList l) {
    if (g_running.on) std::fprintf(stderr, "[mock] RACE: a submission while one runs\n"), ++g_races, finish_running("submit");
    const List m = g_lists[l];
    if (m.calls.empty()) return;
    if (m.copied && !m.visible) std::fprintf(stderr, "[mock] RACE: copies without a barrier after them\n"), ++g_races;
    if (!m.invalidate_first) { static int said = 0; if (said++ < 5) std::fprintf(stderr, "[mock] submission %ld starts without dropping the GPU's old lines\n", g_list); }
    std::uint64_t moved = 3;
    std::vector<Range> reads;
    for (const Copy &c : m.copies) {
        reads.push_back({c.from, c.bytes});
        std::memcpy(bytes_at(c.to), bytes_at(c.from), c.bytes);
        const std::uint32_t to = block_of(c.to)->size;
        if (to == g_data_block || to == g_params_block) continue;  // the frame's own data: judged by what the list reads
        const std::uint64_t v[2] = {place(c.to), c.bytes};
        moved = mix(mix(moved, v, 16), bytes_at(c.to), c.bytes);
    }
    std::uint64_t seen = 1;
    std::size_t records = 0;
    for (const std::uint64_t k : m.calls) {
        const List &f = g_lists[k];
        records += f.records.size();
        seen = mix(seen, "", 1) ^ contents(f.records) ^ contents(f.data) * 3;
        reads.insert(reads.end(), f.records.begin(), f.records.end());
        reads.insert(reads.end(), f.data.begin(), f.data.end());
    }
    if (out()) std::fprintf(out(), "M %zu %016llx %016llx\n", records, static_cast<unsigned long long>(moved), static_cast<unsigned long long>(seen));
    g_running.reads = std::move(reads);
    g_running.hash = contents(g_running.reads);
    g_running.on = true;
}
void dkCmdBufCallList(DkCmdBuf c, DkCmdList l) { ++c->calls; c->list.calls.push_back(l); c->event("list", 1); }
void dkCmdBufSignalFence(DkCmdBuf c, DkFence *, bool f) { ++c->calls; c->event("fence", f); }
void dkCmdBufReportCounter(DkCmdBuf c, DkCounter, DkGpuAddr) { ++c->calls; }
void dkCmdBufBarrier(DkCmdBuf c, DkBarrier m, uint32_t f) {
    ++c->calls;
    if (!c->events && m == DkBarrier_Full && f & DkInvalidateFlags_L2Cache && f & DkInvalidateFlags_Shader) c->list.invalidate_first = true;
    if (m == DkBarrier_Full && f & DkInvalidateFlags_L2Cache) c->list.visible = true;
    if (m >= DkBarrier_Primitives && f & DkInvalidateFlags_Shader) c->stale = false;
    c->event("barrier", static_cast<std::uint64_t>(m) << 32 | f);
}
void dkCmdBufBindShaders(DkCmdBuf c, uint32_t mask, DkShader const *const s[], uint32_t n) {
    ++c->calls;
    if (mask == DkStageFlag_Compute) { if (n != 1) std::abort(); c->s.shader[2] = of(*s[0]); return; }
    if (mask != (DkStageFlag_Vertex | DkStageFlag_Fragment) || n != 2) std::abort();
    c->s.shader[0] = of(*s[0]); c->s.shader[1] = of(*s[1]);
}
void dkCmdBufBindUniformBuffers(DkCmdBuf c, DkStage g, uint32_t i, DkBufExtents const b[], uint32_t n) { ++c->calls; for (uint32_t k = 0; k < n; ++k) use(c->list.records, {b[k].addr, b[k].size}); for (uint32_t k = 0; k < n; ++k) { const std::uint64_t v[2] = {place(b[k].addr), b[k].size}; c->s.uniform[stage(g)][i + k] = of(v); } }
void dkCmdBufBindStorageBuffers(DkCmdBuf c, DkStage g, uint32_t i, DkBufExtents const b[], uint32_t n) { ++c->calls; for (uint32_t k = 0; k < n; ++k) if (i + k == 3) use(c->list.data, {b[k].addr, g_data_bytes}); for (uint32_t k = 0; k < n; ++k) { const std::uint64_t v[2] = {place(b[k].addr), b[k].size}; c->s.storage[stage(g)][i + k] = of(v); } }
void dkCmdBufBindTextures(DkCmdBuf c, DkStage g, uint32_t i, DkResHandle const h[], uint32_t n) { ++c->calls; for (uint32_t k = 0; k < n; ++k) c->s.texture[stage(g)][i + k] = 1ull + h[k]; }
void dkCmdBufBindImages(DkCmdBuf c, DkStage g, uint32_t i, DkResHandle const h[], uint32_t n) { ++c->calls; for (uint32_t k = 0; k < n; ++k) c->s.image[stage(g)][i + k] = 1ull + h[k]; }
void dkCmdBufBindImageDescriptorSet(DkCmdBuf c, DkGpuAddr a, uint32_t n) { ++c->calls; c->event("images", place(a) + n); }
void dkCmdBufBindSamplerDescriptorSet(DkCmdBuf c, DkGpuAddr a, uint32_t n) { ++c->calls; c->event("samplers", place(a) + n); }
void dkCmdBufBindRenderTargets(DkCmdBuf c, DkImageView const *const t[], uint32_t n, DkImageView const *d) {
    ++c->calls;
    std::uint64_t h = 7 + n;
    const auto add = [&](DkImageView const *v) { if (v) { std::uint64_t at; std::memcpy(&at, v->pImage, 8); at = place(at); h = mix(h, &at, 8); const std::uint32_t f = v->format; h = mix(h, &f, 4); } else h = h * 31 + 1; };
    for (uint32_t k = 0; k < n; ++k) add(t[k]);
    add(d);
    c->s.targets = h;
}
void dkCmdBufBindRasterizerState(DkCmdBuf c, DkRasterizerState const *s) { ++c->calls; std::uint32_t w; std::memcpy(&w, s, 4); c->s.raster = of(w & 0xFFFFu); }
void dkCmdBufBindMultisampleState(DkCmdBuf c, DkMultisampleState const *s) { ++c->calls; c->s.multisample = of(*s); }
void dkCmdBufBindColorState(DkCmdBuf c, DkColorState const *s) { ++c->calls; c->s.color = of(*s); c->blending = s->blendEnableMask != 0; }
void dkCmdBufBindColorWriteState(DkCmdBuf c, DkColorWriteState const *s) { ++c->calls; c->s.write = of(*s); }
void dkCmdBufBindDepthStencilState(DkCmdBuf c, DkDepthStencilState const *s) { ++c->calls; std::uint32_t w[2]; std::memcpy(w, s, 8); w[0] &= 0xF7u; c->s.depth = of(w); }
void dkCmdBufReplayCmds(DkCmdBuf c, const uint32_t *w, uint32_t n) {
    ++c->calls;
    for (uint32_t k = 0; k + 7 <= n; k += 7) { const std::uint32_t at = (w[k] & 0x1FFFu) - 0x781u; if (at % 8 || at / 8 > 7) std::abort(); c->s.blend[at / 8] = mix(3, w + k, 28); }
}
// The real ones clear the command buffer and leave it without memory: only for a buffer of its own, which the renderer does not have.
void dkCmdBufBeginCaptureCmds(DkCmdBuf, uint32_t *, uint32_t) { std::fprintf(stderr, "[mock] capture in a frame's command buffer\n"); std::abort(); }
uint32_t dkCmdBufEndCaptureCmds(DkCmdBuf) { std::abort(); }
void dkCmdBufBindBlendStates(DkCmdBuf c, uint32_t first, DkBlendState const s[], uint32_t n) {
    const auto factor = [](unsigned f) { return (f & 0x1Fu) | (f & 0x20u ? 0xC000u : 0u); };
    for (uint32_t k = 0; k < n; ++k) {
        const std::uint32_t w[7] = {0x20060000u | (0x781u + (first + k) * 8u), static_cast<std::uint32_t>(s[k].colorBlendOp), factor(s[k].srcColorBlendFactor), factor(s[k].dstColorBlendFactor),
                                    static_cast<std::uint32_t>(s[k].alphaBlendOp), factor(s[k].srcAlphaBlendFactor), factor(s[k].dstColorBlendFactor)};  // the library's slip
        dkCmdBufReplayCmds(c, w, 7);
    }
}
void dkCmdBufBindVtxAttribState(DkCmdBuf c, DkVtxAttribState const *, uint32_t n) { ++c->calls; c->s.attributes = 1 + n; }
void dkCmdBufBindVtxBufferState(DkCmdBuf c, DkVtxBufferState const *, uint32_t n) { ++c->calls; c->s.vertex_buffers = 1 + n; }
void dkCmdBufSetViewports(DkCmdBuf c, uint32_t, DkViewport const v[], uint32_t) { ++c->calls; c->s.viewport = of(v[0]); }
void dkCmdBufSetScissors(DkCmdBuf c, uint32_t, DkScissor const v[], uint32_t) { ++c->calls; c->s.scissor = of(v[0]); }
void dkCmdBufSetBlendConst(DkCmdBuf c, float r, float g, float b, float a) { ++c->calls; const float v[4] = {r, g, b, a}; c->s.constant = of(v); }
void dkCmdBufClearColor(DkCmdBuf c, uint32_t t, uint32_t m, const void *v) { ++c->calls; c->event("clear", mix(t * 16 + m, v, 16) ^ c->s.targets); }
void dkCmdBufClearDepthStencil(DkCmdBuf c, bool d, float v, uint8_t, uint8_t) { ++c->calls; c->event("clear depth", of(v) + d); }
// a draw sees the vertex and fragment stages, a dispatch the compute stage; the rest of the state must not matter to it
void dkCmdBufDraw(DkCmdBuf c, DkPrimitive p, uint32_t v, uint32_t i, uint32_t fv, uint32_t fi) {
    ++c->calls;
    c->read();
    State s = c->s;
    s.shader[2] = 0;
    if (!c->blending) s.constant = 0;  // nothing reads it
    std::memset(s.uniform[2], 0, sizeof s.uniform[2]); std::memset(s.storage[2], 0, sizeof s.storage[2]); std::memset(s.texture[2], 0, sizeof s.texture[2]); std::memset(s.image[2], 0, sizeof s.image[2]);
    const std::uint32_t n[5] = {static_cast<std::uint32_t>(p), v, i, fv, fi};
    c->event("draw", mix(of(s), n, sizeof n));
}
void dkCmdBufDispatchCompute(DkCmdBuf c, uint32_t x, uint32_t y, uint32_t z) {
    ++c->calls;
    c->read();
    c->stale = true;
    std::uint64_t h = mix(c->s.shader[2], c->s.uniform[2], sizeof c->s.uniform[2]);
    h = mix(mix(mix(h, c->s.storage[2], sizeof c->s.storage[2]), c->s.texture[2], sizeof c->s.texture[2]), c->s.image[2], sizeof c->s.image[2]);
    const std::uint32_t n[3] = {x, y, z};
    c->event("dispatch", mix(h, n, sizeof n));
}
void dkCmdBufCopyBuffer(DkCmdBuf c, DkGpuAddr a, DkGpuAddr b, uint32_t n) { ++c->calls; c->list.copies.push_back({a, b, n}); c->list.copied = true; c->list.visible = false; const std::uint64_t v[3] = {place(a), place(b), n}; c->event("copy", of(v)); }
void dkCmdBufCopyBufferToImage(DkCmdBuf c, DkCopyBuf const *, DkImageView const *, DkImageRect const *r, uint32_t) { ++c->calls; c->event("to image", of(*r)); }
void dkCmdBufCopyImageToBuffer(DkCmdBuf c, DkImageView const *, DkImageRect const *r, DkCopyBuf const *, uint32_t) { ++c->calls; c->event("from image", of(*r)); }
}
