#pragma once

// The native deko3d renderer's interface to gpu.cpp (wgpu_deko.cpp): what the drawing needs is made, filled, recorded, handed to the GPU
// and shown with deko3d calls only. No instance, adapter, layout, pass, encoder or command buffer object exists on the way, and no callback:
// a call here is the deko3d work itself. The WebGPU-shaped functions in the same file stay for comparison only (PS2_DEKO_NATIVE=0); with the
// native renderer on, each of them that is still called names itself in the log ("[deko] old layer: ...").
// The pointer types' names come from webgpu.h; what is behind them is this renderer's own (WGPUBufferImpl and the others).

#include <webgpu/webgpu.h>

#include <cstdint>
#include <initializer_list>

namespace ps2::gs::gpu::deko::native {

// Off with PS2_DEKO_NATIVE=0, and for upstream's own experiments that speak WebGPU themselves (PS2_GPU_HW=1, PS2_GPU_BENCH, PS2_GPU_PROFILE).
bool on();

bool open(WGPUDevice &device, WGPUQueue &queue);

enum class Use {
    plain,   // the GPU's; the processor writes it through write()
    stream,  // written whole before every submission: two blocks in turn, written in place, so nothing is copied
    read,    // the GPU copies into it, the processor reads it
    probe    // the same, read without waiting (peek)
};
WGPUBuffer buffer(std::uint64_t size, Use use);
void drop(WGPUBuffer b);
void write(WGPUBuffer to, std::uint64_t offset, const void *data, std::uint64_t size);  // in order with the submissions
void stream_next(WGPUBuffer b);                                                         // on to the block the GPU has finished with
void stream(WGPUBuffer to, std::uint64_t offset, const void *data, std::uint64_t size);
const std::uint8_t *read(WGPUBuffer b);  // waits until the GPU is done
const std::uint8_t *peek(WGPUBuffer b);  // does not wait: only for a probe whose submission is over
void wait();

WGPUTextureView image(std::uint32_t width, std::uint32_t height, WGPUTextureFormat format, WGPUTextureUsage usage);

enum class Kind : std::uint8_t { storage, uniform, uniform_moving, image_written, image_read };  // moving: the draw's own record in it
struct Binding {
    std::uint32_t at;
    Kind kind;
    WGPUBuffer buffer;
    std::uint64_t size;  // 0: all of it
    WGPUTextureView view;
};
WGPUBindGroup bindings(std::initializer_list<Binding> list);
void drop(WGPUBindGroup g);

WGPUComputePipeline program(const char *name);
struct DrawProgram {
    const char *vertex, *fragment;
    bool depth = false, depth_write = false;
    WGPUCompareFunction compare = WGPUCompareFunction_Always;
    const WGPUBlendState *blend = nullptr;
    std::uint32_t channels = 15;  // R, G, B, A = 1, 2, 4, 8
};
WGPURenderPipeline program(const DrawProgram &p);
void drop(WGPUComputePipeline p);

// The console's display
WGPUSurface screen_open(void *window, std::uint32_t width, std::uint32_t height);  // nullptr: no swap chain could be made
bool screen_resize(WGPUSurface s, std::uint32_t width, std::uint32_t height);
bool screen_acquire(WGPUSurface s);  // waits for a free back buffer
void screen_present(WGPUSurface s);
void screen_overlay(WGPUSurface s, const std::uint32_t *rgba, std::uint32_t width, std::uint32_t height, std::uint32_t x, std::uint32_t y);

}

// A frame's work recorded straight into a deko3d command buffer: gpu.cpp walks its own list once and calls these. What the command buffer
// already holds (programs, buffers, images, blend, depth, masks, scissor) is not sent again. begin() to send() hold the renderer's lock.
namespace ps2::gs::gpu::deko::frame {

struct Box {
    int x0, y0, x1, y1;  // both corners inside
};

bool begin();  // false: no command memory (it said so)
// groups are bound in order; each moving buffer takes `offset`
void compute(WGPUComputePipeline pipeline, WGPUBindGroup const *groups, std::uint32_t count, std::uint32_t offset, std::uint32_t x, std::uint32_t y);
void targets(WGPUTextureView color, WGPUTextureView depth);  // the images the following draws go to
void draw(WGPURenderPipeline pipeline, WGPUBindGroup group, std::uint32_t offset, const Box &scissor, float blend, std::uint32_t vertices, std::uint32_t first);
void targets_done();                                         // what was drawn is there for whatever reads it next
void copy(WGPUBuffer from, std::uint64_t from_offset, WGPUBuffer to, std::uint64_t to_offset, std::uint32_t bytes);
// the picture onto the acquired back buffer: black, then the program over the given rectangle, then the panel
void screen(WGPUSurface s, WGPURenderPipeline pipeline, WGPUBindGroup group, float x, float y, float width, float height);
void send();  // closes the list and hands it to the GPU

}
