// The part of the WebGPU C API (webgpu.h, wgpu.h) that runtime/src/gs/gpu/gpu.cpp uses, written on Vulkan, so the graphics chip's
// drawing program runs where wgpu-native does not: on the Nintendo Switch, through Mesa's NVK driver (docs: README, "Vulkan renderer").
// gpu.cpp stays as it is on the PC; only the API under it changes.
//
// What it covers: compute pipelines, storage and uniform buffers (with dynamic offsets), buffer writes and copies, mapping buffers for
// reading, waiting for the queue, and for the hardware path (PS2_GS_HW, hw.wgsl) 2D textures (storage, sampled, colour and depth
// attachments, all kept in the GENERAL layout), render pipelines with dual-source blending, and render passes through Vulkan 1.3's
// dynamic rendering. What it does not: surfaces and timestamp queries; gpu.cpp does without them (the picture is read back and shown by
// the window code; no timing).
//
// WGSL is not compiled here. The shaders were turned into SPIR-V by naga when they last changed (scripts/wgsl_spirv.py) and are built
// into the program; a WGSL text is matched to its SPIR-V by a hash of the text, and a pipeline's override constants pick the variant.
//
// WebGPU's ordering rules, kept the Vulkan way:
//   - queue writes happen before the command buffers submitted after them: they are copies from a staging ring, recorded into a command
//     buffer of their own that goes first in the next submission;
//   - every dispatch and copy sees the results of the ones before it: a memory barrier follows each of them, and each command buffer
//     starts with one against the work submitted earlier;
//   - a map completes once the GPU has finished everything submitted before the map was asked for (a timeline semaphore counts the
//     submissions), and its callback runs in wgpuDevicePoll / wgpuInstanceProcessEvents;
//   - buffers start out zero, and a released object is destroyed only once the GPU is past the submissions that may use it.

#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>

#ifndef __SWITCH__
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>
#ifdef __SWITCH__
#include <vulkan/vulkan_vi.h>
extern "C" void *nwindowGetDefault();  // libnx: the display. Declared here so this file needs no libnx header.
#endif

#include <algorithm>
#include <chrono>
#include <map>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#ifdef __SWITCH__
#include <pthread.h>
#endif

#ifdef _WIN32
extern "C" void *__stdcall LoadLibraryA(const char *name);
extern "C" void *__stdcall GetProcAddress(void *module, const char *name);
#elif !defined(__SWITCH__)
#include <dlfcn.h>
#endif

#include "spirv.hpp"

// PS2_VK_PRESENT=1: show the picture by drawing into a swap chain image on the display and presenting it, instead of reading it back
// and handing it to SDL. Off by default: the SDL path is the one that has been running on the console.
static bool vi_present() {
    static const bool on = [] {
        const char *v = std::getenv("PS2_VK_PRESENT");
        return v && v[0] == '1';
    }();
    return on;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Vulkan entry points. NVK on the Switch is linked in and exports them all; elsewhere they come from the system's loader.
#define PS2_VK_GLOBAL(X) X(vkCreateInstance) X(vkEnumerateInstanceVersion)
#define PS2_VK_INSTANCE(X)                                                                                                              \
    X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) X(vkGetPhysicalDeviceQueueFamilyProperties)       \
    X(vkGetPhysicalDeviceMemoryProperties) X(vkGetPhysicalDeviceFeatures) X(vkCreateDevice) X(vkGetDeviceProcAddr)     \
    X(vkGetPhysicalDeviceFeatures2)                                                                                                   \
    X(vkEnumerateDeviceExtensionProperties) X(vkGetPhysicalDeviceSurfaceCapabilitiesKHR) X(vkGetPhysicalDeviceSurfaceFormatsKHR)          \
    X(vkGetPhysicalDeviceSurfacePresentModesKHR) X(vkDestroySurfaceKHR)
#define PS2_VK_DEVICE(X)                                                                                                                \
    X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkQueueSubmit) X(vkDeviceWaitIdle) X(vkCreateBuffer) X(vkDestroyBuffer)                    \
    X(vkGetBufferMemoryRequirements) X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkMapMemory)                          \
    X(vkInvalidateMappedMemoryRanges) X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkAllocateCommandBuffers)                        \
    X(vkResetCommandBuffer) X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkCmdPipelineBarrier) X(vkCmdCopyBuffer) X(vkCmdFillBuffer) \
    X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) X(vkCmdDispatch) X(vkCreateSemaphore) X(vkDestroySemaphore)                         \
    X(vkGetSemaphoreCounterValue) X(vkWaitSemaphores) X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout)                    \
    X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) X(vkAllocateDescriptorSets) X(vkFreeDescriptorSets)  \
    X(vkUpdateDescriptorSets) X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreateComputePipelines) X(vkDestroyPipeline)                        \
    X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkCmdResetQueryPool) X(vkCmdWriteTimestamp) X(vkGetQueryPoolResults)            \
    X(vkCreateImage) X(vkDestroyImage) X(vkGetImageMemoryRequirements) X(vkBindImageMemory) X(vkCreateImageView) X(vkDestroyImageView) \
    X(vkCreateGraphicsPipelines) X(vkCmdBeginRendering) X(vkCmdEndRendering) X(vkCmdSetViewport) X(vkCmdSetScissor)                   \
    X(vkCmdSetBlendConstants) X(vkCmdDraw) X(vkCreateSwapchainKHR) X(vkDestroySwapchainKHR) X(vkGetSwapchainImagesKHR)                \
    X(vkAcquireNextImageKHR) X(vkQueuePresentKHR)

#ifndef __SWITCH__
#define PS2_VK_POINTER(name) static PFN_##name name = nullptr;
PS2_VK_GLOBAL(PS2_VK_POINTER)
PS2_VK_INSTANCE(PS2_VK_POINTER)
PS2_VK_DEVICE(PS2_VK_POINTER)
static PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
#endif

namespace {

std::recursive_mutex g_lock;  // gpu.cpp calls from one thread; this keeps the shim safe if that ever changes

void log_vk(const char *what, VkResult r) { std::fprintf(stderr, "[vulkan] %s failed: %d\n", what, static_cast<int>(r)); }

bool load_global() {
#ifdef __SWITCH__
    return true;
#else
    if (vkGetInstanceProcAddr) return true;
#ifdef _WIN32
    void *lib = LoadLibraryA("vulkan-1.dll");
    if (!lib) return false;
    vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(lib, "vkGetInstanceProcAddr"));
#else
    void *lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return false;
    vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr"));
#endif
    if (!vkGetInstanceProcAddr) return false;
#define PS2_VK_LOAD_GLOBAL(name) name = reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(nullptr, #name));
    PS2_VK_GLOBAL(PS2_VK_LOAD_GLOBAL)
    return vkCreateInstance != nullptr;
#endif
}

void load_instance([[maybe_unused]] VkInstance instance) {
#ifndef __SWITCH__
#define PS2_VK_LOAD_INSTANCE(name) name = reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(instance, #name));
    PS2_VK_INSTANCE(PS2_VK_LOAD_INSTANCE)
#endif
}

void load_device([[maybe_unused]] VkDevice device) {
#ifndef __SWITCH__
#define PS2_VK_LOAD_DEVICE(name) name = reinterpret_cast<PFN_##name>(vkGetDeviceProcAddr(device, #name));
    PS2_VK_DEVICE(PS2_VK_LOAD_DEVICE)
#endif
}

WGPUStringView text(const char *s) { return WGPUStringView{s, s ? std::strlen(s) : 0}; }

std::string str(WGPUStringView v) {
    if (!v.data) return {};
    return v.length == WGPU_STRLEN ? std::string(v.data) : std::string(v.data, v.length);
}

// FNV-1a over the WGSL text without carriage returns, so a CRLF checkout of gs.wgsl matches the hash made from an LF one
std::uint64_t wgsl_hash(WGPUStringView code) {
    const std::string s = str(code);
    std::uint64_t h = 1469598103934665603ull;
    for (const char c : s) {
        if (c == '\r') continue;
        h ^= static_cast<unsigned char>(c);
        h *= 1099511628211ull;
    }
    return h;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------------------
// Objects

struct WGPUInstanceImpl {
    VkInstance instance = VK_NULL_HANDLE;
    std::uint32_t api = VK_API_VERSION_1_2;
};

struct WGPUAdapterImpl {
    WGPUInstance instance = nullptr;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    std::uint32_t family = 0;
    bool dynamic_rendering = false, dual_source = false;
};

struct Staging {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    std::uint8_t *map = nullptr;
    VkDeviceSize size = 0, used = 0;
    std::uint64_t free_after = 0;  // the submission that last read from it
};

struct MapRequest {
    WGPUBuffer buffer;
    std::uint64_t serial;
    WGPUBufferMapCallbackInfo info;
};

struct WorkDone {
    std::uint64_t serial;
    WGPUQueueWorkDoneCallbackInfo info;
};

struct WGPUDeviceImpl {
    WGPUAdapter adapter = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkSemaphore timeline = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memory{};
    std::uint64_t submitted = 0, completed = 0;
    std::vector<std::pair<VkCommandBuffer, std::uint64_t>> spare;  // command buffers and the submission they were last part of
    VkCommandBuffer uploads = VK_NULL_HANDLE;                     // queue writes waiting for the next submission
    std::vector<Staging> staging;
    std::size_t staging_current = SIZE_MAX;  // the block writes are appended to
    std::deque<MapRequest> maps;
    std::deque<WorkDone> work_done;
    std::deque<std::pair<std::uint64_t, std::function<void()>>> graveyard;  // destroyed once the GPU is past the submission
    std::vector<VkDescriptorPool> pools;
    WGPUUncapturedErrorCallbackInfo errors{};
    WGPUQueue queue_object = nullptr;
    std::uint64_t max_in_flight = 8;  // submissions the CPU may be ahead of the GPU (PS2_VK_IN_FLIGHT)
    // PS2_VK_PRESENT=1: the swap chain's image is acquired with present_wait and the submission that draws into it signals
    // present_signal, which the present then waits on (a binary semaphore per picture, the same queue, no CPU wait).
    VkSemaphore present_wait = VK_NULL_HANDLE, present_signal = VK_NULL_HANDLE;
    bool present_pending = false, present_signalled = false;  // a blit was recorded / a submit signalled it, for the present to wait on
    // PS2_VK_PROFILE=1: GPU time of every dispatch from timestamps, summed by program and written to the log every 2 seconds
    struct Timed {
        VkCommandBuffer cmd;
        std::uint64_t serial;
        std::uint32_t first, count;
        std::vector<const char *> names;
    };
    VkQueryPool queries = VK_NULL_HANDLE;
    std::uint32_t query_next = 0;
    double tick_ns = 1.0;
    std::vector<Timed> recording, timed;  // being recorded or submitted, waiting for the GPU
    std::map<std::string, std::pair<double, std::uint64_t>> spent;  // program -> ns, dispatches
    std::uint64_t profile_submits = 0, most_in_flight = 0, waits = 0;
    double waited_ms = 0;
    std::chrono::steady_clock::time_point profile_start = std::chrono::steady_clock::now();
    // PS2_VK_STATS=1: the driver's statistics of every compiled program (registers, spills, instructions) in the log, and its machine code
    // in vk_<program>.txt next to the program, through VK_KHR_pipeline_executable_properties
    PFN_vkGetPipelineExecutablePropertiesKHR executables = nullptr;
    PFN_vkGetPipelineExecutableStatisticsKHR statistics = nullptr;
    PFN_vkGetPipelineExecutableInternalRepresentationsKHR representations = nullptr;
};

struct WGPUQueueImpl {
    WGPUDevice device = nullptr;
};

struct WGPUBufferImpl {
    WGPUDevice device = nullptr;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    std::uint8_t *map = nullptr;  // MapRead buffers: host memory, mapped for good
    bool coherent = true, mapped = false;
    std::uint64_t size = 0;
};

struct WGPUBindGroupLayoutImpl {
    WGPUDevice device = nullptr;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    std::vector<VkDescriptorType> types;  // by binding
};



struct WGPUPipelineLayoutImpl {
    WGPUDevice device = nullptr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
};

struct WGPUBindGroupImpl {
    WGPUDevice device = nullptr;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
};

struct WGPUShaderModuleImpl {
    std::uint64_t hash = 0;
};

struct WGPUComputePipelineImpl {
    WGPUDevice device = nullptr;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::string name;
};

struct WGPUCommandEncoderImpl {
    WGPUDevice device = nullptr;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
};

struct WGPUCommandBufferImpl {
    WGPUDevice device = nullptr;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
};

struct WGPUTextureImpl {
    WGPUDevice device = nullptr;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    std::uint32_t width = 0, height = 0;
    bool depth = false;
    bool borrowed = false;  // a swap chain image: the surface owns it, releasing this wrapper must not destroy it
};

struct WGPUTextureViewImpl {
    WGPUDevice device = nullptr;
    WGPUTexture texture = nullptr;
    VkImageView view = VK_NULL_HANDLE;
};

struct WGPURenderPipelineImpl {
    WGPUDevice device = nullptr;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
};

struct WGPURenderPassEncoderImpl {
    struct Binding {
        std::uint32_t index;
        WGPUBindGroup group;
        std::vector<std::uint32_t> offsets;
    };
    WGPUCommandEncoder encoder = nullptr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::vector<Binding> pending;  // bound before the first pipeline: made once its layout is known
    VkImage swapchain_image = VK_NULL_HANDLE;  // PS2_VK_PRESENT=1: this pass draws into the swap chain image, which goes back to PRESENT_SRC
};

struct WGPUComputePassEncoderImpl {
    WGPUCommandEncoder encoder = nullptr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    const char *name = "";
};

namespace {

void report(WGPUDevice d, const std::string &message) {
    std::fprintf(stderr, "[vulkan] %s\n", message.c_str());
    if (d && d->errors.callback) d->errors.callback(&d, WGPUErrorType_Internal, WGPUStringView{message.data(), message.size()}, d->errors.userdata1, d->errors.userdata2);
}

// The type with all the wanted properties and the fewest others. That matters on the Switch, where every type is device local: one the
// CPU can also see (and keep coherent) can be slower for the GPU, and the GPU's own buffers want the one without those properties.
std::uint32_t memory_type(WGPUDevice d, std::uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags fallback) {
    for (const VkMemoryPropertyFlags flags : {want, fallback}) {
        std::uint32_t best = UINT32_MAX;
        int best_extra = 64;
        for (std::uint32_t i = 0; i < d->memory.memoryTypeCount; ++i) {
            const VkMemoryPropertyFlags have = d->memory.memoryTypes[i].propertyFlags;
            if (!(bits & (1u << i)) || (have & flags) != flags) continue;
            int extra = 0;
            for (VkMemoryPropertyFlags rest = have & ~flags; rest; rest &= rest - 1) ++extra;
            if (extra < best_extra) {
                best = i;
                best_extra = extra;
            }
        }
        if (best != UINT32_MAX) return best;
    }
    return UINT32_MAX;
}

bool make_vk_buffer(WGPUDevice d, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags want, VkMemoryPropertyFlags fallback,
                    VkBuffer &buffer, VkDeviceMemory &memory, std::uint8_t **map, bool *coherent) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = std::max<VkDeviceSize>(size, 4);
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (VkResult r = vkCreateBuffer(d->device, &bi, nullptr, &buffer); r != VK_SUCCESS) {
        log_vk("vkCreateBuffer", r);
        return false;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(d->device, buffer, &req);
    const std::uint32_t type = memory_type(d, req.memoryTypeBits, want, fallback);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    if (type == UINT32_MAX || vkAllocateMemory(d->device, &ai, nullptr, &memory) != VK_SUCCESS) {
        std::fprintf(stderr, "[vulkan] no memory for a buffer of %llu bytes\n", static_cast<unsigned long long>(size));
        vkDestroyBuffer(d->device, buffer, nullptr);
        buffer = VK_NULL_HANDLE;
        return false;
    }
    vkBindBufferMemory(d->device, buffer, memory, 0);
    if (map) {
        void *p = nullptr;
        if (vkMapMemory(d->device, memory, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) {
            vkFreeMemory(d->device, memory, nullptr);
            vkDestroyBuffer(d->device, buffer, nullptr);
            buffer = VK_NULL_HANDLE;
            return false;
        }
        *map = static_cast<std::uint8_t *>(p);
        if (coherent) *coherent = (d->memory.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    }
    return true;
}

// Everything written before is visible to everything after: transfers, compute shaders and the host.
void full_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
}

void host_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
}

void dispatch_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                      VK_ACCESS_UNIFORM_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
}

// A swap chain image's layout for the blit: UNDEFINED (or PRESENT_SRC) before a pass, PRESENT_SRC after it, which is what
// vkQueuePresentKHR needs. The contents are cleared by the pass, so the old contents never matter.
void swapchain_barrier(VkCommandBuffer cmd, VkImage image, bool to_general) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = to_general ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL;
    b.newLayout = to_general ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.srcAccessMask = to_general ? 0 : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    b.dstAccessMask = to_general ? VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT : 0;
    vkCmdPipelineBarrier(cmd, to_general ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         to_general ? VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
}

void update_completed(WGPUDevice d) {    std::uint64_t value = 0;
    if (vkGetSemaphoreCounterValue(d->device, d->timeline, &value) == VK_SUCCESS) d->completed = std::max(d->completed, value);
}

VkCommandBuffer begin_commands(WGPUDevice d) {
    update_completed(d);
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    for (std::size_t i = 0; i < d->spare.size(); ++i)
        if (d->spare[i].second <= d->completed) {
            cmd = d->spare[i].first;
            d->spare.erase(d->spare.begin() + static_cast<std::ptrdiff_t>(i));
            vkResetCommandBuffer(cmd, 0);
            break;
        }
    if (!cmd) {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = d->pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        if (VkResult r = vkAllocateCommandBuffers(d->device, &ai, &cmd); r != VK_SUCCESS) {
            log_vk("vkAllocateCommandBuffers", r);
            return VK_NULL_HANDLE;
        }
    }
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    full_barrier(cmd);
    return cmd;
}

// Room for `size` bytes of queue writes; the copy out of it goes into d->uploads
// Room for `size` bytes of queue writes; the copy out of it goes into d->uploads. The writes of many submissions share a block, one
// after the other, and a block is started again from the front once the GPU is past the last submission that read from it.
Staging *staging_for(WGPUDevice d, VkDeviceSize size, VkDeviceSize &offset) {
    size = (size + 15) & ~VkDeviceSize{15};
    const std::uint64_t next = d->submitted + 1;  // the submission the pending uploads go out with
    if (d->staging_current < d->staging.size()) {
        Staging &s = d->staging[d->staging_current];
        if (s.used + size <= s.size) {
            offset = s.used;
            s.used += size;
            s.free_after = next;
            return &s;
        }
    }
    update_completed(d);
    for (std::size_t i = 0; i < d->staging.size(); ++i) {
        Staging &s = d->staging[i];
        if (i != d->staging_current && s.free_after <= d->completed && size <= s.size) {
            d->staging_current = i;
            s.used = size;
            s.free_after = next;
            offset = 0;
            return &s;
        }
    }
    Staging s;
    s.size = std::max<VkDeviceSize>(size, 16u << 20);
    if (!make_vk_buffer(d, s.size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, s.buffer, s.memory, &s.map, nullptr))
        return nullptr;
    s.used = size;
    s.free_after = next;
    offset = 0;
    d->staging.push_back(s);
    d->staging_current = d->staging.size() - 1;
    if (d->staging.size() > 2)
        std::fprintf(stderr, "[vulkan] staging block %zu of %llu bytes (%llu submissions in flight)\n", d->staging.size(), static_cast<unsigned long long>(s.size),
                     static_cast<unsigned long long>(d->submitted - d->completed));
    return &d->staging.back();
}

VkCommandBuffer upload_commands(WGPUDevice d) {
    if (!d->uploads) d->uploads = begin_commands(d);
    return d->uploads;
}

void wait_for(WGPUDevice d, std::uint64_t serial);

constexpr std::uint32_t kQueries = 1u << 16, kQueriesPerBuffer = 4096;

WGPUDeviceImpl::Timed *timing_of(WGPUDevice d, VkCommandBuffer cmd) {
    for (WGPUDeviceImpl::Timed &t : d->recording)
        if (t.cmd == cmd) return &t;
    return nullptr;
}

// A command buffer of an encoder starts its slice of timestamps
void time_begin(WGPUDevice d, VkCommandBuffer cmd) {
    if (!d->queries) return;
    if (d->query_next + kQueriesPerBuffer > kQueries) d->query_next = 0;
    WGPUDeviceImpl::Timed t{cmd, 0, d->query_next, 1, {}};
    d->query_next += kQueriesPerBuffer;
    vkCmdResetQueryPool(cmd, d->queries, t.first, kQueriesPerBuffer);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, d->queries, t.first);  // after the opening barrier: earlier work is not counted
    d->recording.push_back(std::move(t));
}

void time_after(WGPUDevice d, VkCommandBuffer cmd, const char *name) {
    WGPUDeviceImpl::Timed *t = d->queries ? timing_of(d, cmd) : nullptr;
    if (!t || t->count >= kQueriesPerBuffer) return;
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, d->queries, t->first + t->count);
    ++t->count;
    t->names.push_back(name);
}

void profile_collect(WGPUDevice d) {
    for (auto it = d->timed.begin(); it != d->timed.end();) {
        if (it->serial > d->completed) {
            ++it;
            continue;
        }
        std::vector<std::uint64_t> ticks(it->count);
        if (vkGetQueryPoolResults(d->device, d->queries, it->first, it->count, ticks.size() * 8, ticks.data(), 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
            for (std::uint32_t i = 1; i < it->count; ++i) {
                auto &slot = d->spent[it->names[i - 1]];
                slot.first += static_cast<double>(ticks[i] - ticks[i - 1]) * d->tick_ns;
                ++slot.second;
            }
        it = d->timed.erase(it);
    }
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - d->profile_start).count();
    if (seconds < 2.0) return;
    double busy = 0;
    for (const auto &e : d->spent) busy += e.second.first;
    std::fprintf(stderr, "[vk-profile] per second: %.0f submits, GPU busy %.1f ms, most in flight %llu, CPU waited %.1f ms (%.0f times) |",
                 d->profile_submits / seconds, busy / 1e6 / seconds, static_cast<unsigned long long>(d->most_in_flight), d->waited_ms / seconds, d->waits / seconds);
    for (const auto &e : d->spent)
        std::fprintf(stderr, " %s %.1f ms (%.0f)", e.first.c_str(), e.second.first / 1e6 / seconds, e.second.second / seconds);
    std::fprintf(stderr, "\n");
    d->spent.clear();
    d->profile_submits = d->most_in_flight = d->waits = 0;
    d->waited_ms = 0;
    d->profile_start = now;
}

// One submission: the pending queue writes first, then the given command buffers; it signals the timeline with its serial
void submit(WGPUDevice d, const std::vector<VkCommandBuffer> &given) {
    std::vector<VkCommandBuffer> all;
    if (d->uploads) {
        full_barrier(d->uploads);
        vkEndCommandBuffer(d->uploads);
        all.push_back(d->uploads);
        d->uploads = VK_NULL_HANDLE;
    }
    all.insert(all.end(), given.begin(), given.end());
    if (all.empty()) return;
    const std::uint64_t serial = d->submitted + 1;
    VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    ti.signalSemaphoreValueCount = 1;
    ti.pSignalSemaphoreValues = &serial;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.pNext = &ti;
    si.commandBufferCount = static_cast<std::uint32_t>(all.size());
    si.pCommandBuffers = all.data();
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &d->timeline;
    // PS2_VK_PRESENT=1: wait for the swap chain image to be free before drawing into it, and signal that the blit is done so the present
    // can wait for it. Both are binary semaphores; the timeline one above keeps its value.
    VkSemaphore signals[2] = {d->timeline, d->present_signal};
    std::uint64_t signal_values[2] = {serial, 0};
    if (d->present_pending && d->present_signal) {
        ti.signalSemaphoreValueCount = 2;
        ti.pSignalSemaphoreValues = signal_values;
        si.signalSemaphoreCount = 2;
        si.pSignalSemaphores = signals;
        d->present_pending = false;
        d->present_signalled = true;  // the present waits on it, then the surface makes a new one
    }
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (d->present_wait) {
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &d->present_wait;
        si.pWaitDstStageMask = &wait_stage;
    }
    if (VkResult r = vkQueueSubmit(d->queue, 1, &si, VK_NULL_HANDLE); r != VK_SUCCESS) {
        report(d, "vkQueueSubmit failed: " + std::to_string(static_cast<int>(r)));
        return;
    }
    d->present_wait = VK_NULL_HANDLE;
    d->submitted = serial;
    for (VkCommandBuffer c : all) d->spare.emplace_back(c, serial);
    if (d->queries) {
        for (VkCommandBuffer c : all)
            for (auto it = d->recording.begin(); it != d->recording.end(); ++it)
                if (it->cmd == c) {
                    it->serial = serial;
                    d->timed.push_back(std::move(*it));
                    d->recording.erase(it);
                    break;
                }
        ++d->profile_submits;
        d->most_in_flight = std::max(d->most_in_flight, d->submitted - d->completed);
    }
    // The CPU stays at most max_in_flight submissions ahead: a backlog makes the picture late and, on the Switch, ran NVK out of room
    // for submissions (VK_ERROR_DEVICE_LOST after about 240)
    update_completed(d);
    if (d->submitted - d->completed > d->max_in_flight) {
        const auto t0 = std::chrono::steady_clock::now();
        wait_for(d, d->submitted - d->max_in_flight);
        d->waited_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++d->waits;
    }
}

void bury(WGPUDevice d, std::function<void()> destroy) { d->graveyard.emplace_back(d->submitted + 1, std::move(destroy)); }

// Callbacks of finished maps and queue waits, and objects the GPU is done with
void process(WGPUDevice d) {
    update_completed(d);
    if (d->queries) profile_collect(d);
    while (!d->graveyard.empty() && d->graveyard.front().first <= d->completed) {
        auto destroy = std::move(d->graveyard.front().second);
        d->graveyard.pop_front();
        destroy();
    }
    while (!d->maps.empty() && d->maps.front().serial <= d->completed) {
        MapRequest m = d->maps.front();
        d->maps.pop_front();
        if (!m.buffer->coherent) {
            VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
            range.memory = m.buffer->memory;
            range.size = VK_WHOLE_SIZE;
            vkInvalidateMappedMemoryRanges(d->device, 1, &range);
        }
        m.buffer->mapped = true;
        if (m.info.callback) m.info.callback(WGPUMapAsyncStatus_Success, text(""), m.info.userdata1, m.info.userdata2);
    }
    while (!d->work_done.empty() && d->work_done.front().serial <= d->completed) {
        WorkDone w = d->work_done.front();
        d->work_done.pop_front();
        if (w.info.callback) w.info.callback(WGPUQueueWorkDoneStatus_Success, text(""), w.info.userdata1, w.info.userdata2);
    }
}

void wait_for(WGPUDevice d, std::uint64_t serial) {
    if (serial <= d->completed) return;
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &d->timeline;
    wi.pValues = &serial;
    if (VkResult r = vkWaitSemaphores(d->device, &wi, UINT64_MAX); r != VK_SUCCESS) log_vk("vkWaitSemaphores", r);
    update_completed(d);
}

// The driver's shader compiler on a stack of 8 MiB: on the Switch the calling thread may have 128 KiB (libnx's default) or the loader's
// main-thread stack, and NVK's compiler recurses over a program as large as gs.wgsl.
void on_big_stack(const std::function<void()> &work) {
#ifdef __SWITCH__
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 8u << 20);
    pthread_t thread;
    auto *job = new std::function<void()>(work);
    if (pthread_create(&thread, &attr, [](void *arg) -> void * {
            (*static_cast<std::function<void()> *>(arg))();
            return nullptr;
        }, job) == 0) {
        pthread_join(thread, nullptr);
    } else {
        work();
    }
    delete job;
    pthread_attr_destroy(&attr);
#else
    work();
#endif
}

void report_executables(WGPUDevice d, VkPipeline pipeline, const std::string &name) {
    VkPipelineInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
    pi.pipeline = pipeline;
    std::uint32_t count = 0;
    if (d->executables(d->device, &pi, &count, nullptr) != VK_SUCCESS) return;
    for (std::uint32_t e = 0; e < count; ++e) {
        VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        ei.pipeline = pipeline;
        ei.executableIndex = e;
        std::uint32_t n = 0;
        d->statistics(d->device, &ei, &n, nullptr);
        std::vector<VkPipelineExecutableStatisticKHR> st(n, VkPipelineExecutableStatisticKHR{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        d->statistics(d->device, &ei, &n, st.data());
        std::string line = "[vk-stats] " + name + ":";
        for (const VkPipelineExecutableStatisticKHR &x : st) {
            char value[64];
            switch (x.format) {
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: std::snprintf(value, sizeof value, "%s", x.value.b32 ? "yes" : "no"); break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: std::snprintf(value, sizeof value, "%lld", static_cast<long long>(x.value.i64)); break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: std::snprintf(value, sizeof value, "%llu", static_cast<unsigned long long>(x.value.u64)); break;
            default: std::snprintf(value, sizeof value, "%g", x.value.f64); break;
            }
            line += std::string(" ") + x.name + "=" + value + ";";
        }
        std::fprintf(stderr, "%s\n", line.c_str());
        if (!d->representations) continue;
        std::uint32_t m = 0;
        d->representations(d->device, &ei, &m, nullptr);
        std::vector<VkPipelineExecutableInternalRepresentationKHR> reps(m, VkPipelineExecutableInternalRepresentationKHR{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
        d->representations(d->device, &ei, &m, reps.data());
        std::vector<std::vector<char>> data(m);
        for (std::uint32_t i = 0; i < m; ++i) {
            data[i].resize(reps[i].dataSize);
            reps[i].pData = data[i].data();
        }
        d->representations(d->device, &ei, &m, reps.data());
        if (std::FILE *f = std::fopen(("vk_" + name + ".txt").c_str(), "w")) {
            for (std::uint32_t i = 0; i < m; ++i) {
                std::fprintf(f, "==== %s: %s\n", reps[i].name, reps[i].description);
                if (reps[i].isText && !data[i].empty()) std::fwrite(data[i].data(), 1, std::strlen(data[i].data()), f);
                std::fprintf(f, "\n");
            }
            std::fclose(f);
        }
    }
}

WGPUDevice g_device = nullptr;  // the one device (gpu.cpp makes one); wgpuInstanceProcessEvents polls it

const ps2::gs::gpu::vk::SpirvVariant *find_variant(std::uint64_t hash, const WGPUConstantEntry *constants, std::size_t count) {
    std::uint32_t scale = 1, tile = 16;
    bool fma = false, mip = false;
    for (std::size_t i = 0; i < count; ++i) {
        const std::string key = str(constants[i].key);
        if (key == "HAS_MIP") mip = constants[i].value != 0.0;
        else if (key == "SCALE") scale = static_cast<std::uint32_t>(constants[i].value);
        else if (key == "TILE") tile = static_cast<std::uint32_t>(constants[i].value);
        else if (key == "EXPLICIT_FMA") fma = constants[i].value != 0.0;
    }
    // PS2_VK_FMA=0 or 1 picks how the shader's sums are rounded (fused or not) whatever gpu.cpp asks; unset, 1: the order the pictures of
    // the PC's compilers show, spelled out with fma(), so the driver's compiler cannot choose another one
    const char *fma_env = std::getenv("PS2_VK_FMA");
    fma = fma_env ? std::atoi(fma_env) != 0 : true;
    for (std::size_t i = 0; i < ps2::gs::gpu::vk::kSpirvVariantCount; ++i) {
        const ps2::gs::gpu::vk::SpirvVariant &v = ps2::gs::gpu::vk::kSpirvVariants[i];
        if (v.wgsl_hash == hash && v.tile == 0) return &v;  // a program without override constants (hw.wgsl)
        if (v.wgsl_hash == hash && v.scale == scale && v.tile == tile && v.explicit_fma == fma && v.has_mip == mip) return &v;
    }
    std::fprintf(stderr, "[vulkan] no SPIR-V built for this shader with SCALE=%u TILE=%u EXPLICIT_FMA=%d HAS_MIP=%d (scripts/wgsl_spirv.py makes them)\n", scale, tile,
                 fma ? 1 : 0, mip ? 1 : 0);
    return nullptr;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------------------
// Instance and adapter

extern "C" {

WGPUInstance wgpuCreateInstance(WGPUInstanceDescriptor const *) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    if (!load_global()) {
        std::fprintf(stderr, "[vulkan] no Vulkan library\n");
        return nullptr;
    }
    std::uint32_t version = VK_API_VERSION_1_0;
#ifdef __SWITCH__
    version = VK_API_VERSION_1_3;
#else
    if (vkEnumerateInstanceVersion) vkEnumerateInstanceVersion(&version);
#endif
    if (version < VK_API_VERSION_1_2) {
        std::fprintf(stderr, "[vulkan] Vulkan 1.2 is needed (timeline semaphores), this system has %u.%u\n", VK_VERSION_MAJOR(version), VK_VERSION_MINOR(version));
        return nullptr;
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "ps2run";
    app.pEngineName = "ps2-native-recomp";
    app.apiVersion = version >= VK_API_VERSION_1_3 ? VK_API_VERSION_1_3 : VK_API_VERSION_1_2;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    const char *layer = "VK_LAYER_KHRONOS_validation";
    if (const char *v = std::getenv("PS2_VK_VALIDATE"); v && v[0] == '1') {
        ci.enabledLayerCount = 1;
        ci.ppEnabledLayerNames = &layer;
    }
#ifdef __SWITCH__
    const char *vi_extension = VK_NN_VI_SURFACE_EXTENSION_NAME;
    if (vi_present()) {
        ci.enabledExtensionCount = 1;
        ci.ppEnabledExtensionNames = &vi_extension;
    }
#endif
    VkInstance instance = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&ci, nullptr, &instance);
    if (r != VK_SUCCESS && ci.enabledLayerCount) {
        std::fprintf(stderr, "[vulkan] no validation layer\n");
        ci.enabledLayerCount = 0;
        r = vkCreateInstance(&ci, nullptr, &instance);
    }
    if (r != VK_SUCCESS) {
        log_vk("vkCreateInstance", r);
        return nullptr;
    }
    load_instance(instance);
    auto *i = new WGPUInstanceImpl;
    i->instance = instance;
    return i;
}

void wgpuInstanceRelease(WGPUInstance instance) {
    if (!instance) return;
    vkDestroyInstance(instance->instance, nullptr);
    delete instance;
}

WGPUFuture wgpuInstanceRequestAdapter(WGPUInstance instance, WGPURequestAdapterOptions const *options, WGPURequestAdapterCallbackInfo info) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    std::uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance->instance, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    if (count) vkEnumeratePhysicalDevices(instance->instance, &count, devices.data());
    WGPUAdapter best = nullptr;
    int best_score = -1;
    const bool low_power = options && options->powerPreference == WGPUPowerPreference_LowPower;
    const char *pick = std::getenv("PS2_VK_DEVICE");
    for (std::uint32_t n = 0; n < count; ++n) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devices[n], &p);
        if (p.apiVersion < VK_API_VERSION_1_2) continue;
        std::uint32_t families = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(devices[n], &families, nullptr);
        std::vector<VkQueueFamilyProperties> fp(families);
        vkGetPhysicalDeviceQueueFamilyProperties(devices[n], &families, fp.data());
        std::uint32_t family = UINT32_MAX;
        for (std::uint32_t f = 0; f < families; ++f)
            if (fp[f].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                family = f;
                if (fp[f].queueFlags & VK_QUEUE_GRAPHICS_BIT) break;  // the main queue when there is one
            }
        if (family == UINT32_MAX) continue;
        int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? (low_power ? 2 : 3)
                    : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? (low_power ? 3 : 2)
                    : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ? 0 : 1;
        if (pick && std::atoi(pick) == static_cast<int>(n)) score = 100;
        if (score > best_score) {
            if (!best) best = new WGPUAdapterImpl;
            best->instance = instance;
            best->phys = devices[n];
            best->props = p;
            best->family = family;
            best_score = score;
            VkPhysicalDeviceFeatures base{};
            vkGetPhysicalDeviceFeatures(devices[n], &base);
            best->dual_source = base.dualSrcBlend;
            best->dynamic_rendering = false;
            if (p.apiVersion >= VK_API_VERSION_1_3 && instance->instance && vkGetPhysicalDeviceFeatures2) {
                VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
                VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                f2.pNext = &f13;
                vkGetPhysicalDeviceFeatures2(devices[n], &f2);
                best->dynamic_rendering = f13.dynamicRendering;
            }
        }
    }
    if (info.callback) {
        if (best) info.callback(WGPURequestAdapterStatus_Success, best, text(""), info.userdata1, info.userdata2);
        else info.callback(WGPURequestAdapterStatus_Unavailable, nullptr, text("no Vulkan 1.2 device with a compute queue"), info.userdata1, info.userdata2);
    }
    return WGPUFuture{1};
}

void wgpuAdapterRelease(WGPUAdapter adapter) { delete adapter; }

WGPUStatus wgpuAdapterGetInfo(WGPUAdapter adapter, WGPUAdapterInfo *info) {
    const auto copy = [](const char *s) {
        const std::size_t n = std::strlen(s);
        char *p = static_cast<char *>(std::malloc(n + 1));
        std::memcpy(p, s, n + 1);
        return WGPUStringView{p, n};
    };
    char version[64];
    std::snprintf(version, sizeof version, "Vulkan %u.%u.%u, driver %u", VK_VERSION_MAJOR(adapter->props.apiVersion), VK_VERSION_MINOR(adapter->props.apiVersion),
                  VK_VERSION_PATCH(adapter->props.apiVersion), adapter->props.driverVersion);
    info->vendor = copy("");
    info->architecture = copy("");
    info->device = copy(adapter->props.deviceName);
    info->description = copy(version);
    info->backendType = WGPUBackendType_Vulkan;
    const VkPhysicalDeviceType t = adapter->props.deviceType;
    info->adapterType = t == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? WGPUAdapterType_DiscreteGPU
                        : t == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? WGPUAdapterType_IntegratedGPU
                        : t == VK_PHYSICAL_DEVICE_TYPE_CPU ? WGPUAdapterType_CPU : WGPUAdapterType_Unknown;
    info->vendorID = adapter->props.vendorID;
    info->deviceID = adapter->props.deviceID;
    return WGPUStatus_Success;
}

void wgpuAdapterInfoFreeMembers(WGPUAdapterInfo info) {
    for (WGPUStringView v : {info.vendor, info.architecture, info.device, info.description}) std::free(const_cast<char *>(v.data));
}

WGPUStatus wgpuAdapterGetLimits(WGPUAdapter adapter, WGPULimits *limits) {
    limits->maxStorageBufferBindingSize = adapter->props.limits.maxStorageBufferRange;
    limits->maxBufferSize = std::max<std::uint64_t>(adapter->props.limits.maxStorageBufferRange, 1ull << 30);
    limits->maxUniformBufferBindingSize = adapter->props.limits.maxUniformBufferRange;
    return WGPUStatus_Success;
}

WGPUBool wgpuAdapterHasFeature(WGPUAdapter adapter, WGPUFeatureName feature) {
    // no timestamp queries; dual-source blending where the device has it and render passes can be made at all
    return feature == WGPUFeatureName_DualSourceBlending && adapter->dual_source && adapter->dynamic_rendering;
}

WGPUFuture wgpuAdapterRequestDevice(WGPUAdapter adapter, WGPUDeviceDescriptor const *descriptor, WGPURequestDeviceCallbackInfo info) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    const auto fail = [&](const char *why) {
        if (info.callback) info.callback(WGPURequestDeviceStatus_Error, nullptr, text(why), info.userdata1, info.userdata2);
        return WGPUFuture{1};
    };
    VkPhysicalDeviceFeatures supported{};
    vkGetPhysicalDeviceFeatures(adapter->phys, &supported);
    VkPhysicalDeviceFeatures features{};
    // WebGPU keeps out-of-range accesses harmless. The SPIR-V clamps every index itself (scripts/wgsl_spirv.py), so the driver's robust
    // buffer access is not needed: NVK does it with a branch around every memory access, which made the drawing program several times
    // slower on the Switch. PS2_VK_ROBUST=1 asks for it anyway.
    if (const char *r = std::getenv("PS2_VK_ROBUST"); r && r[0] == '1') features.robustBufferAccess = supported.robustBufferAccess;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.timelineSemaphore = VK_TRUE;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.dynamicRendering = adapter->dynamic_rendering;
    if (adapter->dynamic_rendering) f12.pNext = &f13;
    features.dualSrcBlend = adapter->dual_source;
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = adapter->family;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR fexe{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    std::vector<const char *> extensions;
    if (const char *st = std::getenv("PS2_VK_STATS"); st && st[0] == '1') {
        std::uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(adapter->phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> ext(n);
        vkEnumerateDeviceExtensionProperties(adapter->phys, nullptr, &n, ext.data());
        for (const VkExtensionProperties &e : ext)
            if (!std::strcmp(e.extensionName, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) {
                extensions.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
                fexe.pipelineExecutableInfo = VK_TRUE;
                fexe.pNext = f12.pNext;
                f12.pNext = &fexe;
            }
        if (extensions.empty()) std::fprintf(stderr, "[vk-stats] the driver has no VK_KHR_pipeline_executable_properties\n");
    }
    VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
#ifdef __SWITCH__
    if (vi_present()) extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);  // PS2_VK_PRESENT=1 draws into a swap chain
#endif
    ci.enabledExtensionCount = static_cast<std::uint32_t>(extensions.size());
    ci.ppEnabledExtensionNames = extensions.data();
    ci.pNext = &f12;
    ci.queueCreateInfoCount = 1;
    ci.pQueueCreateInfos = &qi;
    ci.pEnabledFeatures = &features;
    VkDevice device = VK_NULL_HANDLE;
    if (VkResult r = vkCreateDevice(adapter->phys, &ci, nullptr, &device); r != VK_SUCCESS) {
        log_vk("vkCreateDevice", r);
        return fail("vkCreateDevice failed");
    }
    load_device(device);
    auto *d = new WGPUDeviceImpl;
    if (!extensions.empty()) {
        d->executables = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(vkGetDeviceProcAddr(device, "vkGetPipelineExecutablePropertiesKHR"));
        d->statistics = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(vkGetDeviceProcAddr(device, "vkGetPipelineExecutableStatisticsKHR"));
        d->representations = reinterpret_cast<PFN_vkGetPipelineExecutableInternalRepresentationsKHR>(vkGetDeviceProcAddr(device, "vkGetPipelineExecutableInternalRepresentationsKHR"));
    }
    d->adapter = adapter;
    d->device = device;
    vkGetDeviceQueue(device, adapter->family, 0, &d->queue);
    vkGetPhysicalDeviceMemoryProperties(adapter->phys, &d->memory);
    for (std::uint32_t i = 0; i < d->memory.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags f = d->memory.memoryTypes[i].propertyFlags;
        std::fprintf(stderr, "[vulkan] memory type %u: heap %u (%llu MB)%s%s%s%s\n", i, d->memory.memoryTypes[i].heapIndex,
                     static_cast<unsigned long long>(d->memory.memoryHeaps[d->memory.memoryTypes[i].heapIndex].size >> 20),
                     f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT ? " device-local" : "", f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT ? " host-visible" : "",
                     f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT ? " coherent" : "", f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT ? " cached" : "");
    }
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pi.queueFamilyIndex = adapter->family;
    vkCreateCommandPool(device, &pi, nullptr, &d->pool);
    VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    ti.initialValue = 0;
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    si.pNext = &ti;
    if (VkResult r = vkCreateSemaphore(device, &si, nullptr, &d->timeline); r != VK_SUCCESS) {
        log_vk("vkCreateSemaphore (timeline)", r);
        vkDestroyDevice(device, nullptr);
        delete d;
        return fail("no timeline semaphore");
    }
    if (descriptor) d->errors = descriptor->uncapturedErrorCallbackInfo;
    if (const char *n = std::getenv("PS2_VK_IN_FLIGHT"); n && std::atoi(n) > 0) d->max_in_flight = static_cast<std::uint64_t>(std::atoi(n));
    if (const char *p = std::getenv("PS2_VK_PROFILE"); p && p[0] == '1') {
        std::uint32_t families = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(adapter->phys, &families, nullptr);
        std::vector<VkQueueFamilyProperties> fp(families);
        vkGetPhysicalDeviceQueueFamilyProperties(adapter->phys, &families, fp.data());
        VkQueryPoolCreateInfo qi2{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi2.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi2.queryCount = kQueries;
        if (fp[adapter->family].timestampValidBits && vkCreateQueryPool(device, &qi2, nullptr, &d->queries) == VK_SUCCESS) {
            d->tick_ns = adapter->props.limits.timestampPeriod;
            std::fprintf(stderr, "[vk-profile] timing every dispatch (%.3f ns per tick)\n", d->tick_ns);
        } else {
            std::fprintf(stderr, "[vk-profile] this queue has no timestamps\n");
        }
    }
    d->queue_object = new WGPUQueueImpl{d};
    g_device = d;
    if (info.callback) info.callback(WGPURequestDeviceStatus_Success, d, text(""), info.userdata1, info.userdata2);
    return WGPUFuture{1};
}

void wgpuDeviceRelease(WGPUDevice d) {
    if (!d) return;
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    vkDeviceWaitIdle(d->device);
    d->completed = d->submitted;
    process(d);
    for (Staging &s : d->staging) {
        vkDestroyBuffer(d->device, s.buffer, nullptr);
        vkFreeMemory(d->device, s.memory, nullptr);
    }
    for (VkDescriptorPool p : d->pools) vkDestroyDescriptorPool(d->device, p, nullptr);
    if (d->queries) vkDestroyQueryPool(d->device, d->queries, nullptr);
    vkDestroySemaphore(d->device, d->timeline, nullptr);
    vkDestroyCommandPool(d->device, d->pool, nullptr);
    vkDestroyDevice(d->device, nullptr);
    delete d->queue_object;
    if (g_device == d) g_device = nullptr;
    delete d;
}

WGPUQueue wgpuDeviceGetQueue(WGPUDevice d) { return d->queue_object; }

WGPUBool wgpuDevicePoll(WGPUDevice d, WGPUBool wait, WGPUSubmissionIndex const *) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    if (wait) {
        submit(d, {});
        wait_for(d, d->submitted);
    }
    process(d);
    return d->completed >= d->submitted;
}

void wgpuInstanceProcessEvents(WGPUInstance) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    if (g_device) process(g_device);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Buffers

WGPUBuffer wgpuDeviceCreateBuffer(WGPUDevice d, WGPUBufferDescriptor const *descriptor) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    auto *b = new WGPUBufferImpl;
    b->device = d;
    b->size = descriptor->size;
    const WGPUBufferUsage usage = descriptor->usage;
    VkBufferUsageFlags vk_usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (usage & WGPUBufferUsage_Storage) vk_usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (usage & WGPUBufferUsage_Uniform) vk_usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    const bool readable = usage & WGPUBufferUsage_MapRead;
    bool ok;
    if (readable)
        ok = make_vk_buffer(d, b->size, vk_usage, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                            b->buffer, b->memory, &b->map, &b->coherent);
    else
        ok = make_vk_buffer(d, b->size, vk_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, b->buffer, b->memory, nullptr, nullptr);
    if (!ok) {
        delete b;
        report(d, "cannot create a buffer of " + std::to_string(descriptor->size) + " bytes");
        return nullptr;
    }
    // WebGPU buffers start out as zeros
    if (b->map) std::memset(b->map, 0, b->size);
    else vkCmdFillBuffer(upload_commands(d), b->buffer, 0, VK_WHOLE_SIZE, 0);
    return b;
}

void wgpuBufferRelease(WGPUBuffer b) {
    if (!b) return;
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    WGPUDevice d = b->device;
    const VkBuffer buffer = b->buffer;
    const VkDeviceMemory memory = b->memory;
    VkDevice device = d->device;
    // a map still waiting keeps its buffer: it is dropped from the queue
    for (auto it = d->maps.begin(); it != d->maps.end();)
        if (it->buffer == b) it = d->maps.erase(it);
        else ++it;
    delete b;
    bury(d, [device, buffer, memory] {
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, memory, nullptr);
    });
}

void wgpuQueueWriteBuffer(WGPUQueue queue, WGPUBuffer buffer, std::uint64_t offset, void const *data, std::size_t size) {
    if (!size || !buffer) return;
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    WGPUDevice d = queue->device;
    VkDeviceSize at = 0;
    Staging *s = staging_for(d, size, at);
    if (!s) {
        report(d, "no staging memory for a write of " + std::to_string(size) + " bytes");
        return;
    }
    std::memcpy(s->map + at, data, size);
    VkBufferCopy region{at, offset, size};
    vkCmdCopyBuffer(upload_commands(d), s->buffer, buffer->buffer, 1, &region);
}

WGPUFuture wgpuBufferMapAsync(WGPUBuffer b, WGPUMapMode, std::size_t, std::size_t, WGPUBufferMapCallbackInfo info) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    WGPUDevice d = b->device;
    if (!b->map) {
        if (info.callback) info.callback(WGPUMapAsyncStatus_Error, text("the buffer is not MapRead"), info.userdata1, info.userdata2);
        return WGPUFuture{1};
    }
    submit(d, {});  // queue writes waiting for a submission count as work before the map
    d->maps.push_back(MapRequest{b, d->submitted, info});
    return WGPUFuture{1};
}

void const *wgpuBufferGetConstMappedRange(WGPUBuffer b, std::size_t offset, std::size_t) {
    if (!b || !b->map || !b->mapped) return nullptr;
    return b->map + offset;
}

void wgpuBufferUnmap(WGPUBuffer b) {
    if (b) b->mapped = false;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Layouts, bind groups, shaders, pipelines

WGPUBindGroupLayout wgpuDeviceCreateBindGroupLayout(WGPUDevice d, WGPUBindGroupLayoutDescriptor const *descriptor) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    auto *l = new WGPUBindGroupLayoutImpl;
    l->device = d;
    for (std::size_t i = 0; i < descriptor->entryCount; ++i) {
        const WGPUBindGroupLayoutEntry &e = descriptor->entries[i];
        VkDescriptorSetLayoutBinding b{};
        b.binding = e.binding;
        b.descriptorCount = 1;
        if (e.buffer.type == WGPUBufferBindingType_Uniform) b.descriptorType = e.buffer.hasDynamicOffset ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        else if (e.buffer.type == WGPUBufferBindingType_Storage || e.buffer.type == WGPUBufferBindingType_ReadOnlyStorage)
            b.descriptorType = e.buffer.hasDynamicOffset ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        else if (e.storageTexture.access > WGPUStorageTextureAccess_Undefined) b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        else if (e.texture.sampleType > WGPUTextureSampleType_Undefined) b.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        else {
            report(d, "only buffer and texture bindings are supported");
            delete l;
            return nullptr;
        }
        if (e.visibility & WGPUShaderStage_Compute) b.stageFlags |= VK_SHADER_STAGE_COMPUTE_BIT;
        if (e.visibility & WGPUShaderStage_Fragment) b.stageFlags |= VK_SHADER_STAGE_FRAGMENT_BIT;
        if (e.visibility & WGPUShaderStage_Vertex) b.stageFlags |= VK_SHADER_STAGE_VERTEX_BIT;
        bindings.push_back(b);
        if (l->types.size() <= e.binding) l->types.resize(e.binding + 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        l->types[e.binding] = b.descriptorType;
    }
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ci.bindingCount = static_cast<std::uint32_t>(bindings.size());
    ci.pBindings = bindings.data();
    if (VkResult r = vkCreateDescriptorSetLayout(d->device, &ci, nullptr, &l->layout); r != VK_SUCCESS) {
        log_vk("vkCreateDescriptorSetLayout", r);
        delete l;
        return nullptr;
    }
    return l;
}

void wgpuBindGroupLayoutRelease(WGPUBindGroupLayout l) {
    if (!l) return;
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    VkDevice device = l->device->device;
    const VkDescriptorSetLayout layout = l->layout;
    bury(l->device, [device, layout] { vkDestroyDescriptorSetLayout(device, layout, nullptr); });
    delete l;
}

WGPUPipelineLayout wgpuDeviceCreatePipelineLayout(WGPUDevice d, WGPUPipelineLayoutDescriptor const *descriptor) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    std::vector<VkDescriptorSetLayout> sets;
    for (std::size_t i = 0; i < descriptor->bindGroupLayoutCount; ++i) sets.push_back(descriptor->bindGroupLayouts[i]->layout);
    VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    ci.setLayoutCount = static_cast<std::uint32_t>(sets.size());
    ci.pSetLayouts = sets.data();
    auto *p = new WGPUPipelineLayoutImpl;
    p->device = d;
    if (VkResult r = vkCreatePipelineLayout(d->device, &ci, nullptr, &p->layout); r != VK_SUCCESS) {
        log_vk("vkCreatePipelineLayout", r);
        delete p;
        return nullptr;
    }
    return p;
}

void wgpuPipelineLayoutRelease(WGPUPipelineLayout p) {
    if (!p) return;
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    VkDevice device = p->device->device;
    const VkPipelineLayout layout = p->layout;
    bury(p->device, [device, layout] { vkDestroyPipelineLayout(device, layout, nullptr); });
    delete p;
}

WGPUBindGroup wgpuDeviceCreateBindGroup(WGPUDevice d, WGPUBindGroupDescriptor const *descriptor) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    auto *g = new WGPUBindGroupImpl;
    g->device = d;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &descriptor->layout->layout;
    for (VkDescriptorPool p : d->pools) {
        ai.descriptorPool = p;
        if (vkAllocateDescriptorSets(d->device, &ai, &g->set) == VK_SUCCESS) {
            g->pool = p;
            break;
        }
    }
    if (!g->pool) {
        const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1024}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 128},
                                              {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 256}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 256},
                                              {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 64}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 64}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        pi.maxSets = 128;
        pi.poolSizeCount = 6;
        pi.pPoolSizes = sizes;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        if (vkCreateDescriptorPool(d->device, &pi, nullptr, &pool) != VK_SUCCESS) {
            delete g;
            report(d, "cannot create a descriptor pool");
            return nullptr;
        }
        d->pools.push_back(pool);
        ai.descriptorPool = pool;
        if (VkResult r = vkAllocateDescriptorSets(d->device, &ai, &g->set); r != VK_SUCCESS) {
            log_vk("vkAllocateDescriptorSets", r);
            delete g;
            return nullptr;
        }
        g->pool = pool;
    }
    std::vector<VkDescriptorBufferInfo> infos(descriptor->entryCount);
    std::vector<VkDescriptorImageInfo> images(descriptor->entryCount);
    std::vector<VkWriteDescriptorSet> writes(descriptor->entryCount);
    for (std::size_t i = 0; i < descriptor->entryCount; ++i) {
        const WGPUBindGroupEntry &e = descriptor->entries[i];
        writes[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = g->set;
        writes[i].dstBinding = e.binding;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = descriptor->layout->types[e.binding];
        if (e.textureView) {
            images[i].imageView = e.textureView->view;
            images[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            writes[i].pImageInfo = &images[i];
        } else {
            infos[i].buffer = e.buffer->buffer;
            infos[i].offset = e.offset;
            infos[i].range = e.size == WGPU_WHOLE_SIZE ? VK_WHOLE_SIZE : e.size;
            writes[i].pBufferInfo = &infos[i];
        }
    }
    vkUpdateDescriptorSets(d->device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
    return g;
}

void wgpuBindGroupRelease(WGPUBindGroup g) {
    if (!g) return;
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    VkDevice device = g->device->device;
    const VkDescriptorPool pool = g->pool;
    const VkDescriptorSet set = g->set;
    bury(g->device, [device, pool, set] { vkFreeDescriptorSets(device, pool, 1, &set); });
    delete g;
}

WGPUShaderModule wgpuDeviceCreateShaderModule(WGPUDevice d, WGPUShaderModuleDescriptor const *descriptor) {
    for (const WGPUChainedStruct *c = descriptor->nextInChain; c; c = c->next)
        if (c->sType == WGPUSType_ShaderSourceWGSL) {
            auto *m = new WGPUShaderModuleImpl;
            m->hash = wgsl_hash(reinterpret_cast<const WGPUShaderSourceWGSL *>(c)->code);
            return m;
        }
    report(d, "a shader module needs WGSL source");
    return nullptr;
}

void wgpuShaderModuleRelease(WGPUShaderModule m) { delete m; }

WGPUComputePipeline wgpuDeviceCreateComputePipeline(WGPUDevice d, WGPUComputePipelineDescriptor const *descriptor) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    const WGPUComputeState &cs = descriptor->compute;
    const ps2::gs::gpu::vk::SpirvVariant *v = find_variant(cs.module->hash, cs.constants, cs.constantCount);
    if (!v) return nullptr;
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = v->word_count * 4;
    mi.pCode = v->words;
    VkShaderModule module = VK_NULL_HANDLE;
    if (VkResult r = vkCreateShaderModule(d->device, &mi, nullptr, &module); r != VK_SUCCESS) {
        log_vk("vkCreateShaderModule", r);
        return nullptr;
    }
    const std::string entry = str(cs.entryPoint);
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = entry.c_str();
    ci.layout = descriptor->layout->layout;
    if (d->executables) ci.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    auto *p = new WGPUComputePipelineImpl;
    p->device = d;
    p->layout = descriptor->layout->layout;
    p->name = entry;
    VkResult r = VK_ERROR_UNKNOWN;
    on_big_stack([&] { r = vkCreateComputePipelines(d->device, VK_NULL_HANDLE, 1, &ci, nullptr, &p->pipeline); });
    vkDestroyShaderModule(d->device, module, nullptr);
    if (r != VK_SUCCESS) {
        log_vk(("vkCreateComputePipelines (" + entry + ")").c_str(), r);
        delete p;
        return nullptr;
    }
    if (d->executables) report_executables(d, p->pipeline, entry);
    return p;
}

void wgpuComputePipelineRelease(WGPUComputePipeline p) {
    if (!p) return;
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    VkDevice device = p->device->device;
    const VkPipeline pipeline = p->pipeline;
    bury(p->device, [device, pipeline] { vkDestroyPipeline(device, pipeline, nullptr); });
    delete p;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Commands

WGPUCommandEncoder wgpuDeviceCreateCommandEncoder(WGPUDevice d, WGPUCommandEncoderDescriptor const *) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    auto *e = new WGPUCommandEncoderImpl;
    e->device = d;
    e->cmd = begin_commands(d);
    time_begin(d, e->cmd);
    return e;
}

void wgpuCommandEncoderRelease(WGPUCommandEncoder e) { delete e; }

WGPUComputePassEncoder wgpuCommandEncoderBeginComputePass(WGPUCommandEncoder e, WGPUComputePassDescriptor const *) {
    auto *p = new WGPUComputePassEncoderImpl;
    p->encoder = e;
    return p;
}

void wgpuComputePassEncoderSetPipeline(WGPUComputePassEncoder p, WGPUComputePipeline pipeline) {
    vkCmdBindPipeline(p->encoder->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->pipeline);
    p->layout = pipeline->layout;
    p->name = pipeline->name.c_str();
}

void wgpuComputePassEncoderSetBindGroup(WGPUComputePassEncoder p, std::uint32_t index, WGPUBindGroup group, std::size_t count, std::uint32_t const *offsets) {
    vkCmdBindDescriptorSets(p->encoder->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, index, 1, &group->set, static_cast<std::uint32_t>(count), offsets);
}

void wgpuComputePassEncoderDispatchWorkgroups(WGPUComputePassEncoder p, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    if (!x || !y || !z) return;
    vkCmdDispatch(p->encoder->cmd, x, y, z);
    // WebGPU: each dispatch sees what the one before it wrote. The hardware path's "decode" dispatches are the exception: they only
    // read video memory and write disjoint ranges of the decoded-texture buffer, which no other decode reads, and the render pass that
    // consumes them opens with a full barrier (wgpuCommandEncoderBeginRenderPass). Skipping their barriers is worth ~55 barriers a
    // fight frame on the console (handoff/RENDER_ENGINE_PERFORMANCE.md). Any new pipeline that reads g_decoded must not be named here.
    if (std::strcmp(p->name, "decode") != 0)
        dispatch_barrier(p->encoder->cmd);
    time_after(p->encoder->device, p->encoder->cmd, p->name);
}

void wgpuComputePassEncoderEnd(WGPUComputePassEncoder) {}
void wgpuComputePassEncoderRelease(WGPUComputePassEncoder p) { delete p; }

void wgpuCommandEncoderCopyBufferToBuffer(WGPUCommandEncoder e, WGPUBuffer source, std::uint64_t source_offset, WGPUBuffer destination,
                                          std::uint64_t destination_offset, std::uint64_t size) {
    if (!size) return;
    VkBufferCopy region{source_offset, destination_offset, size};
    vkCmdCopyBuffer(e->cmd, source->buffer, destination->buffer, 1, &region);
    dispatch_barrier(e->cmd);
    time_after(e->device, e->cmd, "copy");
}

WGPUCommandBuffer wgpuCommandEncoderFinish(WGPUCommandEncoder e, WGPUCommandBufferDescriptor const *) {
    host_barrier(e->cmd);
    vkEndCommandBuffer(e->cmd);
    auto *c = new WGPUCommandBufferImpl;
    c->device = e->device;
    c->cmd = e->cmd;
    e->cmd = VK_NULL_HANDLE;
    return c;
}

void wgpuCommandBufferRelease(WGPUCommandBuffer c) { delete c; }

void wgpuQueueSubmit(WGPUQueue queue, std::size_t count, WGPUCommandBuffer const *commands) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    std::vector<VkCommandBuffer> list;
    for (std::size_t i = 0; i < count; ++i) list.push_back(commands[i]->cmd);
    submit(queue->device, list);
}

WGPUFuture wgpuQueueOnSubmittedWorkDone(WGPUQueue queue, WGPUQueueWorkDoneCallbackInfo info) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    WGPUDevice d = queue->device;
    submit(d, {});
    d->work_done.push_back(WorkDone{d->submitted, info});
    return WGPUFuture{1};
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Textures, render pipelines and render passes (the hardware path)

namespace {

VkFormat vk_format(WGPUTextureFormat f) {
    switch (f) {
    case WGPUTextureFormat_RGBA8Unorm: return VK_FORMAT_R8G8B8A8_UNORM;
    case WGPUTextureFormat_BGRA8Unorm: return VK_FORMAT_B8G8R8A8_UNORM;
    case WGPUTextureFormat_R32Uint: return VK_FORMAT_R32_UINT;
    case WGPUTextureFormat_Depth32Float: return VK_FORMAT_D32_SFLOAT;
    default: return VK_FORMAT_UNDEFINED;
    }
}

VkCompareOp vk_compare(WGPUCompareFunction c) {
    switch (c) {
    case WGPUCompareFunction_Never: return VK_COMPARE_OP_NEVER;
    case WGPUCompareFunction_Less: return VK_COMPARE_OP_LESS;
    case WGPUCompareFunction_Equal: return VK_COMPARE_OP_EQUAL;
    case WGPUCompareFunction_LessEqual: return VK_COMPARE_OP_LESS_OR_EQUAL;
    case WGPUCompareFunction_Greater: return VK_COMPARE_OP_GREATER;
    case WGPUCompareFunction_NotEqual: return VK_COMPARE_OP_NOT_EQUAL;
    case WGPUCompareFunction_GreaterEqual: return VK_COMPARE_OP_GREATER_OR_EQUAL;
    default: return VK_COMPARE_OP_ALWAYS;
    }
}

VkBlendFactor vk_blend_factor(WGPUBlendFactor f) {
    switch (f) {
    case WGPUBlendFactor_Zero: return VK_BLEND_FACTOR_ZERO;
    case WGPUBlendFactor_One: return VK_BLEND_FACTOR_ONE;
    case WGPUBlendFactor_Src: return VK_BLEND_FACTOR_SRC_COLOR;
    case WGPUBlendFactor_OneMinusSrc: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case WGPUBlendFactor_SrcAlpha: return VK_BLEND_FACTOR_SRC_ALPHA;
    case WGPUBlendFactor_OneMinusSrcAlpha: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case WGPUBlendFactor_Dst: return VK_BLEND_FACTOR_DST_COLOR;
    case WGPUBlendFactor_OneMinusDst: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case WGPUBlendFactor_DstAlpha: return VK_BLEND_FACTOR_DST_ALPHA;
    case WGPUBlendFactor_OneMinusDstAlpha: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case WGPUBlendFactor_Constant: return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case WGPUBlendFactor_OneMinusConstant: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case WGPUBlendFactor_Src1Alpha: return VK_BLEND_FACTOR_SRC1_ALPHA;
    case WGPUBlendFactor_OneMinusSrc1Alpha: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    default: return VK_BLEND_FACTOR_ONE;
    }
}

VkBlendOp vk_blend_op(WGPUBlendOperation o) {
    switch (o) {
    case WGPUBlendOperation_Subtract: return VK_BLEND_OP_SUBTRACT;
    case WGPUBlendOperation_ReverseSubtract: return VK_BLEND_OP_REVERSE_SUBTRACT;
    case WGPUBlendOperation_Min: return VK_BLEND_OP_MIN;
    case WGPUBlendOperation_Max: return VK_BLEND_OP_MAX;
    default: return VK_BLEND_OP_ADD;
    }
}

// Images live in the GENERAL layout: storage, sampled, colour and depth attachment alike, so a pass needs no layout changes
void image_barrier_general(VkCommandBuffer cmd, VkImage image, bool depth) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {static_cast<VkImageAspectFlags>(depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
}

}  // namespace

WGPUTexture wgpuDeviceCreateTexture(WGPUDevice d, WGPUTextureDescriptor const *descriptor) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    const VkFormat format = vk_format(descriptor->format);
    if (format == VK_FORMAT_UNDEFINED || descriptor->dimension != WGPUTextureDimension_2D) {
        report(d, "unsupported texture format or dimension");
        return nullptr;
    }
    auto *t = new WGPUTextureImpl;
    t->device = d;
    t->format = format;
    t->width = descriptor->size.width;
    t->height = descriptor->size.height;
    t->depth = format == VK_FORMAT_D32_SFLOAT;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = format;
    ci.extent = {t->width, t->height, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    const WGPUTextureUsage u = descriptor->usage;
    if (u & WGPUTextureUsage_RenderAttachment) ci.usage |= t->depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (u & WGPUTextureUsage_StorageBinding) ci.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    if (u & WGPUTextureUsage_TextureBinding) ci.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (u & WGPUTextureUsage_CopySrc) ci.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (u & WGPUTextureUsage_CopyDst) ci.usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (VkResult r = vkCreateImage(d->device, &ci, nullptr, &t->image); r != VK_SUCCESS) {
        log_vk("vkCreateImage", r);
        delete t;
        return nullptr;
    }
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(d->device, t->image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memory_type(d, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(d->device, &ai, nullptr, &t->memory) != VK_SUCCESS) {
        vkDestroyImage(d->device, t->image, nullptr);
        delete t;
        report(d, "no memory for a texture");
        return nullptr;
    }
    vkBindImageMemory(d->device, t->image, t->memory, 0);
    image_barrier_general(upload_commands(d), t->image, t->depth);
    return t;
}

void wgpuTextureRelease(WGPUTexture t) {
    if (!t) return;
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    if (t->borrowed) {  // a swap chain image: the swap chain destroys it when it is made again
        delete t;
        return;
    }
    VkDevice device = t->device->device;
    const VkImage image = t->image;
    const VkDeviceMemory memory = t->memory;
    bury(t->device, [device, image, memory] {
        vkDestroyImage(device, image, nullptr);
        vkFreeMemory(device, memory, nullptr);
    });
    delete t;
}

WGPUTextureView wgpuTextureCreateView(WGPUTexture t, WGPUTextureViewDescriptor const *) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    auto *v = new WGPUTextureViewImpl;
    v->device = t->device;
    v->texture = t;
    VkImageViewCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ci.image = t->image;
    ci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ci.format = t->format;
    ci.subresourceRange = {static_cast<VkImageAspectFlags>(t->depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
    if (VkResult r = vkCreateImageView(t->device->device, &ci, nullptr, &v->view); r != VK_SUCCESS) {
        log_vk("vkCreateImageView", r);
        delete v;
        return nullptr;
    }
    return v;
}

void wgpuTextureViewRelease(WGPUTextureView v) {
    if (!v) return;
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    VkDevice device = v->device->device;
    const VkImageView view = v->view;
    bury(v->device, [device, view] { vkDestroyImageView(device, view, nullptr); });
    delete v;
}

WGPURenderPipeline wgpuDeviceCreateRenderPipeline(WGPUDevice d, WGPURenderPipelineDescriptor const *descriptor) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    if (!d->adapter->dynamic_rendering) {
        report(d, "render pipelines need Vulkan 1.3 dynamic rendering");
        return nullptr;
    }
    const ps2::gs::gpu::vk::SpirvVariant *v = find_variant(descriptor->vertex.module->hash, nullptr, 0);
    if (!v) return nullptr;
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = v->word_count * 4;
    mi.pCode = v->words;
    VkShaderModule module = VK_NULL_HANDLE;
    if (VkResult r = vkCreateShaderModule(d->device, &mi, nullptr, &module); r != VK_SUCCESS) {
        log_vk("vkCreateShaderModule", r);
        return nullptr;
    }
    const std::string vs = str(descriptor->vertex.entryPoint);
    const std::string fs = descriptor->fragment ? str(descriptor->fragment->entryPoint) : std::string();
    VkPipelineShaderStageCreateInfo stages[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = module;
    stages[0].pName = vs.c_str();
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = module;
    stages[1].pName = fs.c_str();
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    switch (descriptor->primitive.topology) {
    case WGPUPrimitiveTopology_PointList: assembly.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST; break;
    case WGPUPrimitiveTopology_LineList: assembly.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; break;
    case WGPUPrimitiveTopology_LineStrip: assembly.topology = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP; break;
    case WGPUPrimitiveTopology_TriangleStrip: assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; break;
    default: assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; break;
    }
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = descriptor->primitive.cullMode == WGPUCullMode_Front ? VK_CULL_MODE_FRONT_BIT
                      : descriptor->primitive.cullMode == WGPUCullMode_Back ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
    raster.frontFace = descriptor->primitive.frontFace == WGPUFrontFace_CW ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    if (descriptor->depthStencil) {
        depth.depthTestEnable = VK_TRUE;
        depth.depthWriteEnable = descriptor->depthStencil->depthWriteEnabled == WGPUOptionalBool_True;
        depth.depthCompareOp = vk_compare(descriptor->depthStencil->depthCompare);
        rendering.depthAttachmentFormat = vk_format(descriptor->depthStencil->format);
    }
    std::vector<VkPipelineColorBlendAttachmentState> blends;
    std::vector<VkFormat> formats;
    if (descriptor->fragment)
        for (std::size_t i = 0; i < descriptor->fragment->targetCount; ++i) {
            const WGPUColorTargetState &t = descriptor->fragment->targets[i];
            VkPipelineColorBlendAttachmentState b{};
            b.colorWriteMask = static_cast<VkColorComponentFlags>(t.writeMask & 15u);
            if (t.blend) {
                b.blendEnable = VK_TRUE;
                b.srcColorBlendFactor = vk_blend_factor(t.blend->color.srcFactor);
                b.dstColorBlendFactor = vk_blend_factor(t.blend->color.dstFactor);
                b.colorBlendOp = vk_blend_op(t.blend->color.operation);
                b.srcAlphaBlendFactor = vk_blend_factor(t.blend->alpha.srcFactor);
                b.dstAlphaBlendFactor = vk_blend_factor(t.blend->alpha.dstFactor);
                b.alphaBlendOp = vk_blend_op(t.blend->alpha.operation);
            }
            blends.push_back(b);
            formats.push_back(vk_format(t.format));
        }
    rendering.colorAttachmentCount = static_cast<std::uint32_t>(formats.size());
    rendering.pColorAttachmentFormats = formats.data();
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = static_cast<std::uint32_t>(blends.size());
    blend.pAttachments = blends.data();
    const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_BLEND_CONSTANTS};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 3;
    dynamic.pDynamicStates = states;
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.pNext = &rendering;
    ci.stageCount = descriptor->fragment ? 2u : 1u;
    ci.pStages = stages;
    ci.pVertexInputState = &input;
    ci.pInputAssemblyState = &assembly;
    ci.pViewportState = &viewport;
    ci.pRasterizationState = &raster;
    ci.pMultisampleState = &multisample;
    ci.pDepthStencilState = &depth;
    ci.pColorBlendState = &blend;
    ci.pDynamicState = &dynamic;
    ci.layout = descriptor->layout->layout;
    auto *p = new WGPURenderPipelineImpl;
    p->device = d;
    p->layout = descriptor->layout->layout;
    VkResult r = VK_ERROR_UNKNOWN;
    on_big_stack([&] { r = vkCreateGraphicsPipelines(d->device, VK_NULL_HANDLE, 1, &ci, nullptr, &p->pipeline); });
    vkDestroyShaderModule(d->device, module, nullptr);
    if (r != VK_SUCCESS) {
        log_vk(("vkCreateGraphicsPipelines (" + vs + ", " + fs + ")").c_str(), r);
        delete p;
        return nullptr;
    }
    return p;
}

void wgpuRenderPipelineRelease(WGPURenderPipeline p) {
    if (!p) return;
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    VkDevice device = p->device->device;
    const VkPipeline pipeline = p->pipeline;
    bury(p->device, [device, pipeline] { vkDestroyPipeline(device, pipeline, nullptr); });
    delete p;
}

// Not WebGPU: this shim's own call. The area the next render pass draws in.
//
// The hardware path keeps a 2048x2048 colour image and a 2048x2048 depth image (a PS2 framebuffer coordinate maps straight into them),
// but a batch of a Tekken 4 fight draws in a box of a few hundred pixels of that. A render pass loads and stores its whole render area,
// so with the area taken from the attachment the driver moves about 32 MB per pass for a pass that changes about 1 MB. gpu.cpp passes
// the batch's box here; the driver then loads and stores only those tiles. Outside the area the images keep what they had, which is
// exactly what a load and a store of untouched tiles produce.
struct RenderAreaHint {
    bool set = false;
    std::uint32_t x = 0, y = 0, width = 0, height = 0;
};
RenderAreaHint g_area_hint;

extern "C" void wgpuRenderPassSetAreaHint(std::uint32_t x, std::uint32_t y, std::uint32_t width, std::uint32_t height) {
    g_area_hint = {true, x, y, width, height};
}

WGPURenderPassEncoder wgpuCommandEncoderBeginRenderPass(WGPUCommandEncoder e, WGPURenderPassDescriptor const *descriptor) {
    VkCommandBuffer cmd = e->cmd;
    full_barrier(cmd);  // WebGPU: a pass sees everything before it
    std::vector<VkRenderingAttachmentInfo> colors(descriptor->colorAttachmentCount, VkRenderingAttachmentInfo{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO});
    std::uint32_t width = 0, height = 0;
    for (std::size_t i = 0; i < descriptor->colorAttachmentCount; ++i) {
        const WGPURenderPassColorAttachment &a = descriptor->colorAttachments[i];
        colors[i].imageView = a.view->view;
        colors[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        colors[i].loadOp = a.loadOp == WGPULoadOp_Clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        colors[i].storeOp = a.storeOp == WGPUStoreOp_Discard ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
        colors[i].clearValue.color = {{static_cast<float>(a.clearValue.r), static_cast<float>(a.clearValue.g), static_cast<float>(a.clearValue.b), static_cast<float>(a.clearValue.a)}};
        width = a.view->texture->width;
        height = a.view->texture->height;
    }
    VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    if (const WGPURenderPassDepthStencilAttachment *ds = descriptor->depthStencilAttachment) {
        depth.imageView = ds->view->view;
        depth.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        depth.loadOp = ds->depthLoadOp == WGPULoadOp_Clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        depth.storeOp = ds->depthStoreOp == WGPUStoreOp_Discard ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
        depth.clearValue.depthStencil = {ds->depthClearValue, 0};
        ri.pDepthAttachment = &depth;
        if (!width) {
            width = ds->view->texture->width;
            height = ds->view->texture->height;
        }
    }
    ri.renderArea = {{0, 0}, {width, height}};
    if (g_area_hint.set) {
        const std::uint32_t x = std::min(g_area_hint.x, width), y = std::min(g_area_hint.y, height);
        const std::uint32_t w = std::min(g_area_hint.width, width - x), h = std::min(g_area_hint.height, height - y);
        if (w && h) ri.renderArea = {{static_cast<std::int32_t>(x), static_cast<std::int32_t>(y)}, {w, h}};
        g_area_hint.set = false;  // one pass only: a pass without a hint (the blit to the screen) keeps the whole attachment
    }
    ri.layerCount = 1;
    ri.colorAttachmentCount = static_cast<std::uint32_t>(colors.size());
    ri.pColorAttachments = colors.data();
    // PS2_VK_PRESENT=1: a pass that draws into the swap chain image needs it in GENERAL for the pass and back in PRESENT_SRC for the
    // present; the contents are cleared by the pass, so the layout it comes back in never matters.
    VkImage swapchain_image = VK_NULL_HANDLE;
    for (std::size_t i = 0; i < descriptor->colorAttachmentCount; ++i)
        if (descriptor->colorAttachments[i].view->texture->borrowed) swapchain_image = descriptor->colorAttachments[i].view->texture->image;
    if (swapchain_image) swapchain_barrier(cmd, swapchain_image, true);
    vkCmdBeginRendering(cmd, &ri);
    auto *p = new WGPURenderPassEncoderImpl;
    p->encoder = e;
    p->swapchain_image = swapchain_image;
    return p;
}

void wgpuRenderPassEncoderSetViewport(WGPURenderPassEncoder p, float x, float y, float width, float height, float min_depth, float max_depth) {
    const VkViewport v{x, y, width, height, min_depth, max_depth};
    vkCmdSetViewport(p->encoder->cmd, 0, 1, &v);
}

void wgpuRenderPassEncoderSetScissorRect(WGPURenderPassEncoder p, std::uint32_t x, std::uint32_t y, std::uint32_t width, std::uint32_t height) {
    const VkRect2D r{{static_cast<std::int32_t>(x), static_cast<std::int32_t>(y)}, {width, height}};
    vkCmdSetScissor(p->encoder->cmd, 0, 1, &r);
}

void wgpuRenderPassEncoderSetBlendConstant(WGPURenderPassEncoder p, WGPUColor const *color) {
    const float c[4] = {static_cast<float>(color->r), static_cast<float>(color->g), static_cast<float>(color->b), static_cast<float>(color->a)};
    vkCmdSetBlendConstants(p->encoder->cmd, c);
}

void wgpuRenderPassEncoderSetPipeline(WGPURenderPassEncoder p, WGPURenderPipeline pipeline) {
    vkCmdBindPipeline(p->encoder->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline->pipeline);
    p->layout = pipeline->layout;
    for (const WGPURenderPassEncoderImpl::Binding &b : p->pending)
        vkCmdBindDescriptorSets(p->encoder->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p->layout, b.index, 1, &b.group->set, static_cast<std::uint32_t>(b.offsets.size()),
                                b.offsets.data());
    p->pending.clear();
}

void wgpuRenderPassEncoderSetBindGroup(WGPURenderPassEncoder p, std::uint32_t index, WGPUBindGroup group, std::size_t count, std::uint32_t const *offsets) {
    // before any pipeline (gpu.cpp binds group 0 first): the layout of the next pipeline is not known yet, the binding waits for it
    if (!p->layout) {
        p->pending.push_back({index, group, std::vector<std::uint32_t>(offsets, offsets + count)});
        return;
    }
    vkCmdBindDescriptorSets(p->encoder->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p->layout, index, 1, &group->set, static_cast<std::uint32_t>(count), offsets);
}

void wgpuRenderPassEncoderDraw(WGPURenderPassEncoder p, std::uint32_t vertices, std::uint32_t instances, std::uint32_t first_vertex, std::uint32_t first_instance) {
    if (!vertices || !instances) return;
    vkCmdDraw(p->encoder->cmd, vertices, instances, first_vertex, first_instance);
}

void wgpuRenderPassEncoderEnd(WGPURenderPassEncoder p) {
    vkCmdEndRendering(p->encoder->cmd);
    if (p->swapchain_image) {
        swapchain_barrier(p->encoder->cmd, p->swapchain_image, false);  // ready for vkQueuePresentKHR
        p->encoder->device->present_pending = true;                     // the submission that carries this pass signals the present
    }
    full_barrier(p->encoder->cmd);
    time_after(p->encoder->device, p->encoder->cmd, "hw_draw");
}

void wgpuRenderPassEncoderRelease(WGPURenderPassEncoder p) { delete p; }

// ---------------------------------------------------------------------------------------------------------------------------------
// Surfaces. Only the Switch's display is implemented (PS2_VK_PRESENT=1, VK_NN_vi_surface): the renderer's blit draws into a swap
// chain image instead of the picture being read back and handed to SDL. Everywhere else, and without the switch, gpu.cpp does
// without a surface and the window code shows the picture.

struct WGPUSurfaceImpl {
    WGPUInstance instance = nullptr;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    WGPUDevice device = nullptr;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_B8G8R8A8_UNORM;
    VkColorSpaceKHR space = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    std::uint32_t width = 0, height = 0;
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
    std::vector<VkImage> images;
    std::uint32_t index = 0;
    bool acquired = false;
    std::vector<VkSurfaceFormatKHR> offered;  // what the display's surface really offers, from GetCapabilities
};

#ifdef __SWITCH__
// Made again after a resize or VK_ERROR_OUT_OF_DATE_KHR: the old one is kept until the new one exists, then destroyed.
//
// The display's surface is a VK_NN_vi_surface and NVK is strict about what it takes: the first console run failed with
// VK_ERROR_INITIALIZATION_FAILED for a format/transform/composite combination the surface did not really offer, so this walks the
// combinations it says it has and logs the one that worked instead of guessing once.
static bool surface_make_swapchain(WGPUSurface s) {
    WGPUDevice d = s->device;
    if (!d) return false;
    VkSurfaceCapabilitiesKHR caps{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(d->adapter->phys, s->surface, &caps) != VK_SUCCESS) return false;
    VkExtent2D extent{caps.currentExtent.width, caps.currentExtent.height};
    if (extent.width == 0xFFFFFFFFu || extent.width == 0) {
        extent.width = std::clamp(s->width, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(s->height, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    std::uint32_t nf = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(d->adapter->phys, s->surface, &nf, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(nf);
    if (nf) vkGetPhysicalDeviceSurfaceFormatsKHR(d->adapter->phys, s->surface, &nf, formats.data());
    std::uint32_t nm = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(d->adapter->phys, s->surface, &nm, nullptr);
    std::vector<VkPresentModeKHR> modes(nm);
    if (nm) vkGetPhysicalDeviceSurfacePresentModesKHR(d->adapter->phys, s->surface, &nm, modes.data());
    std::string offered;
    for (const VkSurfaceFormatKHR &f : formats) offered += std::string(offered.empty() ? "" : ", ") + std::to_string(static_cast<int>(f.format)) + "/" + std::to_string(static_cast<int>(f.colorSpace));
    std::string mode_names;
    for (VkPresentModeKHR m : modes) mode_names += std::string(mode_names.empty() ? "" : ", ") + std::to_string(static_cast<int>(m));
    std::fprintf(stderr, "[present] surface: %ux%u, images %u..%u, alpha 0x%x, transform %d (of 0x%x), usage 0x%x, formats [%s], modes [%s]\n", extent.width,
                 extent.height, caps.minImageCount, caps.maxImageCount, caps.supportedCompositeAlpha, static_cast<int>(caps.currentTransform),
                 caps.supportedTransforms, caps.supportedUsageFlags, offered.c_str(), mode_names.c_str());
    const std::uint32_t count = std::clamp<std::uint32_t>(3, caps.minImageCount, caps.maxImageCount ? caps.maxImageCount : 3);
    // everything the surface says it can do, in the order we would like: the format gpu.cpp picked first, then the others it offered
    std::vector<VkSurfaceFormatKHR> want;
    for (const VkSurfaceFormatKHR &f : formats)
        if (f.format == s->format) want.push_back(f);
    for (const VkSurfaceFormatKHR &f : formats) want.push_back(f);
    if (want.empty()) want.push_back({s->format, s->space});
    VkCompositeAlphaFlagBitsKHR alphas[4];
    std::size_t alpha_count = 0;
    for (const VkCompositeAlphaFlagBitsKHR a : {VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
                                                VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR})
        if (caps.supportedCompositeAlpha & a) alphas[alpha_count++] = a;
    if (!alpha_count) alphas[alpha_count++] = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    VkSurfaceTransformFlagBitsKHR transforms[2] = {caps.currentTransform, VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR};
    VkPresentModeKHR wanted_modes[3] = {s->mode, VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR};
    int attempts = 0, failures[8] = {};
    int failure_count = 0;
    for (const VkSurfaceTransformFlagBitsKHR transform : transforms) {
        if (!(caps.supportedTransforms & transform)) continue;
        for (const VkSurfaceFormatKHR &f : want) {
            if (attempts > 40) break;
            for (std::size_t a = 0; a < alpha_count; ++a) {
                for (const VkPresentModeKHR mode : wanted_modes) {
                    bool supported = false;
                    for (VkPresentModeKHR m : modes) supported |= m == mode;
                    if (!supported) continue;
                    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
                    ci.surface = s->surface;
                    ci.minImageCount = count;
                    ci.imageFormat = f.format;
                    ci.imageColorSpace = f.colorSpace;
                    ci.imageExtent = extent;
                    ci.imageArrayLayers = 1;
                    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
                    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
                    ci.preTransform = transform;
                    ci.compositeAlpha = alphas[a];
                    ci.presentMode = mode;
                    ci.clipped = VK_TRUE;
                    ci.oldSwapchain = s->swapchain;
                    VkSwapchainKHR fresh = VK_NULL_HANDLE;
                    ++attempts;
                    const VkResult r = vkCreateSwapchainKHR(d->device, &ci, nullptr, &fresh);
                    if (r != VK_SUCCESS) {
                        if (failure_count < 8) failures[failure_count++] = static_cast<int>(r);
                        continue;
                    }
                    if (s->swapchain) vkDestroySwapchainKHR(d->device, s->swapchain, nullptr);
                    s->swapchain = fresh;
                    s->format = f.format;
                    s->space = f.colorSpace;
                    s->mode = mode;
                    std::uint32_t n = 0;
                    vkGetSwapchainImagesKHR(d->device, s->swapchain, &n, nullptr);
                    s->images.resize(n);
                    if (n) vkGetSwapchainImagesKHR(d->device, s->swapchain, &n, s->images.data());
                    s->width = extent.width;
                    s->height = extent.height;
                    s->acquired = false;
                    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
                    if (!d->present_signal) vkCreateSemaphore(d->device, &si, nullptr, &d->present_signal);
                    if (!d->present_wait) vkCreateSemaphore(d->device, &si, nullptr, &d->present_wait);
                    std::fprintf(stderr, "[present] swap chain: %ux%u, %u images, format %d, mode %d, transform %d, alpha 0x%x (after %d tries)\n", extent.width,
                                 extent.height, n, static_cast<int>(f.format), static_cast<int>(mode), static_cast<int>(transform), alphas[a], attempts);
                    return true;
                }
            }
        }
    }
    std::fprintf(stderr, "[present] no swap chain: %d combinations tried, results", attempts);
    for (int i = 0; i < failure_count; ++i) std::fprintf(stderr, " %d", failures[i]);
    std::fprintf(stderr, "\n");
    return false;
}

// gpu.cpp asks after wgpuSurfaceConfigure whether presenting can work at all: a surface without a swap chain would mean a black screen.
extern "C" bool wgpuSurfaceHasSwapchain(WGPUSurface s) { return s && s->swapchain; }
#endif

// gpu.cpp's own call (not WebGPU): a surface on the Switch's display, from libnx's default nwindow.
extern "C" WGPUSurface wgpuCreateViSurface(WGPUInstance instance, void *window) {
#ifdef __SWITCH__
    if (!vi_present() || !instance) return nullptr;
    VkViSurfaceCreateInfoNN ci{VK_STRUCTURE_TYPE_VI_SURFACE_CREATE_INFO_NN};
    ci.window = window ? window : nwindowGetDefault();
    auto *s = new WGPUSurfaceImpl;
    s->instance = instance;
    if (VkResult r = vkCreateViSurfaceNN(instance->instance, &ci, nullptr, &s->surface); r != VK_SUCCESS) {
        log_vk("vkCreateViSurfaceNN", r);
        delete s;
        return nullptr;
    }
    std::fprintf(stderr, "[present] a Vulkan surface on the display (VK_NN_vi_surface)\n");
    return s;
#else
    (void)instance;
    (void)window;
    return nullptr;
#endif
}

WGPUQuerySet wgpuDeviceCreateQuerySet(WGPUDevice, WGPUQuerySetDescriptor const *) { return nullptr; }
void wgpuCommandEncoderResolveQuerySet(WGPUCommandEncoder, WGPUQuerySet, std::uint32_t, std::uint32_t, WGPUBuffer, std::uint64_t) {}
WGPUSurface wgpuInstanceCreateSurface(WGPUInstance, WGPUSurfaceDescriptor const *) { return nullptr; }

void wgpuSurfaceRelease(WGPUSurface s) {
    if (!s) return;
    if (s->device) {
        if (s->swapchain) vkDeviceWaitIdle(s->device->device);
        if (s->swapchain) vkDestroySwapchainKHR(s->device->device, s->swapchain, nullptr);
    }
#ifdef __SWITCH__
    if (s->surface) vkDestroySurfaceKHR(s->instance->instance, s->surface, nullptr);
#else
    if (s->surface) vkDestroySurfaceKHR(s->instance->instance, s->surface, nullptr);
#endif
    delete s;
}

WGPUStatus wgpuSurfaceGetCapabilities(WGPUSurface s, WGPUAdapter adapter, WGPUSurfaceCapabilities *caps) {
    if (!s || !s->surface || !caps) return WGPUStatus_Error;
#ifdef __SWITCH__
    VkSurfaceCapabilitiesKHR sc{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(adapter->phys, s->surface, &sc) != VK_SUCCESS) return WGPUStatus_Error;
    std::uint32_t n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(adapter->phys, s->surface, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(n);
    if (n) vkGetPhysicalDeviceSurfaceFormatsKHR(adapter->phys, s->surface, &n, formats.data());
    s->offered = formats;
    // The blit can only write 8-bit RGBA in either byte order, so offer those the surface really has, unorm first (srgb is a different
    // VkFormat and the pipeline has to be built for exactly the one the swap chain uses).
    std::vector<WGPUTextureFormat> mappable;
    for (const VkFormat f : {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_B8G8R8A8_SRGB})
        for (const VkSurfaceFormatKHR &o : formats)
            if (o.format == f && o.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                mappable.push_back(f == VK_FORMAT_R8G8B8A8_UNORM   ? WGPUTextureFormat_RGBA8Unorm
                                   : f == VK_FORMAT_B8G8R8A8_UNORM ? WGPUTextureFormat_BGRA8Unorm
                                   : f == VK_FORMAT_R8G8B8A8_SRGB  ? WGPUTextureFormat_RGBA8UnormSrgb
                                                                   : WGPUTextureFormat_BGRA8UnormSrgb);
                if (mappable.size() == 1) {  // the format the swap chain will use unless gpu.cpp asks for another one it was offered
                    s->format = f;
                    s->space = o.colorSpace;
                }
            }
    if (mappable.empty()) {  // the display is not 8-bit RGBA at all: nothing this renderer can blit into
        std::fprintf(stderr, "[present] the surface offers no 8-bit RGBA format: showing the picture through SDL\n");
        return WGPUStatus_Error;
    }
    std::uint32_t m = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(adapter->phys, s->surface, &m, nullptr);
    std::vector<VkPresentModeKHR> modes(m);
    if (m) vkGetPhysicalDeviceSurfacePresentModesKHR(adapter->phys, s->surface, &m, modes.data());
    // gpu.cpp picks the first format it likes and fifo unless immediate or mailbox is offered. Only fifo is offered here: the display
    // locks the picture to the screen's refresh, which a 60 Hz game wants anyway (a drop to 30 is then even, not tearing).
    auto *format_list = static_cast<WGPUTextureFormat *>(std::malloc(sizeof(WGPUTextureFormat) * mappable.size()));
    for (std::size_t i = 0; i < mappable.size(); ++i) format_list[i] = mappable[i];
    auto *present_modes = static_cast<WGPUPresentMode *>(std::malloc(sizeof(WGPUPresentMode)));
    present_modes[0] = WGPUPresentMode_Fifo;
    auto *alpha = static_cast<WGPUCompositeAlphaMode *>(std::malloc(sizeof(WGPUCompositeAlphaMode)));
    alpha[0] = WGPUCompositeAlphaMode_Auto;
    caps->usages = WGPUTextureUsage_RenderAttachment;
    caps->formatCount = mappable.size();
    caps->formats = format_list;
    caps->presentModeCount = 1;
    caps->presentModes = present_modes;
    caps->alphaModeCount = 1;
    caps->alphaModes = alpha;
    (void)sc;
    (void)modes;
    return WGPUStatus_Success;
#else
    (void)adapter;
    return WGPUStatus_Error;
#endif
}

void wgpuSurfaceCapabilitiesFreeMembers(WGPUSurfaceCapabilities caps) {
    std::free(const_cast<WGPUTextureFormat *>(caps.formats));
    std::free(const_cast<WGPUPresentMode *>(caps.presentModes));
    std::free(const_cast<WGPUCompositeAlphaMode *>(caps.alphaModes));
}

void wgpuSurfaceConfigure(WGPUSurface s, WGPUSurfaceConfiguration const *config) {
    if (!s || !s->surface || !config || !config->device) return;
    s->device = config->device;  // the swap chain is made on it - without this the surface is configured and nothing happens
    // pick the format the surface really offers: the blit pipeline is built for what GetCapabilities reported, and the swap chain must
    // use the same one, or the render pass and the pipeline disagree
    const VkFormat want = vk_format(config->format);
    bool offered = false;
    for (const VkSurfaceFormatKHR &f : s->offered) offered |= f.format == want;
    if (offered) {
        s->format = want;
        for (const VkSurfaceFormatKHR &f : s->offered)
            if (f.format == want) s->space = f.colorSpace;
    } else {
        std::fprintf(stderr, "[present] the surface does not offer format %d; using what it offered instead\n", static_cast<int>(want));
    }
    s->width = config->width;
    s->height = config->height;
    s->mode = config->presentMode == WGPUPresentMode_Immediate    ? VK_PRESENT_MODE_IMMEDIATE_KHR
              : config->presentMode == WGPUPresentMode_Mailbox   ? VK_PRESENT_MODE_MAILBOX_KHR
              : config->presentMode == WGPUPresentMode_FifoRelaxed ? VK_PRESENT_MODE_FIFO_RELAXED_KHR
                                                                  : VK_PRESENT_MODE_FIFO_KHR;
#ifdef __SWITCH__
    surface_make_swapchain(s);
#endif
}

void wgpuSurfaceGetCurrentTexture(WGPUSurface s, WGPUSurfaceTexture *texture) {
    texture->texture = nullptr;
    texture->status = WGPUSurfaceGetCurrentTextureStatus_Error;
    if (!s || !s->swapchain) return;
#ifdef __SWITCH__
    WGPUDevice d = s->device;
    if (!d) return;
    if (!d->present_wait) {
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vkCreateSemaphore(d->device, &si, nullptr, &d->present_wait);
        if (!d->present_wait) return;
    }
    VkResult r = vkAcquireNextImageKHR(d->device, s->swapchain, UINT64_MAX, d->present_wait, VK_NULL_HANDLE, &s->index);
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) {
        if (!surface_make_swapchain(s)) return;
        r = vkAcquireNextImageKHR(d->device, s->swapchain, UINT64_MAX, d->present_wait, VK_NULL_HANDLE, &s->index);
    }
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
        log_vk("vkAcquireNextImageKHR", r);
        return;
    }
    if (s->index >= s->images.size()) return;
    auto *t = new WGPUTextureImpl;
    t->device = d;
    t->image = s->images[s->index];
    t->format = s->format;
    t->width = s->width;
    t->height = s->height;
    t->borrowed = true;  // the swap chain owns it
    s->acquired = true;
    texture->texture = t;
    texture->status = WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal;
#endif
}

WGPUStatus wgpuSurfacePresent(WGPUSurface s) {
    if (!s || !s->swapchain || !s->acquired) return WGPUStatus_Error;
#ifdef __SWITCH__
    WGPUDevice d = s->device;
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    if (d->present_signalled && d->present_signal) {
        pi.waitSemaphoreCount = 1;  // the blit is drawn before the picture goes to the screen
        pi.pWaitSemaphores = &d->present_signal;
    }
    pi.swapchainCount = 1;
    pi.pSwapchains = &s->swapchain;
    pi.pImageIndices = &s->index;
    VkResult r = vkQueuePresentKHR(d->queue, &pi);
    s->acquired = false;
    d->present_signalled = false;
    d->present_wait = VK_NULL_HANDLE;
    d->present_signal = VK_NULL_HANDLE;  // a binary semaphore is used once; the surface makes the next two
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) {
        surface_make_swapchain(s);
        return WGPUStatus_Success;
    }
    if (r != VK_SUCCESS) {
        log_vk("vkQueuePresentKHR", r);
        return WGPUStatus_Error;
    }
    return WGPUStatus_Success;
#else
    return WGPUStatus_Error;
#endif
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The calls of upstream's card path (hwdraw.cpp, hwcache.cpp: PS2_GPU_HW=1, off by default) and of wgpu-native's extras that gpu.cpp
// makes. This layer does not do the card path: what it needs is answered so that the program links, and the card path finds no
// feature it wants and stays off. CreateShaderModuleTrusted is the ordinary module (nothing here adds bounds checks anyway).
WGPUShaderModule wgpuDeviceCreateShaderModuleTrusted(WGPUDevice d, WGPUShaderModuleDescriptor const *descriptor, WGPUShaderRuntimeChecks) {
    return wgpuDeviceCreateShaderModule(d, descriptor);
}

void *wgpuBufferGetMappedRange(WGPUBuffer b, std::size_t offset, std::size_t size) {
    return const_cast<void *>(wgpuBufferGetConstMappedRange(b, offset, size));
}

WGPUBool wgpuDeviceHasFeature(WGPUDevice, WGPUFeatureName) { return 0; }

void wgpuDevicePushErrorScope(WGPUDevice, WGPUErrorFilter) {}

WGPUFuture wgpuDevicePopErrorScope(WGPUDevice, WGPUPopErrorScopeCallbackInfo info) {
    if (info.callback) info.callback(WGPUPopErrorScopeStatus_Success, WGPUErrorType_NoError, WGPUStringView{nullptr, 0}, info.userdata1, info.userdata2);
    return WGPUFuture{1};
}

void wgpuGenerateReport(WGPUInstance, WGPUGlobalReport *report) {
    if (report) std::memset(report, 0, sizeof *report);
}

WGPUBindGroupLayout wgpuComputePipelineGetBindGroupLayout(WGPUComputePipeline, std::uint32_t) {
    std::fprintf(stderr, "[vulkan] wgpuComputePipelineGetBindGroupLayout is not supported here (the card path, PS2_GPU_HW)\n");
    return nullptr;
}

void wgpuCommandEncoderCopyTextureToTexture(WGPUCommandEncoder, WGPUTexelCopyTextureInfo const *, WGPUTexelCopyTextureInfo const *, WGPUExtent3D const *) {
    std::fprintf(stderr, "[vulkan] wgpuCommandEncoderCopyTextureToTexture is not supported here (the card path, PS2_GPU_HW)\n");
}

// HCTP NX: two calls the current renderer makes that this layer did not provide yet (link errors on the Switch).
WGPUStatus wgpuDeviceGetLimits(WGPUDevice, WGPULimits *) {
    return WGPUStatus_Error;  // callers fall back to their defaults (max_texture_dim: 8192, within the Tegra X1's limits)
}

void wgpuCommandEncoderCopyTextureToBuffer(WGPUCommandEncoder, WGPUTexelCopyTextureInfo const *, WGPUTexelCopyBufferInfo const *, WGPUExtent3D const *) {
    std::fprintf(stderr, "[vulkan] wgpuCommandEncoderCopyTextureToBuffer is not supported here (GPU profiling readback only)\n");
}

void wgpuRenderPassEncoderSetVertexBuffer(WGPURenderPassEncoder, std::uint32_t, WGPUBuffer, std::uint64_t, std::uint64_t) {
    std::fprintf(stderr, "[vulkan] wgpuRenderPassEncoderSetVertexBuffer is not supported here (the card path, PS2_GPU_HW)\n");
}

}  // extern "C"
