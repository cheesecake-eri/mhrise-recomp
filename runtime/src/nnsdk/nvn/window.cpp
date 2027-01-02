// nvnWindow*: la ventana NVN es un swapchain de Vulkan sobre la ventana de la APK. Las texturas
// de la ventana del juego (1280x720) son nuestras; al presentar se copian a la imagen del swapchain.
// Primer paso: se presenta el último ClearColor que el juego hizo sobre la textura.

#ifdef __ANDROID__
#include <android/native_window.h>
#else
#include <SDL3/SDL_vulkan.h>
#endif
#include <dlfcn.h>
#include <pthread.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstring>
#include <iterator>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "nnsdk/nvn/commands.h"
#include "nnsdk/nvn/driver.h"
#include "nnsdk/nvn/flags.h"
#include "nnsdk/nvn/frame_probe.h"
#include "nnsdk/nvn/fsr.h"
#include "nnsdk/nvn/hud.h"
#include "nnsdk/nvn/lsfg/framegen.h"
#include "nnsdk/nvn/nvn.h"
#include "nnsdk/nvn/objects.h"
#include "nnsdk/runtime.h"

namespace {

// NVNwindowBuilder es opaco; solo guardamos lo que necesitamos.
struct WindowBuilder {
    void* device;
    void* native_window;
    int present_interval;
    int texture_count;
    void* const* textures;
};

// Varios juegos de command buffer, fence y semáforos: con uno, presentar el frame N esperaba a que la GPU
// acabara el N-1 (CPU y GPU por turnos: la GPU al 66 % y 22 fps en la fábrica).
constexpr int kPresentSlots = 3;
struct PresentSlot {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkSemaphore acquired = VK_NULL_HANDLE, rendered = VK_NULL_HANDLE;
    VkFence done = VK_NULL_HANDLE;
    VkQueryPool stamps = VK_NULL_HANDLE;  // (perf_stats) a timestamp at each end of cmd: frame_probe.h
    bool stamped = false;
    uint64_t frame = 0;  // (whose picture: the stamps')
};
struct Presenter {
    VkCommandPool pool = VK_NULL_HANDLE;
    PresentSlot slots[kPresentSlots];
    int next = 0;
};

Presenter g_presenter;
// Un present cada vez (g_presenter, su pool y el ritmo). No es el del ejecutor: esperar al fence de hace
// kPresentSlots frames o a una imagen del swapchain no para a los hilos del juego ni a una reproducción.
std::mutex g_present_mutex;

// The swapchain's short side at most (see create_swapchain)
constexpr uint32_t kMaxShortSide = 1080;

#ifndef __ANDROID__
// Linux: the window's size in pixels, as the loader's SDL window last said it (NnsdkWindow::size)
VkExtent2D window_size() {
    const uint64_t size = nnsdk::host().window_state->size.load(std::memory_order_acquire);
    return {static_cast<uint32_t>(size), static_cast<uint32_t>(size >> 32)};
}
#endif

bool create_swapchain(nvn::Window& w) {
    nvn::VkContext* c = nvn::vk();
    if (!c) return false;
#ifdef __ANDROID__
    VkAndroidSurfaceCreateInfoKHR sci{VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR};
    sci.window = static_cast<ANativeWindow*>(w.native_window);
    if (VkResult r = vkCreateAndroidSurfaceKHR(c->instance, &sci, nullptr, &w.surface); r != VK_SUCCESS) {
        NVN_LOG("vkCreateAndroidSurfaceKHR: %s\n", nvn::vk_result_name(r));
        return false;
    }
#else
    if (!SDL_Vulkan_CreateSurface(static_cast<SDL_Window*>(w.native_window), c->instance, nullptr, &w.surface)) {
        NVN_LOG("SDL_Vulkan_CreateSurface: %s\n", SDL_GetError());
        return false;
    }
#endif
    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(c->gpu, w.surface, &caps);
    uint32_t count = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(c->gpu, w.surface, &count, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(c->gpu, w.surface, &count, formats.data());
    VkSurfaceFormatKHR format = formats[0];
    for (const VkSurfaceFormatKHR& f : formats)
        if (f.format == VK_FORMAT_R8G8B8A8_UNORM) format = f;

    // La pantalla de la Flip es vertical de fábrica (1080x1920) y Android la usa girada: el surface
    // da el tamaño ya en horizontal (1920x1080) con una rotación de 90°. Pretransformar obligaría a
    // dibujar girado (el blit no puede), así que se pide sin transformar y la gira el compositor.
    w.extent = caps.currentExtent;
#ifndef __ANDROID__
    if (w.extent.width == UINT32_MAX) w.extent = window_size();  // Wayland: the swapchain sets it
#endif
    // The picture is at most 1080 lines on its short side: the game renders 720p, and past 1080 FSR, the filter, the
    // letterbox clear and the copy to the swapchain only cost more (1440p is 1.8 times the pixels of 1080p for the same
    // picture). Android gives the window a buffer of this size and scales it to the screen in the display hardware
    // (SurfaceFlinger: the swapchain asks for scale-to-window), at no GPU cost. The window's shape is kept, so nothing
    // stretches. <data>/full_res_swapchain: the screen's own size, as before.
    if (const uint32_t short_side = std::min(w.extent.width, w.extent.height);
        short_side > kMaxShortSide && w.extent.width != UINT32_MAX && !NVN_FLAG("full_res_swapchain")) {
        const double k = static_cast<double>(kMaxShortSide) / short_side;
        VkExtent2D e{static_cast<uint32_t>(std::lround(w.extent.width * k)) & ~1u,
                     static_cast<uint32_t>(std::lround(w.extent.height * k)) & ~1u};
        e.width = std::clamp(e.width, caps.minImageExtent.width, caps.maxImageExtent.width);
        e.height = std::clamp(e.height, caps.minImageExtent.height, caps.maxImageExtent.height);
        NVN_LOG("swapchain: %ux%u on a %ux%u screen (scaled by the display)\n", e.width, e.height, w.extent.width,
                w.extent.height);
        w.extent = e;
    }
    VkSurfaceTransformFlagBitsKHR transform = caps.currentTransform;
    if (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) transform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    NVN_LOG("swapchain %ux%u (transformación actual 0x%x, usada 0x%x)\n", w.extent.width, w.extent.height,
            caps.currentTransform, transform);
    VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    info.surface = w.surface;
    info.minImageCount = std::max(nvn::lsfg::swapchain_images(caps), caps.minImageCount);  // 4 con LSFG posible
    info.imageFormat = format.format;
    w.format = format.format;
    info.imageColorSpace = format.colorSpace;
    info.imageExtent = w.extent;
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    // The overlay reads back the part of the picture under its box to blend with it (hud.cpp)
    if (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) info.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    info.preTransform = transform;
    info.compositeAlpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    if (!(caps.supportedCompositeAlpha & info.compositeAlpha)) info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    info.clipped = VK_TRUE;
    if (VkResult r = vkCreateSwapchainKHR(c->device, &info, nullptr, &w.swapchain); r != VK_SUCCESS) {
        NVN_LOG("vkCreateSwapchainKHR: %s\n", nvn::vk_result_name(r));
        return false;
    }
    vkGetSwapchainImagesKHR(c->device, w.swapchain, &count, nullptr);
    w.images.resize(count);
    vkGetSwapchainImagesKHR(c->device, w.swapchain, &count, w.images.data());

    if (!g_presenter.pool) {
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = c->queue_family;
        vkCreateCommandPool(c->device, &pci, nullptr, &g_presenter.pool);
        for (PresentSlot& slot : g_presenter.slots) {
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = g_presenter.pool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            vkAllocateCommandBuffers(c->device, &ai, &slot.cmd);
            VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            vkCreateSemaphore(c->device, &si, nullptr, &slot.acquired);
            vkCreateSemaphore(c->device, &si, nullptr, &slot.rendered);
            VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            vkCreateFence(c->device, &fi, nullptr, &slot.done);
        }
    }
    NVN_LOG("swapchain %ux%u, %u imágenes, formato %d\n", w.extent.width, w.extent.height, count, format.format);
    return true;
}

// --- Detector de destellos (DEPURACIÓN) ---
// <datos>/capture_flash (en vivo): el fuego del Aknosom salía como un disco amarillo plano que tapaba media pantalla
// durante ~0,5 s (5-11), demasiado poco para pedir la traza a mano. Cada frame se copian 16x9 texels de la textura de la
// ventana (dentro de su recorte) a un buffer de la CPU; al volver a ese juego de present (kPresentSlots frames después, con
// su fence ya esperado) se miran: con un sexto o más de amarillo saturado se pide la traza completa del frame siguiente
// (request_trace). Como mucho una cada 20 s y 4 por partida.
constexpr int kProbeW = 16, kProbeH = 9;
struct FlashProbe {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    const uint8_t* mapped = nullptr;
    bool pending = false;
    VkFormat format = VK_FORMAT_UNDEFINED;
};
FlashProbe g_probes[kPresentSlots];

uint32_t texel_bytes(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SRGB:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return 4;
        case VK_FORMAT_R16G16B16A16_SFLOAT: return 8;
        default: return 0;
    }
}

float half_to_float(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
    if (exp == 0) return (sign ? -1.0f : 1.0f) * man / 16777216.0f;
    if (exp == 31) return 65504.0f;
    return (sign ? -1.0f : 1.0f) * std::ldexp(1.0f + man / 1024.0f, static_cast<int>(exp) - 15);
}

bool make_probe(FlashProbe& p) {
    nvn::VkContext* c = nvn::vk();
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = kProbeW * kProbeH * 8;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (vkCreateBuffer(c->device, &bi, nullptr, &p.buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, p.buffer, &req);
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = UINT32_MAX;
    for (uint32_t k = 0; k < c->memory.memoryTypeCount && type == UINT32_MAX; k++)
        if ((req.memoryTypeBits >> k & 1) && (c->memory.memoryTypes[k].propertyFlags & want) == want) type = k;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    void* mapped = nullptr;
    if (type == UINT32_MAX || vkAllocateMemory(c->device, &ai, nullptr, &p.memory) != VK_SUCCESS ||
        vkBindBufferMemory(c->device, p.buffer, p.memory, 0) != VK_SUCCESS ||
        vkMapMemory(c->device, p.memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
        if (p.memory) vkFreeMemory(c->device, p.memory, nullptr);
        vkDestroyBuffer(c->device, p.buffer, nullptr);
        p = {};
        return false;
    }
    p.mapped = static_cast<const uint8_t*>(mapped);
    return true;
}

// Tras esperar el fence del juego de present: lo que copió hace kPresentSlots frames.
void check_probe(FlashProbe& p) {
    if (!p.pending) return;
    p.pending = false;
    const uint32_t bytes = texel_bytes(p.format);
    // Umbrales (en vivo, <datos>/destello_umbral: "R G Bmáx R-B sextos"): un destello cálido y muy claro. Los primeros
    // (230 190 200 40 y un sexto) no saltaron con uno casi blanco del 5-11; por defecto ahora 220 180 235 20.
    struct Thresholds {
        float r = 220, g = 180, b = 235, rb = 20;
        int sixths = 1;
    };
    static Thresholds t;
    static auto read_at = std::chrono::steady_clock::now() - std::chrono::seconds(10);
    if (std::chrono::steady_clock::now() - read_at > std::chrono::seconds(5)) {
        read_at = std::chrono::steady_clock::now();
        const char* data = getenv("NIER_DATA");
        if (FILE* f = fopen((std::string(data ? data : ".") + "/destello_umbral").c_str(), "r")) {
            Thresholds n;
            if (fscanf(f, "%f %f %f %f %d", &n.r, &n.g, &n.b, &n.rb, &n.sixths) == 5) t = n;
            fclose(f);
        }
    }
    int yellow = 0;
    for (int k = 0; k < kProbeW * kProbeH; k++) {
        const uint8_t* q = p.mapped + k * bytes;
        float r = 0, g = 0, b = 0;
        switch (p.format) {
            case VK_FORMAT_B8G8R8A8_UNORM:
            case VK_FORMAT_B8G8R8A8_SRGB: r = q[2], g = q[1], b = q[0]; break;
            case VK_FORMAT_A2B10G10R10_UNORM_PACK32: {
                uint32_t v;
                memcpy(&v, q, 4);
                r = (v & 0x3ff) / 4.0f, g = (v >> 10 & 0x3ff) / 4.0f, b = (v >> 20 & 0x3ff) / 4.0f;
                break;
            }
            case VK_FORMAT_R16G16B16A16_SFLOAT: {
                uint16_t h[3];
                memcpy(h, q, 6);
                r = std::min(half_to_float(h[0]), 1.0f) * 255, g = std::min(half_to_float(h[1]), 1.0f) * 255,
                b = std::min(half_to_float(h[2]), 1.0f) * 255;
                break;
            }
            default: r = q[0], g = q[1], b = q[2]; break;
        }
        yellow += r >= t.r && g >= t.g && b <= t.b && r - b >= t.rb;
    }
    static auto last = std::chrono::steady_clock::now() - std::chrono::seconds(60);
    static int taken = 0;
    const auto now = std::chrono::steady_clock::now();
    if (yellow * 6 >= kProbeW * kProbeH * t.sixths && taken < 4 && now - last >= std::chrono::seconds(20)) {
        last = now;
        taken++;
        NVN_LOG("detector de destellos: %d de %d muestras en amarillo saturado: traza completa del frame siguiente\n", yellow,
                kProbeW * kProbeH);
        nvn::request_trace(true);
    }
}

// Graba la copia de las muestras de la textura de la ventana (en GENERAL, como la lee el blit).
void record_probe(FlashProbe& p, VkCommandBuffer cmd, const nvn::Texture& t, const VkRect2D& crop) {
    const uint32_t bytes = texel_bytes(t.vk_format);
    if (!bytes || !t.image || (!p.buffer && !make_probe(p))) return;
    const uint32_t w = crop.extent.width ? crop.extent.width : t.desc.width;
    const uint32_t h = crop.extent.height ? crop.extent.height : t.desc.height;
    VkBufferImageCopy regions[kProbeW * kProbeH] = {};
    for (int y = 0; y < kProbeH; y++)
        for (int x = 0; x < kProbeW; x++) {
            VkBufferImageCopy& r = regions[y * kProbeW + x];
            r.bufferOffset = static_cast<VkDeviceSize>(y * kProbeW + x) * bytes;
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageOffset = {crop.offset.x + static_cast<int32_t>((2 * x + 1) * w / (2 * kProbeW)),
                             crop.offset.y + static_cast<int32_t>((2 * y + 1) * h / (2 * kProbeH)), 0};
            r.imageExtent = {1, 1, 1};
        }
    vkCmdCopyImageToBuffer(cmd, t.image, VK_IMAGE_LAYOUT_GENERAL, p.buffer, kProbeW * kProbeH, regions);
    p.pending = true;
    p.format = t.vk_format;
}

void barrier(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &b);
}

}  // namespace

nvn::Objects<nvn::Window> nvn::g_windows;

namespace {
// DEPURACIÓN: <datos>/lsfg_margen con unos milisegundos (p. ej. "4"): margen fijo entre el generado y el real, en vez
// del que se ajusta solo. Se lee como mucho una vez por segundo; -1 si no hay fichero.
int64_t live_margin_ns() {
    static int64_t value = -1;
    static std::chrono::steady_clock::time_point next{};
    const auto now = std::chrono::steady_clock::now();
    if (now >= next) {
        next = now + std::chrono::seconds(1);
        const char* data = getenv("NIER_DATA");
        double ms = -1;
        if (FILE* f = fopen((std::string(data ? data : ".") + "/lsfg_margen").c_str(), "r")) {
            if (fscanf(f, "%lf", &ms) != 1) ms = -1;
            fclose(f);
        }
        const int64_t v = ms < 0 ? -1 : static_cast<int64_t>(ms * 1e6);
        if (v != value) {
            if (v < 0) NVN_LOG("lsfg: margen del real tras el generado: automático\n");
            else NVN_LOG("lsfg: margen del real tras el generado fijo en %.1f ms\n", ms);
        }
        value = v;
    }
    return value;
}
// With perf_stats and frame generation: when each picture was handed over and when the screen showed it, one row per real
// frame, for working on their pacing (an average hides what's uneven). In the log as "screen times": the frame and when
// NvnSubmit was done with it (ms); then, in ms after that, the generated picture handed over, shown and the earliest it could
// have been; and the real one handed over, asked for, shown and the earliest. -: none, or nothing heard of it.
class ScreenTimes {
public:
    int64_t margin_ns = 0;  // (FrameSlots' after_ns)
    void frame(uint64_t frame, int64_t done_ns, uint32_t generated_id, int64_t generated_ns) {
        if (!NVN_FLAG("perf_stats") || !NVN_FLAG("lsfg")) return;
        Row& r = rows_[next_++ % kRows];
        if (r.done) write(r);
        r = {};
        r.frame = frame, r.done = done_ns;
        if (generated_ns) r.id = generated_id, r.at[kGenerated] = generated_ns;
    }
    void real(int64_t done_ns, int64_t handed_ns, int64_t asked_ns) {
        if (!next_) return;
        Row& r = rows_[(next_ - 1) % kRows];
        if (r.done == done_ns) r.at[kReal] = handed_ns, r.at[kRealAsked] = asked_ns;
    }
    void shown(uint32_t id, int64_t at, int64_t earliest) {
        const bool real = !(id & 1);
        for (Row& r : rows_)
            if (r.id && r.id == (real ? id - 1 : id))
                r.at[real ? kRealShown : kGeneratedShown] = at, r.at[real ? kRealEarliest : kGeneratedEarliest] = earliest;
    }

private:
    enum { kGenerated, kGeneratedShown, kGeneratedEarliest, kReal, kRealAsked, kRealShown, kRealEarliest, kTimes };
    static constexpr uint32_t kRows = 24;  // (what the screen showed is heard of some frames later)
    struct Row {
        uint64_t frame = 0;
        int64_t done = 0, at[kTimes] = {};
        uint32_t id = 0;
    };
    void write(const Row& r) {
        char b[40];
        snprintf(b, sizeof b, "%s%llu %.1f", line_.empty() ? "" : "; ", static_cast<unsigned long long>(r.frame), r.done / 1e6);
        line_ += b;
        for (const int64_t t : r.at) {
            if (t) snprintf(b, sizeof b, " %.1f", (t - r.done) / 1e6);
            else snprintf(b, sizeof b, " -");
            line_ += b;
        }
        if (++in_line_ < 10) return;
        NVN_LOG("ready margin %.1f ms, screen times: %s\n", margin_ns / 1e6, line_.c_str());
        line_.clear();
        in_line_ = 0;
    }
    Row rows_[kRows];
    uint32_t next_ = 0;
    int in_line_ = 0;
    std::string line_;
};
ScreenTimes g_screen_times;

// Frame generation's two pictures on refreshes of their own (2x without a target). A picture is shown at the first refresh at or
// after the time it asks for, and if two come to the same one the newest wins. Asking only for the real one, by the generated
// one's average delay, put that time right at a refresh's edge: half a millisecond after it, and the real picture went a refresh
// later, where the next generated one took its place. Half of the real pictures were never seen, for up to seconds on end: 30 a
// second. So both ask, half a refresh before theirs, and each frame's refreshes go a frame after the last one's while the
// pictures are ready for it. It costs about 12 ms of delay (<data>/no_frame_slots, live: as before).
// On the presenting thread only.
class FrameSlots {
public:
    // The generated picture `id` is about to be handed over: the time to ask for, 0 when there's nothing to go by yet.
    // refresh: how long the screen's is; frame: how far apart real frames go
    int64_t plan(uint32_t id, int64_t now, int64_t refresh, int64_t frame) {
        Sent& s = sent_[id % kRing];
        s = {id, now, 0, 0};
        current_ = id;
        real_ = 0;
        if (refresh != refresh_) refresh_ = refresh, phase_ = last_ = 0, misfit_ = 0;
        const int64_t each = (frame + refresh / 2) / refresh;  // refreshes a frame, and from the generated one to the real one
        if (each < 2 || !phase_ || now - phase_ > kFreshNs || misfit_ > 8 || works_ < kWorks) return last_ = 0;
        const int64_t gap = std::clamp<int64_t>((each + 1) / 2, 1, each - 1);
        int64_t work[kWorks];
        std::copy(work_, work_ + kWorks, work);
        std::sort(work, work + kWorks);
        const int64_t ready = now + std::min<int64_t>(work[kWorks * 4 / 5] + after_, 90'000'000);
        const int64_t first = phase_ + (ready - phase_ + refresh - 1) / refresh * refresh;  // (phase_ is well before ready)
        int64_t slot = first;
        if (last_ && now - last_ < 4 * frame) {
            const int64_t next = on_grid(last_ + each * refresh);
            if (next > first - refresh / 2) {
                slot = next;
                early_ = next > first + refresh / 2 ? early_ + 1 : 0;
                if (early_ > kEarly) slot -= refresh, early_ = 0;  // ready sooner for a while: the delay goes back down
            } else {
                early_ = 0;
            }
        }
        last_ = s.slot = slot;
        real_ = slot + gap * refresh - refresh / 2;
        return slot - refresh / 2;
    }
    // The time to ask for the real picture behind generated one `id`; 0: no plan for it
    int64_t real(uint32_t id) const { return id == current_ ? real_ : 0; }
    // The real picture is being handed over, and so the GPU is done with the generated one (wait_presented)
    void handed_real(uint32_t id, int64_t now) {
        Sent& s = sent_[id % kRing];
        if (s.id != id || s.done) return;
        s.done = now;
        work_[works_++ % kWorks] = now - s.ns;
        if (works_ >= 2 * kWorks) works_ -= kWorks;
    }
    void shown(uint32_t id, int64_t at) {
        if (at <= 0 || !refresh_) return;
        if (phase_) {
            const int64_t off = std::llabs(at - on_grid(at));
            misfit_ = off > refresh_ / 4 ? std::min(misfit_ + 4, 40) : std::max(misfit_ - 1, 0);  // (not the rate we were told)
        }
        phase_ = std::max(phase_, at);
        if (!(id & 1)) {  // a real one: was the generated one before it seen? If not, it wasn't ready for its refresh
            const Sent& g = sent_[(id - 1) % kRing];
            if (g.id == id - 1 && g.slot && seen_ < g.id) after_ = std::min<int64_t>(after_ + 500'000, kMostAfter);
            return;
        }
        seen_ = id;
        const Sent& s = sent_[id % kRing];
        if (s.id != id || !s.done) return;
        // How long after the GPU is done with it a picture can be on screen: no longer than this one took, and, if it came
        // later than asked for, more than what would have got it on the refresh before. More is safer: up faster than down.
        // One that waited for its refresh says neither, so what a busy moment added goes away by itself, down to what's usual.
        const int64_t took = at - s.done;
        if (after_ > took) after_ -= std::min<int64_t>(after_ - took, 20'000);
        else if (at > s.slot + refresh_ / 2 && after_ < took - refresh_) after_ += std::min<int64_t>(took - refresh_ - after_, 1'000'000);
        else if (after_ > kUsualAfter) after_ -= std::min<int64_t>(after_ - kUsualAfter, 40'000);
        after_ = std::clamp<int64_t>(after_, 2'000'000, kMostAfter);
    }
    int64_t after_ns() const { return after_; }

private:
    static constexpr uint32_t kRing = 64;
    static constexpr int kWorks = 15, kEarly = 15;
    static constexpr int64_t kFreshNs = 400'000'000, kUsualAfter = 16'000'000, kMostAfter = 40'000'000;
    struct Sent {
        uint32_t id = 0;
        int64_t ns = 0, done = 0, slot = 0;
    };
    // The refresh nearest t
    int64_t on_grid(int64_t t) const {
        const int64_t d = t - phase_, r = refresh_;
        return phase_ + (d >= 0 ? (d + r / 2) / r : -((-d + r / 2) / r)) * r;
    }
    Sent sent_[kRing];
    int64_t work_[kWorks] = {};
    int64_t refresh_ = 0, phase_ = 0, last_ = 0, real_ = 0, after_ = kUsualAfter;
    uint32_t current_ = 0, seen_ = 0;  // (seen_: the newest generated one on screen)
    int works_ = 0, early_ = 0, misfit_ = 0;
};
FrameSlots g_frame_slots;

// El real tiene que salir un refresco después de que salga el generado, y el generado sale cuando la GPU lo acaba
// (detrás del frame del juego): desde que se manda hasta que se ve pasan L ms, que dependen de la carga. Se mide L con
// los tiempos de presentación pasados (VK_GOOGLE_display_timing) y el real se pide para "mandado + 16,7 + L - 1"; si
// un generado no llega a verse (el compositor lo tiró), se sube L.
class LsfgPacer {
public:
    int64_t margin_ns(VkDevice device, VkSwapchainKHR swapchain) {
        read_past(device, swapchain);
        if (const int64_t fixed = live_margin_ns(); fixed >= 0) return fixed;
        return std::max<int64_t>(latency_ns_ - 1000000, 2000000);
    }
    void read_past(VkDevice device, VkSwapchainKHR swapchain) {
        if (!get_past_) get_past_ = reinterpret_cast<PFN_vkGetPastPresentationTimingGOOGLE>(
                            vkGetDeviceProcAddr(device, "vkGetPastPresentationTimingGOOGLE"));
        if (get_past_) {
            uint32_t n = 0;
            get_past_(device, swapchain, &n, nullptr);
            n = std::min<uint32_t>(n, 16);
            VkPastPresentationTimingGOOGLE past[16];
            if (n && get_past_(device, swapchain, &n, past) >= 0)
                for (uint32_t k = 0; k < n; k++) note(past[k]);
        }
    }
    // done_ns: when NvnSubmit was done with the frame of the real picture behind it (frame_probe.h)
    void queued_generated(uint32_t id, int64_t ns, int64_t done_ns) { sent_[id % kRing] = {id, ns, done_ns, 0}; }

private:
    static constexpr uint32_t kRing = 64;
    struct Sent {
        uint32_t id = 0;
        int64_t ns = 0, done_ns = 0, seen_ns = 0;
    };
    void note(const VkPastPresentationTimingGOOGLE& t) {
        g_screen_times.shown(t.presentID, static_cast<int64_t>(t.actualPresentTime), static_cast<int64_t>(t.earliestPresentTime));
        g_frame_slots.shown(t.presentID, static_cast<int64_t>(t.actualPresentTime));
        if (!(t.presentID & 1)) {  // un real: ¿se vio el generado de delante?
            const uint32_t g = t.presentID - 1;
            if (g > 2 && last_seen_r_ && last_seen_r_ < g - 1) nvn::probe::add(nvn::probe::kSeenRealDropped, 1'000'000ull * ((g - 1 - last_seen_r_) / 2));
            if (const Sent& s = sent_[g % kRing]; s.id == g && t.actualPresentTime) {
                const int64_t at = static_cast<int64_t>(t.actualPresentTime);
                last_seen_r_ = t.presentID;
                if (at > s.done_ns) nvn::probe::add(nvn::probe::kSeenReal, static_cast<uint64_t>(at - s.done_ns));
                if (s.seen_ns && at > s.seen_ns) nvn::probe::add(nvn::probe::kSeenGap, static_cast<uint64_t>(at - s.seen_ns));
            }
            if (g > last_seen_g_ && g > 1) {
                nvn::probe::add(nvn::probe::kSeenDropped, 0);
                latency_ns_ = std::min<int64_t>(latency_ns_ + 4000000, 45000000);  // no salió: más margen
                if (dropped_++ < 5) NVN_LOG("lsfg: el generado %u no se vio; margen %.1f ms\n", g, latency_ns_ / 1e6);
            }
            return;
        }
        Sent& s = sent_[t.presentID % kRing];
        if (s.id != t.presentID || !t.actualPresentTime) return;
        last_seen_g_ = t.presentID;
        s.seen_ns = static_cast<int64_t>(t.actualPresentTime);
        const int64_t l = static_cast<int64_t>(t.actualPresentTime) - s.ns;
        if (l > 0) nvn::probe::add(nvn::probe::kSeenGenerated, static_cast<uint64_t>(l));
        if (l > 0 && l < 100000000) latency_ns_ += (l - latency_ns_) / 8;  // media móvil
    }
    PFN_vkGetPastPresentationTimingGOOGLE get_past_ = nullptr;
    Sent sent_[kRing];
    uint32_t last_seen_g_ = 0, last_seen_r_ = 0, dropped_ = 0;
    int64_t latency_ns_ = 12000000;
};
LsfgPacer g_lsfg_pacer;

// El reloj de MH Rise (16.0.1), en el objeto de via.Application (App = *(main+0x12950348)). Su bucle principal
// (main+0x6b047c0) mide cada vuelta con GetSystemTick, ejecuta el frame (main+0x6b03fa4) y luego ESPERA (sleep de 1 ms,
// y girando los últimos 2 ms) hasta que hayan pasado App+0x430 / App+0x434 frames de 60 Hz: base 60 y MaxFps 30 en
// juego (main+0x3600f04 pone MaxFps 60 u 30 y el intervalo 1 o 2 de la ventana a la vez; las cargas van a 60). El paso es
// variable (App+0x441, isFixedFrameRate, a 0): dt = lo medido en frames de 60 Hz (como mucho 8, App+0x438; más de 50,
// App+0x43c, vuelve a 1) en App+0x41c, y en segundos en App+0x424; App+0x420 = ms de la vuelta anterior. O sea: entre
// 7,5 y 60 fps el juego va a su velocidad (no a cámara lenta como NieR), pero forzar el intervalo 1 al presentar no
// basta para 60: el limitador del juego seguía en 30. Con <datos>/60fps se le pone MaxFps 60 en cada present (el juego lo
// vuelve a poner en 30 al cambiar de escena) y al quitarlo se le devuelve lo suyo.
constexpr size_t kAppPointer = 0x12950348;      // via.Application* (dato de main)
constexpr size_t kLimiterLoad = 0x6b04828;      // ldr s1, [x19, #0x434]: el MaxFps que lee el limitador
constexpr uint32_t kLimiterLoadCode = 0xBD443661;
struct GameClock {  // App+0x41c..0x434
    float dt60, frame_ms, dt, unused[2], base, max_fps;
};
static_assert(sizeof(GameClock) == 0x434 + 4 - 0x41c);

GameClock* game_clock() {
    static const uint8_t* base = nnsdk::host().main_base;
    static const bool known = [] {
        const bool ok = base && nnsdk::host().main_size > kAppPointer + 8 &&
                        *reinterpret_cast<const uint32_t*>(base + kLimiterLoad) == kLimiterLoadCode;
        NVN_LOG("reloj del juego: %s\n", ok ? "MH Rise 16.0.1 (App en main+0x12950348)" : "no es el main conocido: sin tocar MaxFps");
        return ok;
    }();
    if (!known) return nullptr;
    const uint64_t app = *reinterpret_cast<const volatile uint64_t*>(base + kAppPointer);
    if (!app) return nullptr;  // aún sin via.Application
    auto* c = reinterpret_cast<GameClock*>(app + 0x41c);
    return c->base == 60.0f ? c : nullptr;
}

// --- Resolución dinámica (MH Rise 16.0.1) ---
// via.render.Renderer (*(main+0x12950538)) guarda en +0x1a78 su ImageQualityRate. La actualización de RenderOutput
// (main+0x7936a24) lo multiplica cada frame por su ImageQuality (en portátil la escena sale a 960x540) y layer.Scene recorta
// a eso su región (ImageQualityRegion) y la escala él a la salida: el resto del port no cambia. El juego solo lo toca al
// cargar (main+0x5389b50: 0,1 mientras carga, 1,0 al acabar). Su propia resolución dinámica (snow.DynamicResolutionManager)
// escribe en RenderOutput y aquí no baja de 960x540; esto multiplica encima. Cambiarlo cuesta un frame sin la historia del
// TAA: por pasos (anchos múltiplos de 64: 960, 896, 832, 768, 704) y con esperas. En combate la GPU del frame del juego
// pasaba de 33 ms (al 90-99 % y a su reloj máximo): 25 y 21 fps.
// Baja un paso cuando la media de los últimos 8 frames pasa del 91 % del presupuesto (33,3 ms a 30 fps) o dos de ellos
// pasan del 100 %, como pronto 0,5 s después del cambio anterior y solo si el ejecutor cabe (si el frame lo limita la CPU,
// bajar la resolución no lo arregla). Sube tras 3 s sin cambios si el peor de esos 90 frames, escalado por los píxeles
// del paso de arriba, cabe en el 78 % (con 2 s y el 80 % subía y bajaba 7 veces en 10 s al entrar en la misión).
// <datos>/no_dynamic_resolution (en vivo): quieta en la resolución base.
// Resolución base (en vivo, el menú de opciones): la escena de portátil es 960x540 dentro de la salida de 1280x720, y la
// profundidad y el resto de la escena ya son de 1280x720, así que el ratio puede subir hasta llenarla. <datos>/resolution_576,
// resolution_648 o resolution_720: la escena a 1024x576, 1152x648 o 1280x720 (720p de verdad, sin escalar del juego), y
// la dinámica baja desde ahí con los mismos pasos. Sin ninguno, 960x540 como el juego.
constexpr size_t kRendererPointer = 0x12950538;  // via.render.Renderer* (dato de main)
constexpr size_t kRateField = 0x1a78;
constexpr size_t kRateSetter = 0x78a0ea0;  // set_ImageQualityRate: adrp/ldr del Renderer y str s0, [x8, #0x1a78]
constexpr uint32_t kRateSetterCode[3] = {0x90058588, 0xF9429D08, 0xBD1A7900};
constexpr size_t kRateLoad = 0x7936e20;  // ldr s1, [x8, #0x1a78] en la actualización de RenderOutput
constexpr uint32_t kRateLoadCode = 0xBD5A7901;
constexpr float kRates[] = {1.0f, 0.93334f, 0.86667f, 0.80001f, 0.73334f,  // un poco por encima: floor no pierde un píxel
                            0.66668f, 0.60001f, 0.53335f, 0.50001f};
// Standard: the first five steps (down to 73 %), from the top. Wide (<data>/dynres_wide, Settings → Resolution →
// Dynamic resolution): all nine, down to half, and from the bottom after every load, climbing while the GPU has room
// (for phones that sit at the floor of the standard range; from a fork by Yamiel78).
int dynres_levels() { return NVN_FLAG("dynres_wide") ? static_cast<int>(std::size(kRates)) : 5; }
int dynres_start() { return NVN_FLAG("dynres_wide") ? dynres_levels() - 1 : 0; }

// La base elegida: el ratio sobre 960x540 y las líneas, para el log
struct BaseResolution {
    float rate;
    int lines;
};
BaseResolution base_resolution() {
    // The rate multiplies the game's own share of the output, 0.75 in handheld mode and 0.7 docked
    const float share = nnsdk::docked() ? 0.75f / 0.7f : 1.0f;
    if (NVN_FLAG("resolution_720")) return {1.33334f * share, 720};
    if (NVN_FLAG("resolution_648")) return {1.20001f * share, 648};
    if (NVN_FLAG("resolution_576")) return {1.06668f * share, 576};
    // Lower than the game's: for weak GPUs (the dynamic resolution still steps down from there, never under 0.2,
    // which the game uses while loading)
    if (NVN_FLAG("resolution_480")) return {0.88890f * share, 480};
    if (NVN_FLAG("resolution_432")) return {0.80001f * share, 432};
    if (NVN_FLAG("resolution_360")) return {0.66668f * share, 360};
    if (NVN_FLAG("resolution_240")) return {0.44445f * share, 240};
    return {1.0f, 540};
}

// The game's window (its crop): the scene is 3/4 of it times the rate, so at 21:9 (1680x720) 360p is 840x360. For the log.
std::atomic<int> g_window_w{1280}, g_window_h{720};
void note_window_size(int w, int h) {
    if (w > 0 && h > 0) g_window_w.store(w, std::memory_order_relaxed), g_window_h.store(h, std::memory_order_relaxed);
}
int scene_w(float rate) { return static_cast<int>(g_window_w.load(std::memory_order_relaxed) * 0.75f * rate); }
int scene_h(float rate) { return static_cast<int>(g_window_h.load(std::memory_order_relaxed) * 0.75f * rate); }

struct DynamicResolution {
    int level = 0;
    int since_change = 1000;  // frames de GPU desde el último cambio
    int64_t samples[90] = {};
    int count = 0, next = 0;
    uint64_t serial = 0;
    uint64_t changes = 0;   // para el log de ritmo
    bool written = false;   // se escribió algo distinto de 1,0
    int logged = 0;
    int settle = 0;          // frames of GPU samples still to see after a load before it may step down for anything short of a heavy overrun
    uint64_t disturbed = 0;  // the stalls counters' sum at the last frame (see below)
    int stalled_run = 0;     // frames in a row that were
    float wrote = 0.0f;      // what this wrote last (0: nothing yet)
    int overwritten = 0;     // frames, among the recent ones, that found something else there (the game writing it too)
    int yield_frames = 0;    // frames left of leaving it to the game (see below)
};
DynamicResolution g_dynres;

volatile float* game_quality_rate() {
    static const uint8_t* base = nnsdk::host().main_base;
    static const bool known = [] {
        const auto* code = reinterpret_cast<const uint32_t*>(base + kRateSetter);
        const bool ok = base && nnsdk::host().main_size > kRendererPointer + 8 && code[0] == kRateSetterCode[0] &&
                        code[1] == kRateSetterCode[1] && code[2] == kRateSetterCode[2] &&
                        *reinterpret_cast<const uint32_t*>(base + kRateLoad) == kRateLoadCode;
        NVN_LOG("resolución dinámica: %s\n", ok ? "MH Rise 16.0.1 (Renderer en main+0x12950538, ImageQualityRate en +0x1a78)"
                                                : "no es el main conocido: sin tocar la resolución");
        return ok;
    }();
    if (!known) return nullptr;
    const uint64_t renderer = *reinterpret_cast<const volatile uint64_t*>(base + kRendererPointer);
    return renderer ? reinterpret_cast<volatile float*>(renderer + kRateField) : nullptr;
}

// Desde el hilo que presenta, una vez por frame. period_ns: lo que dura un frame (el presupuesto).
void dynamic_resolution(int64_t period_ns) {
    DynamicResolution& d = g_dynres;
    volatile float* rate = game_quality_rate();
    if (!rate) return;
    const float now = *rate;
    if (now < 0.2f) {  // cargando (0,1): es del juego; al acabar pone 1,0 y se vuelve a empezar desde arriba
        d.level = dynres_start();
        d.count = d.next = 0;
        d.since_change = 1000;
        d.settle = 90;
        d.wrote = 0.0f;  // (the game's own value now, and its 1,0 after: not someone else's)
        return;
    }
    // Someone else writing it each frame (a game path this didn't know of): both writing it every frame made the scene's
    // size alternate frame by frame, a flicker as fast as the screen. So: if what this wrote last isn't there 4 times
    // within ~2 s (outside loads, above), it's left to the game for 10 s, and the log says so.
    if (d.wrote != 0.0f && now != d.wrote) d.overwritten += 15;
    else if (d.overwritten > 0) d.overwritten--;
    if (d.yield_frames > 0) {
        d.yield_frames--;
        d.wrote = 0.0f;
        return;
    }
    if (d.overwritten >= 60) {
        static int said = 0;
        if (said++ < 8) NVN_LOG("resolución dinámica: something else writes the game's ImageQualityRate too (%.3f, this wrote %.3f): left to it for 10 s\n", now, d.wrote);
        d.overwritten = 0;
        d.yield_frames = 300;
        d.wrote = 0.0f;
        return;
    }
    const BaseResolution base = base_resolution();
    static int base_logged = 0;
    if (base.lines != base_logged) {
        NVN_LOG("resolución base: %dp (escena %dx%d)%s\n", base.lines, scene_w(base.rate), scene_h(base.rate),
                NVN_FLAG("no_dynamic_resolution") ? ", fija" : ", la dinámica baja desde ahí");
        base_logged = base.lines;
    }
    if (NVN_FLAG("no_dynamic_resolution")) {
        d.level = 0;
        if (now != base.rate) *rate = base.rate;
        d.wrote = base.rate;
        d.written = base.rate != 1.0f;
        return;
    }
    const int kLevels = dynres_levels();
    if (d.level >= kLevels) d.level = kLevels - 1;  // (switched back to standard)
    int64_t gpu = 0;
    const bool fresh = nvn::game_gpu_frame(d.serial, gpu);
    // A frame in which pipelines were made, shaders translated or draws held back for them isn't the scene's cost (the GPU
    // time there includes the stall): it doesn't count, or the first seconds after a load, full of those, made the
    // resolution step down and then climb back, a visible bounce on the title screen
    nvn::DropStats& stalls = nvn::g_drop_stats;
    const uint64_t stall_sum = stalls.pipelines_live.load(std::memory_order_relaxed) +
                               stalls.pipelines_async.load(std::memory_order_relaxed) +
                               stalls.draws_skipped.load(std::memory_order_relaxed) +
                               stalls.translated_live.load(std::memory_order_relaxed);
    // (not for more than a second of them in a row: a fight that never stops making effects still has to be measured)
    d.stalled_run = stall_sum != d.disturbed ? d.stalled_run + 1 : 0;
    const bool stalled = d.stalled_run > 0 && d.stalled_run <= 30;
    d.disturbed = stall_sum;
    if (fresh && gpu > 0 && !stalled) {
        if (d.settle > 0) d.settle--;
        d.samples[d.next] = gpu;
        d.next = (d.next + 1) % 90;
        d.count = std::min(d.count + 1, 90);
        d.since_change++;
        const double budget = static_cast<double>(period_ns);
        auto last = [&](int k) { return d.samples[(d.next - 1 - k + 180) % 90]; };
        int level = d.level;
        // Down a step when the last 30 frames' mean is over 93 % of the budget, or the last 8's over 125 % (a heavy
        // overrun), and at least 60 frames (2 s at 30 fps) after the last change. Each change costs a frame of the TAA's
        // history (a flash); it went down as soon as 2 of 8 frames were over, 15 frames apart, so a scene at the edge of
        // the budget stepped 1.0 -> 0.733 within 2 s after every load and flashed at each step.
        if (d.count >= 30 && d.since_change >= 60 && level + 1 < kLevels) {
            double sum30 = 0, sum8 = 0;
            for (int k = 0; k < 30; k++) sum30 += last(k), sum8 += k < 8 ? last(k) : 0;
            const bool cpu_fits = nvn::last_frame_run_ns() < 0.85 * budget;
            // (just after a load only a heavy overrun counts: the scene hasn't settled)
            const bool heavy = sum8 / 8 > 1.25 * budget;
            if ((sum30 / 30 > 0.93 * budget || heavy) && cpu_fits && (d.settle == 0 || heavy)) level++;
        }
        if (level == d.level && d.count >= 90 && d.since_change >= 90 && level > 0) {
            int64_t worst = 0;
            for (int k = 0; k < 90; k++) worst = std::max(worst, last(k));
            const double up = static_cast<double>(kRates[level - 1]) / kRates[level];
            if (worst * up * up < 0.78 * budget) level--;
        }
        if (level != d.level) {
            if (d.logged++ < 40)
                NVN_LOG("resolución dinámica: x%.3f -> x%.3f (escena ~%dx%d), GPU del juego %.1f ms\n", kRates[d.level],
                        kRates[level], scene_w(base.rate * kRates[level]),
                        scene_h(base.rate * kRates[level]), gpu / 1e6);
            d.level = level;
            d.since_change = 0;
            d.changes++;
        }
    }
    const float want = base.rate * kRates[d.level];
    if (now != want) {
        *rate = want;
        d.written = d.written || want != 1.0f;
    }
    d.wrote = want;
}

// Registro de ritmo (siempre, sin <datos>/verbose_log): cada 10 s, si hubo algún frame de más de 40 ms (por debajo de 30 fps,
// con el intervalo 2 del juego), una línea con por qué pudo ser: la GPU del frame del juego (media y peor), el ejecutor
// por frame (y lo que esperó a la GPU), las pipelines que se crearon en NvnSubmit con el frame parado, las que fueron al
// hilo de segundo plano (y los draws que no se dibujaron esperándolas) y las traducciones en NvnSubmit y en la precarga.
// Sin frames lentos, una cada 60 s. Con fflush: si el juego se cierra, no se pierde lo último (va por la tubería, no a la
// SD desde aquí).
void log_pace(const nvn::Window& w) {
    using clock = std::chrono::steady_clock;
    static clock::time_point window_start = clock::now(), last_present = window_start, last_line = window_start;
    static uint64_t frames = 0, slow = 0, worst_ns = 0;
    const clock::time_point now = clock::now();
    const uint64_t gap = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - last_present).count());
    last_present = now;
    frames++;
    if (gap > 40'000'000) {
        slow++;
        nvn::g_drop_stats.last_late_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count(),
                                             std::memory_order_relaxed);
    }
    worst_ns = std::max(worst_ns, gap);
    const double secs = std::chrono::duration<double>(now - window_start).count();
    if (secs < 10.0) return;
    nvn::DropStats& d = nvn::g_drop_stats;
    auto take = [](std::atomic<uint64_t>& a) { return a.exchange(0, std::memory_order_relaxed); };
    const uint64_t gpu_sum = take(d.gpu_sum_ns), gpu_max = take(d.gpu_max_ns), gpu_frames = take(d.gpu_frames);
    const uint64_t run = take(d.run_ns), run_max = take(d.run_max_ns), wait = take(d.wait_ns);
    const uint64_t live = take(d.pipelines_live), live_ns = take(d.pipelines_live_ns);
    const uint64_t async = take(d.pipelines_async), skipped = take(d.draws_skipped);
    const uint64_t known = take(d.pipelines_known), known_ns = take(d.pipelines_known_ns);
    const uint64_t translated = take(d.translated_live), translated_ns = take(d.translated_live_ns);
    const uint64_t prefetched = take(d.prefetched), prefetch_ns = take(d.prefetch_ns);
    std::string slowest;
    uint64_t slowest_ns = 0;
    {
        std::lock_guard lock(d.slow_mutex);
        slowest_ns = std::exchange(d.slow_ns, 0);
        slowest = std::move(d.slow_summary);
        d.slow_summary.clear();
    }
    if (slow || now - last_line >= std::chrono::seconds(60)) {
        last_line = now;
        NVN_LOG("ritmo: %.1f fps, %llu frames de más de 40 ms (el peor %.0f ms), intervalo %d, resolución x%.3f (%llu cambios); "
                "GPU del juego %.1f ms (peor "
                "%.1f); ejecutor %.1f ms/frame (peor %.1f, %.1f esperando a la GPU); pipelines en NvnSubmit %llu (%.0f ms), "
                "en segundo plano %llu (%llu draws esperándolas), recorded ones made without waiting %llu (%.0f ms); traducciones en NvnSubmit %llu (%.0f ms), precargadas %llu "
                "(%.0f ms)\n",
                frames / secs, static_cast<unsigned long long>(slow), worst_ns / 1e6, w.present_interval, kRates[g_dynres.level],
                static_cast<unsigned long long>(std::exchange(g_dynres.changes, 0)),
                gpu_frames ? gpu_sum / 1e6 / gpu_frames : 0.0, gpu_max / 1e6, run / 1e6 / std::max<uint64_t>(frames, 1),
                run_max / 1e6, wait / 1e6 / std::max<uint64_t>(frames, 1), static_cast<unsigned long long>(live), live_ns / 1e6,
                static_cast<unsigned long long>(async), static_cast<unsigned long long>(skipped),
                static_cast<unsigned long long>(known), known_ns / 1e6, static_cast<unsigned long long>(translated), translated_ns / 1e6, static_cast<unsigned long long>(prefetched),
                prefetch_ns / 1e6);
        if (slowest_ns) NVN_LOG("ritmo: el envío más lento, %.0f ms: %s\n", slowest_ns / 1e6, slowest.c_str());
        fflush(stdout);
    }
    window_start = now;
    frames = slow = worst_ns = 0;
}

// Límite de FPS (el menú de opciones; en vivo): <datos>/fps_20, fps_25, fps_40, fps_45 o 60fps. Sin ninguno, lo del juego
// (30 jugando, 60 en las cargas). El paso del juego es variable (ver GameClock): entre 7,5 y 60 fps va a su velocidad, así
// que bajar el límite ahorra GPU y batería sin cámara lenta; subirlo pide más. En las cargas el juego pide 60 y se le deja
// (un límite bajo las alargaría).
// fps_90 / fps_120 (experimental): above the Switch's 60. The game's step is measured (GameClock), so it should keep
// its speed if it takes steps under one 60 Hz frame; the log says what step it takes (present: "above 60").
int fps_cap() {
    if (NVN_FLAG("fps_120")) return 120;
    if (NVN_FLAG("fps_90")) return 90;
    if (NVN_FLAG("60fps")) return 60;
    if (NVN_FLAG("fps_45")) return 45;
    if (NVN_FLAG("fps_40")) return 40;
    if (NVN_FLAG("fps_25")) return 25;
    if (NVN_FLAG("fps_20")) return 20;
    return 0;
}

// Pone el MaxFps del juego para ese límite (0: el suyo, de vuelta si se había cambiado). Devuelve los fps a los que va
// el juego, o 0 si no se conoce su reloj. Desde el hilo que presenta.
float game_max_fps(int cap) {
    static float wanted = 30.0f;  // lo último que puso el juego
    static float ours = 0.0f;     // lo que pusimos nosotros (0: nada)
    static float logged = 0.0f;
    GameClock* c = game_clock();
    if (!c) return 0.0f;
    volatile float& max_fps = c->max_fps;
    const float now = max_fps;
    if (ours == 0.0f || now != ours) wanted = now;  // lo ha cambiado el juego
    float target = wanted;
    if (cap) {
        target = wanted >= 60.0f ? std::max(60.0f, static_cast<float>(cap)) : static_cast<float>(cap);
        if (now != target) max_fps = target;
        ours = target;
    } else if (ours != 0.0f) {
        if (now == ours) max_fps = wanted;
        ours = 0.0f;
    }
    if (target != logged) {
        NVN_LOG("reloj del juego: MaxFps %.0f%s\n", target, cap ? " (límite del menú)" : "");
        logged = target;
    }
    return target;
}
}  // namespace

// La ventana de Android cambió (la app se fue a segundo plano o volvió; ver NnsdkWindow): se suelta el swapchain y la
// superficie de la vieja y, si hay una nueva, se crean en ella. Antes, al volver del escritorio la pantalla se quedaba
// en negro (se seguía presentando en la ventana destruida).
void follow_native_window(nvn::Window& w) {
    NnsdkWindow* state = nnsdk::host().window_state;
    if (!state) return;
    const uint32_t serial = state->serial.load(std::memory_order_acquire);
    if (serial == state->done.load(std::memory_order_relaxed)) return;
    void* now = state->window.load(std::memory_order_acquire);
    nvn::VkContext* c = nvn::vk();
#ifdef __ANDROID__
    const bool resized = false;
#else
    const bool resized = true;  // the same SDL window, a new size (a new serial): the swapchain is made again at it
#endif
    if (now != w.native_window || !w.swapchain || resized) {
        {
            std::lock_guard queue_lock(nvn::vk_queue_mutex());
            vkQueueWaitIdle(c->queue);  // lo presentado en la vieja, terminado antes de soltarla
        }
        nvn::fsr::forget_swapchain();  // (its views and framebuffers of these images)
        if (w.swapchain) vkDestroySwapchainKHR(c->device, w.swapchain, nullptr);
        if (w.surface) vkDestroySurfaceKHR(c->instance, w.surface, nullptr);
        w.swapchain = VK_NULL_HANDLE;
        w.surface = VK_NULL_HANDLE;
        w.images.clear();
        w.native_window = now;
        if (now) {
            const bool ok = create_swapchain(w);
            NVN_LOG("ventana nueva: swapchain %s\n", ok ? "creado" : "sin crear");
        } else {
            NVN_LOG("sin ventana (segundo plano): no se presenta\n");
        }
    }
    state->done.store(serial, std::memory_order_release);
}

namespace {
std::atomic<int64_t> g_frame_period_ns{33'333'333};
}  // namespace

int64_t nvn::frame_period_ns() { return g_frame_period_ns.load(std::memory_order_relaxed); }

namespace {
// Present times on the panel's refresh grid. Without them a capped game is paced by a CPU sleep and FIFO only
// guarantees "no faster than one a refresh", so a 30 fps cap on a 60 Hz panel shows its frames 1 and 2 refreshes
// apart now and then, which reads as judder even at a steady 30 (and a 60 fps cap on a 120 Hz panel does the same).
// When the frame period is a whole number of refreshes (2 or more), each picture gets a desired present time one
// period after the one before, and the times the screen really showed them (VK_GOOGLE_display_timing) pull the grid
// onto the real vblanks. Other periods (45 fps on 60 Hz) and a game at one refresh per frame go out untimed, as
// before. The window also gets the game's frame rate so the system may run the panel at it.
// Switch: no_present_grid in mhr.ini turns it off.
class GridPacer {
public:
    // Fills `when` for the frame about to be presented (an id always, so the screen's times keep coming; a time only
    // on the grid); false: present it without the struct.
    //
    // Slots as gu-native's present_pacing.c (khorne-hub/gu-native, from MH4U for Android's app_native/present_pacing):
    //  - a frame's slot is the last one's plus n refreshes, or, if that is sooner than the margin from now, the first
    //    refresh that is not (that frame is shown a refresh late, once); after a hitch of more than a period the cadence
    //    starts again a refresh after it, so the frames after it don't carry its lateness;
    //  - the margin is what the compositor needs to take a buffer for a refresh: two refreshes to start (the display's
    //    presentation deadline isn't asked here), within half a refresh and three; a frame shown a refresh later than the
    //    others a second time within 30 s raises it by 2 ms for good. Before, the time asked was "now" whenever the last
    //    slot had passed: a buffer queued a few ms before a refresh missed it, and a 30 fps game showed its frames 16 and
    //    50 ms in turn;
    //  - frames that keep coming a whole refresh early (the game's limiter runs on its own clock) move the slots a
    //    refresh earlier once they have for 2 s (doubled each time within 10 s, up to 32 s): before, slots more than two
    //    frames ahead started over at "now", a visible jump each time;
    //  - the refresh period is measured from the times past presents reached the screen (once they span 2 s), not taken
    //    from vkGetRefreshCycleDurationGOOGLE alone (16.68 ms on a panel whose refreshes come every 16.667: slots chained
    //    on it drift half a refresh in 15 s), and every slot is put on the grid of the newest refresh seen;
    //  - those past times are read every half second, not every frame (each read is a call to SurfaceFlinger).
    bool next(nvn::VkContext* c, nvn::Window& w, int64_t period_ns, VkPresentTimeGOOGLE& when) {
        if (NVN_FLAG("no_present_grid") || !c->display_timing) return false;
        if (w.swapchain != swap_) start(c, w.swapchain);
        frame_rate(w, period_ns);
        const int64_t now = mono_ns();
        if (now - period_at_ >= 2'000'000'000) ask_period(c, now);
        if (get_past_ && now - past_at_ >= 500'000'000) read_past(c, now);
        const uint32_t id = 0x80000001u + 2 * counter_++;  // odd with the top bit: LsfgPacer's ids never look like these
        when.presentID = id;
        when.desiredPresentTime = 0;  // (no time: the present's timing is still recorded)
        const int64_t period = period_;
        int n = 1;
        if (period > 0 && period_ns > 0) {
            const double holds = static_cast<double>(period_ns) / static_cast<double>(period);
            n = static_cast<int>(std::lround(holds));
            if (std::fabs(holds - n) > 0.08) n = 1;
        }
        if (period > 0 && (!margin_ || std::llabs(period - margin_period_) > period / 20)) {  // (again at a new rate)
            margin_ = std::clamp<int64_t>(2 * period, period / 2, 3 * period);
            margin_period_ = period;
            margin_at_ = now;
            NVN_LOG("present grid: the screen refreshes every %.3f ms (%.1f Hz), margin %.1f ms\n", period / 1e6, 1e9 / period,
                    margin_ / 1e6);
        }
        if (n < 2 || vsync_ <= 0 || period <= 0) {  // not a whole fraction, or the grid not known yet: shown when ready
            last_slot_ = last_frame_slot_ = run_since_ = 0;
            anew_ = false;
            return true;
        }
        if (logged_n_ != n) {
            logged_n_ = n;
            NVN_LOG("present grid: %d refreshes a frame (%.1f fps)\n", n, 1e9 / (n * period));
        }
        const int64_t t = now + margin_;
        int64_t earliest = on_grid(t);  // the first refresh of the grid at or after now + margin
        if (earliest < t) earliest += period;
        if (last_slot_ && last_slot_ < now - 4 * period * n) {  // nothing presented for a while: a new start
            last_slot_ = last_frame_slot_ = run_since_ = moved_at_ = 0;
            anew_ = false;
        }
        if (last_slot_) last_slot_ = on_grid(last_slot_);  // (the slots taken, on the newest grid)
        if (last_frame_slot_) last_frame_slot_ = on_grid(last_frame_slot_);
        int64_t slot = std::max(earliest, last_slot_);
        const int64_t want = last_frame_slot_ + (anew_ ? period : n * period);
        const bool late = last_frame_slot_ && want < earliest;
        anew_ = late && earliest - want > period;
        if (!last_frame_slot_ || want < earliest) {
            if (moved_at_ && now - moved_at_ < 10'000'000'000) window_ = std::min<int64_t>(window_ * 2, 32'000'000'000);  // (moved too soon)
            moved_at_ = run_since_ = 0;
        } else {
            slot = std::max(slot, want);
            if (want - earliest >= period) {  // a whole refresh early
                if (!run_since_) run_since_ = now;
                if (now - run_since_ >= window_ && slot == want) {
                    slot -= period;  // (still not before `earliest`)
                    moved_at_ = now;
                    run_since_ = 0;
                }
            } else {
                run_since_ = 0;
            }
            slot = std::max(slot, last_slot_);
        }
        last_frame_slot_ = last_slot_ = slot;
        sent_[(id >> 1) % kRing] = {id, slot, period};
        when.desiredPresentTime = static_cast<uint64_t>(std::max<int64_t>(slot - period / 2, 0));
        return true;
    }

private:
    static constexpr uint32_t kRing = 64;
    struct Sent {
        uint32_t id = 0;
        int64_t slot = 0, period = 0;
    };
    static int64_t mono_ns() {
        timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return static_cast<int64_t>(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
    }
    void start(nvn::VkContext* c, VkSwapchainKHR swap) {
        swap_ = swap;
        vsync_ = past_at_ = asked_ = ref_ = 0;
        last_slot_ = last_frame_slot_ = run_since_ = moved_at_ = 0;
        anew_ = false;
        n_after_ = 0;
        for (Sent& e : sent_) e = {};
        get_past_ = reinterpret_cast<PFN_vkGetPastPresentationTimingGOOGLE>(
            vkGetDeviceProcAddr(c->device, "vkGetPastPresentationTimingGOOGLE"));
        get_refresh_ = reinterpret_cast<PFN_vkGetRefreshCycleDurationGOOGLE>(
            vkGetDeviceProcAddr(c->device, "vkGetRefreshCycleDurationGOOGLE"));
        ask_period(c, mono_ns());
    }
    // The period the system gives (the panel may change mode after a frame rate change: LTPO, heat): every 2 s. Another
    // rate than before is measured anew from the screen's times.
    void ask_period(nvn::VkContext* c, int64_t now) {
        period_at_ = now;
        VkRefreshCycleDurationGOOGLE d{};
        if (!get_refresh_ || get_refresh_(c->device, swap_, &d) != VK_SUCCESS || d.refreshDuration < 2'000'000 ||
            d.refreshDuration > 50'000'000)
            return;
        const int64_t a = static_cast<int64_t>(d.refreshDuration);
        if (!asked_ || std::llabs(a - asked_) > asked_ / 100) {
            period_ = a;
            ref_ = 0;
        }
        asked_ = a;
    }
    // The grid's refresh nearest t (the newest refresh seen and the period)
    int64_t on_grid(int64_t t) const {
        const int64_t d = t - vsync_, p = period_;
        return vsync_ + (d >= 0 ? (d + p / 2) / p : -((-d + p / 2) / p)) * p;
    }
    // When the presents reached the screen: the newest is the grid's phase, the oldest and newest 2 s apart give the
    // period; one of ours shown a refresh later than the others a second time within 30 s raises the margin.
    void read_past(nvn::VkContext* c, int64_t now) {
        past_at_ = now;
        VkPastPresentationTimingGOOGLE t[16];
        uint32_t n = 16;
        const VkResult r = get_past_(c->device, swap_, &n, t);
        if (r != VK_SUCCESS && r != VK_INCOMPLETE) return;
        for (uint32_t i = 0; i < n; i++) {
            const int64_t shown = static_cast<int64_t>(t[i].actualPresentTime);
            if (shown <= 0 || shown > now || now - shown > 2'000'000'000) continue;
            vsync_ = std::max(vsync_, shown);
            if (asked_ > 0 && (!ref_ || shown < ref_)) {
                ref_ = shown;
            } else if (asked_ > 0 && shown - ref_ >= 2'000'000'000) {  // the refreshes between the two, counted
                const int64_t k = (shown - ref_ + asked_ / 2) / asked_, m = k > 0 ? (shown - ref_ + k / 2) / k : 0;
                if (m && std::llabs(m - asked_) <= asked_ / 100) {
                    if (std::llabs(m - period_) > 20'000) NVN_LOG("present grid: the screen's refreshes come every %.4f ms\n", m / 1e6);
                    period_ = m;
                } else {
                    ref_ = shown;  // (not that rate: measured anew)
                }
            }
            const Sent& s = sent_[(t[i].presentID >> 1) % kRing];
            if (!(t[i].presentID & 0x80000000u) || !(t[i].presentID & 1u) || s.id != t[i].presentID || !s.slot) continue;
            // What a present reports is its slot's refresh plus what the display adds (some report every frame a whole
            // refresh after its slot, steady all the same): late is against the least of the last 32 (shown - slot).
            after_[n_after_++ % 32] = shown - s.slot;
            int64_t base = INT64_MAX;
            for (int a = 0; a < std::min(n_after_, 32); a++) base = std::min(base, after_[a]);
            const bool late = n_after_ >= 8 && shown - s.slot > base + s.period / 2;
            const bool again = late && last_late_ && now - last_late_ < 30'000'000'000;
            if (late) last_late_ = now;
            if (again && now - margin_at_ > 10'000'000'000 && margin_ && margin_ < 3 * s.period) {
                last_late_ = 0;
                margin_ = std::min<int64_t>(margin_ + 2'000'000, 3 * s.period);
                NVN_LOG("present grid: a frame %.1f ms late, the margin is now %.1f ms\n", (shown - s.slot - base) / 1e6,
                        margin_ / 1e6);
            }
        }
    }
    // The game's frame rate as the window's: the highest it ran at in the last 5 s (a 60 <-> 30 switch every few
    // seconds must not send an LTPO panel up and down with it).
    void frame_rate(nvn::Window& w, int64_t period_ns) {
        const int fps = period_ns > 0 ? static_cast<int>(1e9 / static_cast<double>(period_ns) + 0.5) : 0;
        if (fps < 10 || fps > 240 || !w.native_window) return;
        const int64_t now = mono_ns();
        if (fps >= top_ || now - top_at_ > 5'000'000'000) {
            top_ = fps;
            top_at_ = now;
        }
        if (top_ == set_ && w.native_window == set_for_) return;
        using SetRate = int (*)(ANativeWindow*, float, int8_t);
        static SetRate set_rate = [] {
            void* h = dlopen("libnativewindow.so", RTLD_NOW);  // API 30; -landroid doesn't carry it
            return h ? reinterpret_cast<SetRate>(dlsym(h, "ANativeWindow_setFrameRate")) : nullptr;
        }();
        const int r = set_rate ? set_rate(static_cast<ANativeWindow*>(w.native_window), static_cast<float>(top_), 1) : -1;
        NVN_LOG("present grid: window frame rate %d fps%s\n", top_, r ? " (not taken)" : "");
        set_ = top_;
        set_for_ = w.native_window;
        period_at_ = 0;  // the panel may switch within a few frames: ask its period at the next present
    }

    VkSwapchainKHR swap_ = VK_NULL_HANDLE;
    PFN_vkGetPastPresentationTimingGOOGLE get_past_ = nullptr;
    PFN_vkGetRefreshCycleDurationGOOGLE get_refresh_ = nullptr;
    int64_t asked_ = 0, period_ = 0, period_at_ = 0, ref_ = 0, vsync_ = 0, past_at_ = 0;  // the screen's refreshes
    int64_t margin_ = 0, margin_period_ = 0, margin_at_ = 0, last_late_ = 0;
    int64_t after_[32]{};
    int n_after_ = 0;
    int64_t last_slot_ = 0, last_frame_slot_ = 0, run_since_ = 0, moved_at_ = 0, window_ = 2'000'000'000;  // the cadence
    bool anew_ = false;
    int64_t top_at_ = 0;
    uint32_t counter_ = 0;
    int top_ = 0, set_ = 0, logged_n_ = 0;
    void* set_for_ = nullptr;
    Sent sent_[kRing];
};
GridPacer g_grid_pacer;
}  // namespace

namespace {
// The picture on screen: frame generation's pictures, then the real one (blit to a swapchain image and present). On
// NvnSubmit after the pacing, or with asynchronous presentation on the Presenter thread (see nvn::present).
// source: what to read of t without the executor's lock (hold_present), let go of as this returns; nullptr: with the lock.
// frame, done_at: whose picture it is and when NvnSubmit was done with it (frame_probe.h).
void show(nvn::Window& w, nvn::Texture* t, const nvn::PresentSource* source, uint64_t frame,
          std::chrono::steady_clock::time_point done_at) {
    using namespace nvn;
    struct Release {
        const PresentSource* source;
        ~Release() {
            lsfg::handed_over(false);
            let_submits_go();
            if (source) release_present(*source);
        }
    } release{source};
    VkContext* c = vk();
    std::lock_guard present_lock(g_present_mutex);
    if (!w.swapchain) return;
    hud::real_frame(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
    // LSFG 2x encendido: antes del real, el frame intermedio (lsfg/framegen.cpp).
    uint32_t generated_id = 0;
    const int64_t generated_ns = lsfg::present_generated(w, t, &generated_id, source, frame, [](uint32_t id, int64_t now, int64_t refresh) {
        if (NVN_FLAG("no_frame_slots") || live_margin_ns() >= 0) return int64_t{0};
        return g_frame_slots.plan(id, now, refresh, g_frame_period_ns.load(std::memory_order_relaxed));
    });
    const int64_t done_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(done_at.time_since_epoch()).count();
    if (generated_ns) g_lsfg_pacer.queued_generated(generated_id, generated_ns, done_ns);
    g_screen_times.margin_ns = g_frame_slots.after_ns();
    g_screen_times.frame(frame, done_ns, generated_id, generated_ns);
    PresentSlot& slot = g_presenter.slots[g_presenter.next];
    g_presenter.next = (g_presenter.next + 1) % kPresentSlots;

    probe::Timer show_timer(probe::kShow);
    {
        probe::Timer timer(probe::kShowFence);
        vkWaitForFences(c->device, 1, &slot.done, VK_TRUE, UINT64_MAX);  // el de hace kPresentSlots frames
    }
    if (std::exchange(slot.stamped, false)) {
        uint64_t s[2];
        const uint64_t mask = probe::g_stamp_mask.load(std::memory_order_relaxed);
        const double ns = c->props.limits.timestampPeriod;
        if (vkGetQueryPoolResults(c->device, slot.stamps, 0, 2, sizeof s, s, sizeof s[0], VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
            probe::gpu_span(static_cast<uint64_t>(static_cast<double>(s[0] & mask) * ns),
                            static_cast<uint64_t>(static_cast<double>(s[1] & mask) * ns), probe::kSpanPresent, slot.frame);
    }
    FlashProbe& probe = g_probes[&slot - g_presenter.slots];
    // Las muestras de cualquier juego de present ya terminado, no solo las de este (el de hace kPresentSlots frames): el
    // del frame anterior suele estarlo ya, y así la traza cae 2 frames después del destello y no 4 (el 5-11 llegó tarde:
    // en el frame trazado el cazador ya estaba en el suelo).
    for (int k = 0; k < kPresentSlots; k++)
        if (&g_probes[k] == &probe || vkGetFenceStatus(c->device, g_presenter.slots[k].done) == VK_SUCCESS)
            check_probe(g_probes[k]);
    uint32_t image = 0;
    probe::Timer image_timer(probe::kShowImage);
    VkResult r = vkAcquireNextImageKHR(c->device, w.swapchain, UINT64_MAX, slot.acquired, VK_NULL_HANDLE, &image);
    image_timer.stop();
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
        NVN_LOG("vkAcquireNextImageKHR: %s\n", vk_result_name(r));
        return;  // el fence sigue señalado (se reinicia después): este contexto no se queda esperando para siempre
    }
    vkResetFences(c->device, 1, &slot.done);

    // El blit lee la imagen de la textura: desde grabarlo hasta enviarlo, con el lock del ejecutor. Así, si el
    // juego la retira, se libera tras un envío del ejecutor posterior a este (va detrás en la cola).
    // (With source, no lock: the executor keeps what it names until this present is on the queue.)
    std::unique_lock executor_lock(executor_mutex(), std::defer_lock);
    const auto take_lock = [&] {
        probe::Timer lock_timer(probe::kShowLock);
        executor_lock.lock();
    };
    if (!source) take_lock();
    probe::Timer record_timer(probe::kShowRecord);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkResetCommandBuffer(slot.cmd, 0);
    vkBeginCommandBuffer(slot.cmd, &bi);
    if (NVN_FLAG("perf_stats") && probe::g_stamp_mask.load(std::memory_order_relaxed)) {
        if (!slot.stamps) {
            VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qi.queryCount = 2;
            if (vkCreateQueryPool(c->device, &qi, nullptr, &slot.stamps) != VK_SUCCESS) slot.stamps = VK_NULL_HANDLE;
        }
        slot.stamped = slot.stamps != VK_NULL_HANDLE;
        slot.frame = frame;
        if (slot.stamped) {
            vkCmdResetQueryPool(slot.cmd, slot.stamps, 0, 2);
            vkCmdWriteTimestamp(slot.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, slot.stamps, 0);
        }
    }
    {  // lo que pintaron los envíos anteriores (en vuelo, misma cola), visible para el blit
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(slot.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                             &mb, 0, nullptr, 0, nullptr);
    }
    barrier(slot.cmd, w.images[image], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    bool direct = false;
    if (source) {
        VkExtent2D out;
        VkOffset2D at;
        picture_rect(w.extent, &out, &at);
        direct = fsr::record_direct(slot.cmd, source->view, source->size, source->viewport, w.images[image], w.format, out, at, w.extent);
        if (direct) probe::add(probe::kShowDirect, 0);
        else take_lock();  // (a setting changed since: the old way)
    }
    // Lo que el juego dibujó en la textura de la ventana, escalado a la pantalla; si aún no hay
    // imagen (no se ha dibujado nada), su último color de borrado.
    if (!direct && (!t || !blit_to_swapchain(*t, w.crop, w.images[image], w.format, w.extent, slot.cmd))) {
        VkClearColorValue color{};
        if (t && t->cleared) memcpy(color.float32, t->clear_color, sizeof color.float32);
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(slot.cmd, w.images[image], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &range);
    }
    if (t && NVN_FLAG("capture_flash")) record_probe(probe, slot.cmd, *t, w.crop);
    hud::record(slot.cmd, w.images[image], w.extent, w.format);  // FPS y gráfica, encima del frame
    barrier(slot.cmd, w.images[image], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    if (slot.stamped) vkCmdWriteTimestamp(slot.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.stamps, 1);
    vkEndCommandBuffer(slot.cmd);

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &slot.acquired;
    si.pWaitDstStageMask = &wait_stage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &slot.cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &slot.rendered;
    {
        if (source && submits_held()) vk_queue_mutex().lock_now();
        else vk_queue_mutex().lock();
        std::lock_guard queue_lock(vk_queue_mutex(), std::adopt_lock);
        vkQueueSubmit(c->queue, 1, &si, slot.done);
    }
    let_submits_go();
    if (executor_lock.owns_lock()) executor_lock.unlock();
    record_timer.stop();
    probe::add(probe::kShowToQueue, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now() - done_at).count()));

    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &slot.rendered;
    pi.swapchainCount = 1;
    pi.pSwapchains = &w.swapchain;
    pi.pImageIndices = &image;
    // Con un generado delante, el real no antes de un refresco después: con los dos listos en el mismo refresco,
    // el compositor de Android se queda con el más nuevo y tira el otro (en pantalla seguían saliendo 30).
    // <datos>/lsfg_margen (ms) añade margen en vivo por si el generado aún no está en pantalla a esa hora.
    VkPresentTimeGOOGLE when{};
    VkPresentTimesInfoGOOGLE times{VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE};
    if (generated_ns && c->display_timing) {
        when.presentID = generated_id + 1;  // par: el real detrás del generado generated_id
        when.desiredPresentTime =
            static_cast<uint64_t>(generated_ns + lsfg::spacing_ns() + g_lsfg_pacer.margin_ns(c->device, w.swapchain));
        if (const int64_t at = g_frame_slots.real(generated_id)) when.desiredPresentTime = static_cast<uint64_t>(at);
        times.swapchainCount = 1;
        times.pTimes = &when;
        pi.pNext = &times;
    } else if (!generated_ns && g_grid_pacer.next(c, w, g_frame_period_ns.load(std::memory_order_relaxed), when)) {
        times.swapchainCount = 1;
        times.pTimes = &when;
        pi.pNext = &times;
    }
    if (source && generated_ns) {
        probe::Timer timer(probe::kShowGenerated);
        lsfg::wait_presented();
    }
    {
        probe::Timer timer(probe::kShowQueue);
        {
            probe::Timer lock_timer(probe::kShowQueueLock);
            vk_queue_mutex().lock_now();  // (after its own submit, above: slot.rendered)
        }
        std::lock_guard queue_lock(vk_queue_mutex(), std::adopt_lock);
        const int64_t handed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now().time_since_epoch()).count();
        g_screen_times.real(done_ns, handed_ns, static_cast<int64_t>(when.desiredPresentTime));
        if (generated_ns) g_frame_slots.handed_real(generated_id, handed_ns);
        vkQueuePresentKHR(c->queue, &pi);
    }
    lsfg::presented(source ? slot.done : VK_NULL_HANDLE);
    w.presented++;
    if (w.presented == 60) nvn::driver::works();  // (un driver del usuario que ya ha dibujado: se queda elegido)
}

// Asynchronous presentation (Settings → Performance, async_present; Eden's option of the same name): NvnSubmit hands the
// frame to this thread after its pacing and goes on with the next frame's command lists while this one waits for a
// swapchain image, makes the generated pictures and presents. One frame at most: NvnSubmit waits for the last one before
// it paces the next (so the game's window texture is never drawn over before its blit is on the queue).
struct AsyncPresenter {
    std::mutex m;
    std::condition_variable cv;
    nvn::Window* window = nullptr;
    nvn::Texture* texture = nullptr;
    nvn::PresentSource source;
    bool direct = false;  // (source: without the executor's lock)
    uint64_t frame = 0;
    std::chrono::steady_clock::time_point done_at{};
    bool busy = false, started = false;

    void wait_idle() {
        std::unique_lock lock(m);
        cv.wait(lock, [&] { return !busy; });
    }
    void post(nvn::Window& w, nvn::Texture* t, const nvn::PresentSource* from, uint64_t number) {
        std::lock_guard lock(m);
        if (!started) {
            started = true;
            std::thread([this] { loop(); }).detach();  // (lives as long as the process)
        }
        window = &w;
        texture = t;
        direct = from != nullptr;
        if (from) source = *from;
        frame = number;
        done_at = std::chrono::steady_clock::now();
        busy = true;
        cv.notify_all();
    }
    void loop() {
        pthread_setname_np(pthread_self(), "Presenter");
        nvn::pin_critical_thread();
        std::unique_lock lock(m);
        for (;;) {
            cv.wait(lock, [&] { return window != nullptr; });
            nvn::Window* w = std::exchange(window, nullptr);
            nvn::Texture* t = texture;
            const nvn::PresentSource from = source;
            const bool held = direct;
            const uint64_t number = frame;
            const auto at = done_at;
            lock.unlock();
            show(*w, t, held ? &from : nullptr, number, at);
            lock.lock();
            busy = false;
            cv.notify_all();
        }
    }
};
AsyncPresenter g_presenter_thread;
}  // namespace

void nvn::present(Window& w, int index) {
    VkContext* c = vk();
    if (!c || index < 0 || index >= static_cast<int>(w.textures.size())) return;
    // Without the executor's lock when it can (hold_present; <data>/no_direct_present, live: with it, as before), frame
    // generation included (<data>/no_direct_framegen, live: with it). The flash detector reads the texture itself: with it.
    PresentSource source;
    Texture* held = nullptr;  // (the texture source is of)
    const auto hold = [&](Texture* t) {
        const bool direct = t && !NVN_FLAG("no_direct_present") && !(NVN_FLAG("lsfg") && NVN_FLAG("no_direct_framegen")) &&
                            !NVN_FLAG("capture_flash") && hold_present(*t, w.crop, w.format, w.extent, &source);
        held = direct ? t : nullptr;
        return direct;
    };
    // The motion search on the NPU begins here, as the frame ends: it has the rest of the Presenter's work on the last frame
    // and the frame limit's sleep to itself, and is done as a rule when this picture is due. After either of those it came
    // late, the Presenter was done later for it, and the next one was late again (<data>/no_early_framegen, live: so).
    const VkSwapchainKHR swapchain = w.swapchain;
    const bool early = lsfg::wants_early() && swapchain && NVN_FLAG("async_present") && !NVN_FLAG("no_early_framegen");
    if (early && hold(g_textures.get(w.textures[index]))) lsfg::prepare(w, source);
    {
        probe::Timer timer(probe::kPresenterBusy);
        g_presenter_thread.wait_idle();  // (the last frame's present, with asynchronous presentation: done first)
    }
    Texture* t = nullptr;
    {
        std::lock_guard present_lock(g_present_mutex);
        follow_native_window(w);
        t = g_textures.get(w.textures[index]);
    }
    if (held && (held != t || swapchain != w.swapchain)) release_present(source), held = nullptr;  // (another window since)
    // Intervalo de presentación de NVN (NieR pide 2: 30 fps, como en la Switch). FIFO solo garantiza
    // uno por vsync, así que el resto lo pone este ritmo. El reloj del juego mide tiempo real (pasos de 1/60 s,
    // entre 1 y 2 por frame): a 60 va a su velocidad, y por debajo de 30 a cámara lenta (eso es NieR; MH Rise mide su
    // paso, ver GameClock). Con <datos>/60fps se fuerza el intervalo 1 (y, en MH Rise, MaxFps 60). Sin el lock del
    // ejecutor: dormido con él, los hilos del juego que esperaban un sync se quedaban parados hasta 33 ms.
    {
        using clock = std::chrono::steady_clock;
        static clock::time_point next = clock::now();
        static int64_t logged_period = 0;
        const int cap = fps_cap();
        const float game_fps = game_max_fps(cap);
        // Con límite, el frame dura lo que pide (lo que el juego tenga de MaxFps; sin su reloj, el límite tal cual); sin él,
        // el intervalo de NVN que pide el juego (x 16,7 ms)
        const float fps = cap ? (game_fps > 0.0f ? game_fps : static_cast<float>(cap)) : 0.0f;
        const int64_t period_ns = fps > 0.0f ? static_cast<int64_t>(1e9 / fps) : 16'666'667LL * std::max(w.present_interval, 1);
        g_frame_period_ns.store(period_ns, std::memory_order_relaxed);
        // The budget the resolution works to: the game asks for 60 fps (interval 1) in loads and for a few frames after
        // them, and against 16.7 ms the title screen's GPU time stepped the resolution down for nothing. Only the menu's
        // own limit above 30 makes it the target.
        dynamic_resolution(cap > 30 ? period_ns : std::max<int64_t>(period_ns, 33'333'333));
        game_tweaks();
        if (period_ns != logged_period) {
            NVN_LOG("ritmo de presentación: %.1f ms por frame (%.0f fps)%s\n", period_ns / 1e6, 1e9 / period_ns,
                    cap ? " (límite del menú)" : "");
            logged_period = period_ns;
        }
        // Above 60 (experimental): the step the game takes, a few times, to see that it goes at its speed (a step
        // under one 60 Hz frame) rather than faster (a step held at one frame: everything would run fast)
        if (cap > 60) {
            static int told = 0;
            static clock::time_point last_told{};
            if (told < 6 && clock::now() - last_told > std::chrono::seconds(5))
                if (const GameClock* gc = game_clock()) {
                    told++;
                    last_told = clock::now();
                    NVN_LOG("above 60: limit %d, the game's step %.2f frames of 60 Hz (%.1f ms a loop)%s\n", cap,
                            gc->dt * 60.0f, gc->frame_ms,
                            gc->dt * 60.0f > 0.98f ? ": held at one frame, the game may run fast" : ": its own speed");
                }
        }
        const auto period = std::chrono::nanoseconds(period_ns);
        // Con frames de más de 20 ms se despierta 2 ms antes (FIFO pone el resto). A 60, en `next`: un frame de menos de
        // 16,7 ms le cuenta al juego como uno entero y lo aceleraría un poco.
        const auto early = std::chrono::milliseconds(period_ns > 20'000'000 ? 2 : 0);
        auto now = clock::now();
        if (now < next - early) {
            probe::Timer timer(probe::kPace);
            std::this_thread::sleep_until(next - early);
        }
        next = std::max(next + period, clock::now() + period / 2);
    }
    if (!w.swapchain && held) release_present(source);
    if (!w.swapchain) {  // sin ventana (en segundo plano): el juego sigue a su ritmo, sin presentar
        std::lock_guard executor_lock(executor_mutex());
        next_frame();
        return;
    }
    if (NVN_FLAG("async_present")) {
        const bool direct = held || hold(t);
        lsfg::handed_over(true);
        g_presenter_thread.post(w, t, direct ? &source : nullptr, frame_number());
    } else {
        if (held) release_present(source);  // (turned off since)
        show(w, t, nullptr, frame_number(), std::chrono::steady_clock::now());
    }
    {
        probe::Timer lock_timer(probe::kFrameLock);
        std::lock_guard executor_lock(executor_mutex());  // el frame del ejecutor y sus volcados
        lock_timer.stop();
        probe::Timer timer(probe::kFrameEnd);
        debug_dump_frame(t);
        next_frame();
    }
    log_pace(w);
    // Rendimiento: frames por segundo cada ~5 s.
    static auto window_start = std::chrono::steady_clock::now();
    static uint64_t window_frames = 0;
    window_frames++;
    auto now = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(now - window_start).count();
    if (secs >= 5.0) {
        if (NVN_FLAG("verbose_log")) {
            NVN_LOG("%.1f fps (frame %llu)\n", window_frames / secs, static_cast<unsigned long long>(w.presented));
            // El reloj del juego: su MaxFps, lo que midió de la última vuelta y el paso que dio (a 60 fps, ~16,7 ms y 1).
            if (const GameClock* c = game_clock())
                NVN_LOG("reloj del juego: MaxFps %.0f, vuelta %.1f ms, paso %.2f frames de 60 Hz (%.4f s)\n", c->max_fps,
                        c->frame_ms, c->dt * 60.0f, c->dt);
        }
        window_start = now;
        window_frames = 0;
    }
}

extern "C" {

void nvnWindowBuilderSetDefaults(WindowBuilder* b) {
    memset(b, 0, sizeof *b);
    b->present_interval = 1;
}
void nvnWindowBuilderSetDevice(WindowBuilder* b, void* device) { b->device = device; }
void nvnWindowBuilderSetNativeWindow(WindowBuilder* b, void* native_window) { b->native_window = native_window; }
void nvnWindowBuilderSetPresentInterval(WindowBuilder* b, int interval) { b->present_interval = interval; }
void nvnWindowBuilderSetTextures(WindowBuilder* b, int count, void* const* textures) {
    b->texture_count = count;
    b->textures = textures;
}

nvn::Boolean nvnWindowInitialize(void* window, const WindowBuilder* b) {
    nvn::Window& w = nvn::g_windows.create(window);
    w.native_window = b->native_window;
    w.present_interval = b->present_interval;
    NVN_LOG("ventana con intervalo de presentación %d\n", w.present_interval);
    w.textures.assign(b->textures, b->textures + b->texture_count);
    return create_swapchain(w) ? 1 : 0;
}
void nvnWindowFinalize(void* window) { nvn::g_windows.destroy(window); }
int nvnWindowGetPresentInterval(const void* window) {
    nvn::Window* w = nvn::g_windows.get(window);
    return w ? w->present_interval : 1;
}
void nvnWindowSetPresentInterval(void* window, int interval) {
    static int last = -1;
    if (interval != last) NVN_LOG("intervalo de presentación %d\n", interval), last = interval;
    if (nvn::Window* w = nvn::g_windows.get(window)) w->present_interval = interval;
}
int nvnWindowGetNumTextures(const void* window) {
    nvn::Window* w = nvn::g_windows.get(window);
    return w ? static_cast<int>(w->textures.size()) : 0;
}
void nvnWindowSetCrop(void* window, int x, int y, int w, int h) {
    nvn::Window* win = nvn::g_windows.get(window);
    if (!win) return;
    static VkRect2D logged{};  // DEPURACIÓN: cada recorte nuevo
    const VkRect2D crop{{x, y}, {static_cast<uint32_t>(std::max(w, 0)), static_cast<uint32_t>(std::max(h, 0))}};
    if (memcmp(&crop, &logged, sizeof crop) != 0) NVN_LOG("recorte de la ventana %d,%d %dx%d\n", x, y, w, h), logged = crop;
    win->crop = crop;
    note_window_size(w, h);
}
// NVNrectangle: x, y, ancho, alto.
void nvnWindowGetCrop(const void* window, int* rect) {
    const nvn::Window* w = nvn::g_windows.get(window);
    rect[0] = w ? w->crop.offset.x : 0, rect[1] = w ? w->crop.offset.y : 0;
    rect[2] = w ? static_cast<int>(w->crop.extent.width) : 0, rect[3] = w ? static_cast<int>(w->crop.extent.height) : 0;
}
void nvnWindowSetDebugLabel(void*, const char*) {}

}  // extern "C"

NVN_PROC(nvnWindowBuilderSetDefaults);
NVN_PROC(nvnWindowBuilderSetDevice);
NVN_PROC(nvnWindowBuilderSetNativeWindow);
NVN_PROC(nvnWindowBuilderSetPresentInterval);
NVN_PROC(nvnWindowBuilderSetTextures);
NVN_PROC(nvnWindowInitialize);
NVN_PROC(nvnWindowFinalize);
NVN_PROC(nvnWindowGetPresentInterval);
NVN_PROC(nvnWindowSetPresentInterval);
NVN_PROC(nvnWindowGetNumTextures);
NVN_PROC(nvnWindowSetCrop);
NVN_PROC(nvnWindowGetCrop);
NVN_PROC(nvnWindowSetDebugLabel);
