// See game_frame.h.
//
// The camera: via.Camera.set_AspectRatio on the main view's camera, through the VM's Invoke with the shape boxed as a
// System.Single, the same way a script's call goes. The game puts its 16:9 back as it updates the camera, so it is set
// after that, in BeginRendering, every frame; and back to 16:9 once when the aspect ratio returns to it.
//
// Rise's field of view is across the width: a wider shape alone keeps the width and cuts the height (with the game's
// window widened too: game_window.cpp). So the field of view is widened as much as the shape (tan of its half angle
// times the shape over 16:9), and the picture keeps the game's height with more at the sides. The game's own value is the base each frame; when it didn't set one since
// ours, the base stays the one before.

#include "loader/game_frame.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "loader/game_window.h"
#include "loader/imports.h"
#include "loader/rise_build.h"
#include "loader/tdb71.h"
#include "loader/tls.h"

namespace game_frame {
namespace {

constexpr float kGameAspect = 16.0f / 9.0f;

const Module* g_main = nullptr;
std::unique_ptr<rise::Tdb> g_tdb;
bool g_hooked = false;                 // (BeginRendering's entry is ours)

struct Camera {
    bool tried = false, ok = false, applied = false;
    uintptr_t main_view = 0, view_camera = 0;  // native getters
    uint32_t set_aspect = 0, single = 0;       // the setter's TDB row, System.Single's type
    uint32_t get_fov = 0, set_fov = 0;
    float base_fov = 0, our_fov = 0;           // the game's field of view, and the one we last set
    float (*picture_aspect)() = nullptr;       // libnnsdk's: the shape the picture is shown at
    float (*output_aspect)() = nullptr;        // and the shape of the game's own frame
} g_camera;

uint32_t g_get_projection = 0;  // via.Camera.get_ProjectionMatrix, for the log
unsigned g_frames = 0;

// The native function of a TDB method, checked to be in main's code
uintptr_t native(size_t method) {
    const intptr_t base = static_cast<intptr_t>(g_main->addr(rise::build::kPlayerUpdateRva)) -
                          rise::read<int32_t>(g_tdb->methods, rise::build::kPlayerUpdateMethod * 12 + 8);
    const int32_t offset = rise::read<int32_t>(g_tdb->methods, method * 12 + 8);
    const uintptr_t address = static_cast<uintptr_t>(base + offset);
    const uintptr_t text = g_main->addr(g_main->seg_off[0]);
    if (!offset || address < text || address >= text + g_main->seg_size[0] || address % 4)
        throw std::runtime_error("a native function is not where the TDB says");
    return address;
}

// The VM context of this thread (0: not a thread of the game's VM)
uintptr_t vm_context() {
    size_t words = 0;
    const uintptr_t* layout = tls::observed_layout(words);
    if (!layout || words <= 4) return 0;
    int32_t index;
    memcpy(&index, reinterpret_cast<const char*>(layout) + 0x20, sizeof index);
    const uintptr_t vm = *reinterpret_cast<const uintptr_t*>(g_main->addr(rise::build::kVmSlot));
    if (!vm || index < 0 || static_cast<uint32_t>(index) >= *reinterpret_cast<const uint32_t*>(vm + 0x410)) return 0;
    const auto* table = *reinterpret_cast<const uintptr_t* const*>(vm + 0x408);
    return table ? table[index] : 0;
}

// Runs a method through the VM with its arguments boxed; false if the game threw (cleared, as a script's call does)
bool invoke(uintptr_t context, uint32_t method, uintptr_t receiver, const uintptr_t* arguments, uint32_t count,
            uintptr_t* result = nullptr) {
    auto* exception_frame = *reinterpret_cast<uint8_t**>(context + 0x50);
    if (!exception_frame || *reinterpret_cast<uintptr_t*>(exception_frame + 0x18)) return false;
    using Invoke = uintptr_t (*)(uintptr_t, const uint8_t*, uintptr_t, const uintptr_t*, uint32_t);
    const uintptr_t returned = reinterpret_cast<Invoke>(g_main->addr(rise::build::kInvoke))(
        context, g_tdb->methods.data() + 12ull * method, receiver, arguments, count);
    auto& exception = *reinterpret_cast<uintptr_t*>(exception_frame + 0x18);
    if (result) *result = returned;
    if (!exception) return true;
    exception = 0;
    return false;
}

// Where a boxed value's bytes start (0: not a box we can read)
uintptr_t box_payload(uintptr_t box) {
    const uintptr_t info = box ? *reinterpret_cast<const uintptr_t*>(box) : 0;
    const int32_t offset = info ? *reinterpret_cast<const int32_t*>(info - 8) : 0;
    return offset >= 16 && offset <= 64 ? box + offset : 0;
}

// A boxed System.Single
uintptr_t box_single(uintptr_t context, float value) {
    using Allocate = uintptr_t (*)(uintptr_t, const uint8_t*, int);
    const uintptr_t box = reinterpret_cast<Allocate>(g_main->addr(rise::build::kAllocate))(
        context, g_tdb->types.data() + 72ull * g_camera.single, 0);
    const uintptr_t payload = box_payload(box);
    if (!payload) return 0;
    memcpy(reinterpret_cast<void*>(payload), &value, sizeof value);
    return box;
}

void resolve_camera() {
    g_camera.tried = true;
    try {
        g_camera.picture_aspect = reinterpret_cast<float (*)()>(nnsdk_symbol("nnsdk_picture_aspect"));
        g_camera.output_aspect = reinterpret_cast<float (*)()>(nnsdk_symbol("nnsdk_output_aspect"));
        const uint32_t camera = g_tdb->find("via.Camera");
        g_camera.single = g_tdb->find("System.Single");
        g_camera.set_aspect = camera ? g_tdb->lookup_method(camera, "set_AspectRatio", 1) : 0;
        if (!g_camera.picture_aspect || !g_camera.output_aspect || !g_camera.set_aspect || !g_camera.single)
            throw std::runtime_error("no via.Camera.set_AspectRatio");
        g_get_projection = g_tdb->lookup_method(camera, "get_ProjectionMatrix", 0);
        g_camera.get_fov = g_tdb->lookup_method(camera, "get_FOV", 0);
        g_camera.set_fov = g_tdb->lookup_method(camera, "set_FOV", 1);
        if (!g_camera.get_fov || !g_camera.set_fov) printf("[wide] no via.Camera FOV: the picture keeps its width, not its height\n");
        g_camera.main_view = native(rise::build::kMainViewMethod);
        g_camera.view_camera = native(rise::build::kViewCameraMethod);
        g_camera.ok = true;
        printf("[wide] via.Camera.set_AspectRatio found\n");
    } catch (const std::exception& e) {
        printf("[wide] the camera's shape stays the game's: %s\n", e.what());
    }
}

// Every few seconds while the shape isn't 16:9: the projection's scale across and down (16:9 and 21:9 side by side say
// which one the wider shape changed: only the first should)
void log_projection(uintptr_t context, uintptr_t camera, float shape) {
    if (++g_frames % 300 != 1 || !g_get_projection) return;
    uintptr_t boxed = 0;
    if (!invoke(context, g_get_projection, camera, nullptr, 0, &boxed)) return;
    const uintptr_t payload = box_payload(boxed);
    if (!payload) return;
    float m[16];
    memcpy(m, reinterpret_cast<const void*>(payload), sizeof m);
    printf("[wide] projection: across %.4f, down %.4f (picture %.3f)\n", m[0], m[5], shape);
}

// The field of view widened by `factor` (1: the game's own back)
void widen_fov(uintptr_t context, uintptr_t camera, float factor) {
    if (!g_camera.get_fov || !g_camera.set_fov) return;
    uintptr_t boxed = 0;
    if (!invoke(context, g_camera.get_fov, camera, nullptr, 0, &boxed)) return;
    const uintptr_t payload = box_payload(boxed);
    if (!payload) return;
    float now;
    memcpy(&now, reinterpret_cast<const void*>(payload), sizeof now);
    if (!(now > 0.0f && now < 179.0f)) return;
    if (g_camera.our_fov == 0 || std::fabs(now - g_camera.our_fov) > 1e-4f) g_camera.base_fov = now;  // (the game's)
    const bool degrees = g_camera.base_fov > 3.2f;
    const float half = (degrees ? g_camera.base_fov * 3.14159265f / 180.0f : g_camera.base_fov) / 2;
    float wanted = 2 * std::atan(std::tan(half) * factor);
    if (degrees) wanted = wanted * 180.0f / 3.14159265f;
    wanted = std::min(wanted, degrees ? 170.0f : 2.96f);
    const uintptr_t value = box_single(context, wanted);
    if (value && invoke(context, g_camera.set_fov, camera, &value, 1)) g_camera.our_fov = factor == 1.0f ? 0 : wanted;
}

// The picture's shape for the camera when it isn't the game's 16:9, put back to 16:9 once when it returns
void update_camera(uintptr_t context) {
    if (!g_camera.tried) resolve_camera();
    if (!g_camera.ok) return;
    // Two ways to a wider picture: the game rendering at that shape itself (its window patched: game_window.cpp), or its
    // 16:9 frame stretched wider. Only the second needs the camera's shape set (the game's own follows its window). Both
    // need the field of view widened: Rise's is across the width, so with the window alone a wider frame kept the same
    // view across and lost some of it up and down (the picture looked shorter, not wider). Widened by the shape over
    // 16:9, the height of the view stays the game's and the sides show more.
    const float shape = g_camera.picture_aspect();
    const float stretch = shape / g_camera.output_aspect();
    const bool sane = shape > 0.5f && shape < 6.0f;
    const bool stretched = sane && std::fabs(stretch - 1.0f) > 0.01f;
    const float factor = sane ? shape / kGameAspect : 1.0f;
    const bool wide = std::fabs(factor - 1.0f) > 0.01f;
    if (!wide && !g_camera.applied) {
        if (std::fabs(shape / kGameAspect - 1.0f) <= 0.01f && g_frames++ % 300 != 0) return;  // (16:9: now and then)
        if (std::fabs(shape / kGameAspect - 1.0f) > 0.01f && ++g_frames % 300 != 1) return;
        using Get = uintptr_t (*)(uintptr_t, uintptr_t);
        const uintptr_t slot = *reinterpret_cast<const uintptr_t*>(g_main->addr(rise::build::kSceneSlot));
        const uintptr_t scene = slot ? *reinterpret_cast<const uintptr_t*>(slot) : 0;
        const uintptr_t view = scene ? reinterpret_cast<Get>(g_camera.main_view)(context, scene) : 0;
        const uintptr_t camera = view ? reinterpret_cast<Get>(g_camera.view_camera)(context, view) : 0;
        if (camera) g_frames = 0, log_projection(context, camera, shape);
        return;
    }
    using Get = uintptr_t (*)(uintptr_t, uintptr_t);
    const uintptr_t slot = *reinterpret_cast<const uintptr_t*>(g_main->addr(rise::build::kSceneSlot));
    const uintptr_t scene = slot ? *reinterpret_cast<const uintptr_t*>(slot) : 0;
    const uintptr_t view = scene ? reinterpret_cast<Get>(g_camera.main_view)(context, scene) : 0;
    const uintptr_t camera = view ? reinterpret_cast<Get>(g_camera.view_camera)(context, view) : 0;
    if (!camera) {
        static bool told = false;
        if (!told) printf("[wide] no main camera yet (scene %#lx, view %#lx)\n", scene, view), told = true;
        return;
    }
    // (the camera's shape: the stretched frame's, else the game's own frame's, which is its window's)
    const float aspect = stretched ? shape : wide ? g_camera.output_aspect() : kGameAspect;
    const uintptr_t boxed = box_single(context, aspect);
    if (!boxed || !invoke(context, g_camera.set_aspect, camera, &boxed, 1)) {
        static bool told = false;
        if (!told) printf("[wide] the camera's set_AspectRatio failed (%s)\n", boxed ? "the game threw" : "no box"), told = true;
        return;
    }
    widen_fov(context, camera, wide ? factor : 1.0f);
    if (wide) log_projection(context, camera, shape);
    if (g_camera.applied != wide) printf("[wide] camera at %.3f, field of view %.2f (the game's %.2f)\n", aspect, g_camera.our_fov, g_camera.base_fov);
    g_camera.applied = wide;
}

// The application's entries the camera is set after. BeginRendering alone was too late for the field of view: the
// projection read back there was the widened one (at 21:9: across 0.9191, down 2.1445, the height of 16:9's view), but
// the frame was drawn with the game's (the picture kept 16:9's view across and lost some up and down). The renderer takes the camera before
// that, after the scripts have set it; so it's also set right after the behaviours' late update and the camera
// entries, whichever of these this build has (each once per frame; setting it again with nothing changed in between
// is a no-op: widen_fov keeps the game's base). The names found are logged once.
constexpr const char* kCameraEntries[] = {"LateUpdateBehavior", "UpdateCamera", "PrepareRendering", "BeginRendering"};
constexpr size_t kCameraEntryCount = sizeof kCameraEntries / sizeof kCameraEntries[0];
void (*g_entry_original[kCameraEntryCount])(void*) = {};

template <size_t N>
void after_entry(void* instance) {
    g_entry_original[N](instance);
    if (const uintptr_t context = vm_context()) update_camera(context);
}
template <size_t... N>
constexpr auto make_wrappers(std::index_sequence<N...>) {
    return std::array<void (*)(void*), sizeof...(N)>{after_entry<N>...};
}
constexpr auto kEntryWrappers = make_wrappers(std::make_index_sequence<kCameraEntryCount>{});

// Puts after_entry in the slots of the entries above (once via.Application exists: from the first frame)
void hook_begin_rendering() {
    g_hooked = true;
    const uintptr_t app_slot = *reinterpret_cast<const uintptr_t*>(g_main->addr(rise::build::kApplicationSlot));
    const uintptr_t app = app_slot ? *reinterpret_cast<const uintptr_t*>(app_slot) : 0;
    const uintptr_t ro = g_main->addr(g_main->seg_off[1]), ro_end = ro + g_main->seg_size[1];
    std::string all, hooked;
    for (size_t i = 0; app && i < rise::build::kEntryCount; i++) {
        const uintptr_t row = app + rise::build::kEntryRows + rise::build::kEntryStride * i;
        const uintptr_t name = *reinterpret_cast<const uintptr_t*>(row);
        if (name < ro || name >= ro_end) continue;
        const char* text = reinterpret_cast<const char*>(name);
        const size_t length = strnlen(text, std::min<size_t>(64, ro_end - name));
        if (length == 0 || length == 64) continue;
        all += all.empty() ? "" : " ", all.append(text, length);
        for (size_t k = 0; k < kCameraEntryCount; k++) {
            if (g_entry_original[k] || strlen(kCameraEntries[k]) != length || memcmp(text, kCameraEntries[k], length) != 0)
                continue;
            auto* slot = reinterpret_cast<void (**)(void*)>(row - 16);
            if (!*slot) break;
            g_entry_original[k] = *slot;
            *slot = kEntryWrappers[k];
            hooked += hooked.empty() ? "" : ", ", hooked += kCameraEntries[k];
            hooked += " (" + std::to_string(i) + ")";
        }
    }
    printf("[game] the application's entries: %s\n", all.c_str());
    if (hooked.empty()) printf("[game] no camera entry found: the aspect ratio stretches the picture\n");
    else printf("[game] the camera is set after: %s\n", hooked.c_str());
}

}  // namespace

size_t prepare(const Module& main) {
    try {
        if (memcmp(main.build_id, rise::build::kBuildId, sizeof rise::build::kBuildId) != 0)
            throw std::runtime_error("not the known main");
        if (main.seg_off[0] != 0 || main.seg_size[0] <= rise::build::kInvoke ||
            *reinterpret_cast<const uint32_t*>(main.base + rise::build::kPlayerUpdateRva) != rise::build::kPlayerUpdateCode ||
            *reinterpret_cast<const uint32_t*>(main.base + rise::build::kInvoke) != rise::build::kInvokeCode)
            throw std::runtime_error("PlayerManager.update isn't where it should be");
        auto tdb = std::make_unique<rise::Tdb>(main);
        const uint32_t manager = tdb->find("snow.player.PlayerManager");
        if (!manager || tdb->method(rise::build::kPlayerUpdateMethod, manager) != "update")
            throw std::runtime_error("the TDB doesn't match the known build");
        g_tdb = std::move(tdb);
        g_main = &main;
        printf("[game] per-frame hook on PlayerManager.update\n");
        return rise::build::kPlayerUpdateRva;
    } catch (const std::exception& e) {
        printf("[game] no per-frame hook (%s): the aspect ratio stretches the picture\n", e.what());
        return 0;
    }
}

void on_update(uint64_t, uint64_t) {
    if (!g_tdb || g_hooked) return;
    // (Render at the chosen shape off: the camera stays the game's, so the stretched picture is just the 16:9 one)
    if (!game_window::enabled()) {
        g_hooked = true;
        printf("[wide] rendering at the chosen shape is off: the camera stays the game's\n");
        return;
    }
    hook_begin_rendering();
}

}  // namespace game_frame
