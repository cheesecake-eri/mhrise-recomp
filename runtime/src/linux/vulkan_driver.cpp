// The Vulkan loader's driver: a driver of the user's own is chosen with VK_DRIVER_FILES, so there's nothing to go back from.
#include <dlfcn.h>

#include "nnsdk/nvn/driver.h"
#include "nnsdk/nvn/nvn.h"

namespace nvn::driver {

bool load(bool) {
    void* lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    auto gipa = lib ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr")) : nullptr;
    if (!gipa) {
        NVN_LOG("no vkGetInstanceProcAddr (libvulkan.so.1)\n");
        return false;
    }
    volkInitializeCustom(gipa);
    return true;
}

void load_instance(VkInstance instance) { volkLoadInstance(instance); }
void check() {}
void give_up(const char*) {}
void works() {}
bool custom() { return false; }

}  // namespace nvn::driver
