#include "nnsdk/nvn/lsfg/dxbc.h"

#ifdef MHRISE_DXBC
#include <dxbc_modinfo.h>
#include <dxbc_module.h>
#include <dxbc_reader.h>
#endif

#include <cstring>
#include <exception>

namespace nvn::lsfg {

bool dxbc_available() {
#ifdef MHRISE_DXBC
    return true;
#else
    return false;
#endif
}

bool translate_dxbc(const uint8_t* bytes, size_t size, std::vector<uint32_t>* spirv, std::string* why) {
    spirv->clear();
    if (size < 32 || memcmp(bytes, "DXBC", 4) != 0) return *why = "not DXBC", false;
#ifdef MHRISE_DXBC
    try {
        dxvk::DxbcReader reader(reinterpret_cast<const char*>(bytes), size);
        dxvk::DxbcModule module(reader);
        const dxvk::DxbcModuleInfo info{};  // (no tessellation or transform feedback: compute)
        dxvk::SpirvCodeBuffer code = module.compile(info, "lsfg");
        if (code.size() < 20 || code.size() % 4) return *why = "the translator wrote nothing", false;
        spirv->assign(code.data(), code.data() + code.size() / sizeof(uint32_t));
        return true;
    } catch (const dxvk::DxvkError& e) {
        *why = e.message();
    } catch (const std::exception& e) {
        *why = e.what();
    } catch (...) {
        *why = "the translator failed";
    }
    return false;
#else
    *why = "this build has no DXBC translator";
    return false;
#endif
}

}  // namespace nvn::lsfg
