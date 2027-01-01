#pragma once
// Lossless Scaling's usual Lossless.dll has its frame-generation shaders only as Direct3D bytecode (DXBC). They are
// translated to SPIR-V with DXVK's translator (runtime/external/dxbc, zlib licence), as Bloodframe does for the same DLL
// (ducvd89/bloodframe, src/extract/trans.cpp, MIT), so the lsfg-vk beta branch's DLL isn't needed. The translation is the
// last choice: Bloodframe saw ghosting on an Adreno 830 with it that the DLL's own SPIR-V didn't have.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nvn::lsfg {

// Whether this build has the translator (runtime/external/dxbc built in)
bool dxbc_available();

// One compute shader's DXBC to SPIR-V (1.3, its bindings as DXVK numbers them: constant buffers, samplers, textures,
// UAVs, which renumber_bindings keeps in that order). false with the reason: not DXBC, or the translator refused it.
bool translate_dxbc(const uint8_t* bytes, size_t size, std::vector<uint32_t>* spirv, std::string* why);

}  // namespace nvn::lsfg
