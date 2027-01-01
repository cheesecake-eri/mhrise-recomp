// Host check of the LSFG 4.0 loading path: the DLL's 401..432 shaders read, translated (DXVK's DXBC compiler, GLSL450
// memory model), audited as on the phone, and their bindings checked against the per-stage resource counts of LSFG 4.0
// (MAKO's lsfg40Specs). Also the 3.x set when the DLL only has Direct3D bytecode. Usage: lsfg40_dll_test <Lossless.dll>
// [<dir>: each translated module written there as <id>.spv, for spirv-val --target-env vulkan1.1]
// Build (from the repo root; the translator's sources compiled in, Vulkan headers from the system):
//   X=runtime/external/dxbc; g++ -std=c++20 -O1 -DMHRISE_DXBC=1 -DVK_NO_PROTOTYPES -Iruntime/src -Iruntime/external/volk \
//     -I$X/include/dxbc -I$X/include/spirv -I$X/include/util -I$X/include/dxvk tools/tests/lsfg40_dll_test.cpp \
//     runtime/src/nnsdk/nvn/lsfg/{dll,dxbc}.cpp $X/src/{dxbc,spirv,util}/*.cpp -o /tmp/lsfg40_dll_test
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "nnsdk/nvn/lsfg/dll.h"

using namespace nvn::lsfg;

struct Contract {
    uint32_t id;
    int sampled, storage, ubo, samplers;  // samplers: bindings the translated shader has
};
// sampled, storage, constant buffers, samplers (401, 402 and 432 declare only s1)
constexpr Contract kContracts[] = {
    {401, 1, 8, 1, 1}, {402, 1, 3, 0, 1}, {403, 4, 2, 0, 2}, {404, 13, 1, 1, 2}, {405, 9, 3, 0, 2}, {406, 3, 4, 0, 1},
    {407, 4, 4, 0, 1}, {408, 4, 4, 0, 1}, {409, 4, 4, 0, 1}, {410, 5, 1, 0, 2}, {411, 9, 4, 0, 2}, {412, 4, 4, 0, 1},
    {413, 4, 4, 0, 1}, {414, 4, 4, 0, 1}, {415, 5, 1, 0, 2}, {416, 1, 2, 0, 1}, {417, 2, 2, 0, 1}, {418, 4, 2, 0, 1},
    {419, 2, 4, 0, 1}, {420, 6, 4, 0, 1}, {421, 4, 4, 0, 1}, {422, 10, 2, 0, 2}, {423, 2, 2, 0, 1}, {424, 2, 2, 0, 1},
    {425, 2, 2, 0, 1}, {426, 4, 2, 0, 2}, {427, 4, 2, 0, 1}, {428, 3, 2, 0, 1}, {429, 2, 2, 0, 1}, {430, 2, 2, 0, 1},
    {431, 2, 2, 0, 1}, {432, 4, 4, 0, 1},
};

int main(int argc, char** argv) {
    if (argc < 2) return fprintf(stderr, "usage: %s Lossless.dll\n", argv[0]), 2;
    int bad = 0;
    Modules m40;
    std::string why;
    size_t bytes = 0;
    DllStatus s = load_shaders_40(argv[1], m40, &bytes, &why);
    printf("LSFG 4.0: %s, %zu shaders %s\n", dll_status_name(s), m40.size(), why.c_str());
    if (s != DllStatus::Translated) bad++;
    for (const Contract& c : kContracts) {
        auto it = m40.find(c.id);
        if (it == m40.end()) { bad++; continue; }
        std::string entry, reason;
        std::vector<int> b;
        if (!audit_module(it->second, false, &entry, &b, &reason)) {
            printf("  %u: audit: %s\n", c.id, reason.c_str());
            bad++;
            continue;
        }
        int n[4] = {};  // UBO, sampler, sampled, storage
        std::string order;
        for (int t : b) {
            const int k = t == 6 ? 0 : t == 0 ? 1 : t == 2 ? 2 : t == 3 ? 3 : -1;  // VK_DESCRIPTOR_TYPE_*
            if (k < 0) { bad++; continue; }
            n[k]++;
            order += "USIT"[k];
        }
        const bool ok = n[0] == c.ubo && n[1] == c.samplers && n[2] == c.sampled && n[3] == c.storage;
        printf("  %u: %s %s (%zu words)\n", c.id, ok ? "ok" : "MISMATCH", order.c_str(), it->second.size());
        bad += !ok;
    }
    Modules fp16, fp32;
    s = load_shaders(argv[1], fp16, fp32, &bytes, &why);
    int audited = 0;
    for (auto& [id, words] : fp32) {
        std::string entry, reason;
        std::vector<int> b;
        if (audit_module(words, false, &entry, &b, &reason)) audited++;
        else printf("  3.x %u: audit: %s\n", id, reason.c_str());
    }
    printf("LSFG 3.x: %s, FP16 %zu, FP32 %zu, %d pass the audit\n", dll_status_name(s), fp16.size(), fp32.size(), audited);
    if (argc > 2)
        for (const Modules* set : {&m40, &fp32})
            for (auto& [id, words] : *set)
                std::ofstream(std::string(argv[2]) + "/" + std::to_string(id) + ".spv", std::ios::binary)
                    .write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words.size() * 4));
    printf(bad ? "FAILED (%d)\n" : "all good\n", bad);
    return bad ? 1 : 0;
}
