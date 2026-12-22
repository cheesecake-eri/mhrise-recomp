# DXBC translator (DXVK)

From Bloodframe (`thirdparty/dxbc`, ducvd89/bloodframe at f4ac713), which vendors PancakeTAS's standalone copy of DXVK's
DXBC to SPIR-V translator (zlib licence, `LICENSE.md`). Used by `runtime/src/nnsdk/nvn/lsfg/dll.cpp` to run the
regular Lossless.dll, whose frame-generation shaders are only Direct3D bytecode.

Changed here (the zlib licence asks altered versions to say so), so that what it writes is valid SPIR-V 1.3 for a Vulkan
1.1 device and passes the frame generator's audit (`spirv-val --target-env vulkan1.1` on every LSFG 3.1 and 4.0 shader):
- `src/dxbc/dxbc_compiler.cpp` writes SPIR-V 1.3 instead of 1.6 (the module already writes the 1.3 entry point
  interface below 1.4);
- the GLSL450 memory model instead of Vulkan's (`VulkanMemoryModel` needs a Vulkan 1.2 feature, and the audit refused
  it, so no translated shader could run before): no MakeAvailable/MakeVisible semantics on barriers (`Glsl450_*` in
  `dxbc_compiler.cpp`), Device scope instead of QueueFamily, and `src/spirv/spirv_module.cpp` leaves out the
  MakePointer*/MakeTexel*/NonPrivate* access operands as it writes them;
- `resinfo`'s vector select gets a vector condition (a scalar one needs SPIR-V 1.4);
- the immediate constant buffer, a Private variable, isn't decorated NonWritable (that needs SPIR-V 1.4).
