# DXBC translator (DXVK)

From Bloodframe (`thirdparty/dxbc`, ducvd89/bloodframe at f4ac713), which vendors PancakeTAS's standalone copy of DXVK's
DXBC to SPIR-V translator (zlib licence, `LICENSE.md`). Used by `runtime/src/nnsdk/nvn/lsfg/dll.cpp` to run the
regular Lossless.dll, whose frame-generation shaders are only Direct3D bytecode.

Changed here (the zlib licence asks altered versions to say so): `src/dxbc/dxbc_compiler.cpp` writes SPIR-V 1.3 instead
of 1.6, so the shaders pass the frame generator's audit on a Vulkan 1.1 device (the module already writes the 1.3 entry
point interface below 1.4). Nothing else.
