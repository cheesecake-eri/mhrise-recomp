// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Traducción de una etapa NVN (código en memoria: cabecera NVN de 0x30 bytes, SPH de Maxwell e
// instrucciones) a SPIR-V con el recompilador de Eden. Lo usan libnnsdk.so y tools/shadertool.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nvnshader {

enum class Stage { Vertex, TessControl, TessEval, Geometry, Fragment, Compute };

// Un recurso del shader y su binding en el set 0 (bindings unificados, en el orden de Eden).
struct Resource {
    enum Kind { UniformBuffer, StorageBuffer, TextureBuffer, ImageBuffer, Texture, Image } kind;
    uint32_t binding;
    uint32_t cbuf_index;   // UBO: banco Maxwell (c0..c17). Resto: banco donde está el handle
    uint32_t cbuf_offset;  // offset del handle (texturas/imágenes/SSBO)
    uint32_t texture_type;  // Shader::TextureType para texturas e imágenes
    bool is_depth = false;
    bool is_written = false;
    // Texturas con handle partido (textura | sampler leídos de dos sitios y combinados con OR).
    bool has_secondary = false;
    uint32_t secondary_cbuf_index = 0, secondary_cbuf_offset = 0;
    uint32_t shift_left = 0, secondary_shift_left = 0;
    // Texturas: cuántos descriptores tiene (Eden hace un array si el handle sale de un cbuf con índice dinámico: en el
    // pixel shader de luz directa de MH Rise, los decals de c9[0x5c/0x60/0x64 + 128·i] y las sondas de reflexión de
    // c6[0xc83c + 64·i]). El elemento i lee su handle en cbuf_offset + (i << size_shift).
    uint32_t count = 1;
    uint32_t size_shift = 3;
    // Lo que hace el shader con la palabra leída: handle = (palabra & handle_and_mask) | handle_or (el sampler fijo que
    // el compilador ORea: las sondas son (v & 0x7fff) | 0x10b00000).
    uint32_t handle_and_mask = ~0u, handle_or = 0;
    // Set de descriptores: 0 (el del draw) o 1 (kBindlessSet: los arrays con índice dinámico, con bindings propios,
    // ver translate). El set 1 lo comparten los shaders que leen los mismos handles.
    uint32_t set = 0;
};

constexpr uint32_t kBindlessSet = 1;
constexpr uint32_t kBindlessPerStage = 16;  // bindings del set 1 por etapa: etapa · 16 + j

struct Translated {
    Stage stage = Stage::Vertex;
    std::vector<uint32_t> spirv;
    std::vector<Resource> resources;
    uint32_t constant_buffer_mask = 0;
    uint32_t constant_buffer_used[18] = {};  // bytes leídos de cada banco (0 si no se usa)
    uint64_t input_generics = 0;   // atributos genéricos que lee (vertex: entradas)
    uint64_t output_generics = 0;  // atributos genéricos que escribe (para la etapa siguiente)
    uint32_t color_outputs = 0;    // fragment: salidas de color escritas (bit por RT)
    bool has_brx = false;          // tiene un switch (BRX): Eden leyó su tabla de c1
    bool has_bindless_set = false; // tiene arrays de texturas en el set 1 (kBindlessSet)
    int conditional_barriers = 0;  // barreras de grupo dentro de un if/bucle que se quitaron (ver keep_conditional_barriers)
    int shared_to_local = 0;       // accesos a memoria compartida privada de cada invocación pasados a memoria local
                                   // (ver Options::shared_to_local; no va en la caché de SPIR-V: 0 si sale de ella)
    // Optimizador de SPIRV-Tools (Options::optimize_stages): 1 si el SPIR-V salió de él, -1 si falló (spirv_opt_error; queda
    // el de Eden), 0 si no se intentó. Tampoco va en la caché: 0 si sale de ella.
    int spirv_opt = 0;
    uint32_t spirv_opt_us = 0;     // lo que tardó (validar, optimizar, validar y comparar la interfaz)
    uint32_t spirv_opt_from = 0;   // palabras del de Eden
    std::string spirv_opt_error;
    int warp_barriers = 0;         // barriers added by Options::warp_barriers
    bool count_check = false;      // vertex: with the draw count check (nvn/count_check.h; not in the SPIR-V cache)
    std::string error;             // vacío si salió bien
};

struct Options {
    uint32_t spirv_version = 0x00010300;  // Vulkan 1.1
    uint32_t texture_bound_buffer = 2;  // TEX con índice inmediato: handle en c2[índice·4] (tabla de NVN)
    bool convert_depth_mode = false;
    std::string* ir = nullptr;  // si no es nulo, recibe el IR de Eden en texto (depuración)
    // Compute (de la sección de control del shader): inicio del código, workgroup, memoria compartida.
    uint32_t compute_code_offset = 0x100;
    // La sección de control dice compute (+0x714 == 5). En MH Rise (SDK 11.4) el código de compute empieza sin la
    // cabecera 0x12345679 de NieR: directamente en las instrucciones, en el offset del control (0).
    bool compute_hint = false;
    // Eden quita las barreras de grupo (BAR) dentro de control de flujo condicional; con esto se dejan (correcto si el
    // flujo es uniforme en el grupo, como un bucle con el mismo número de vueltas para todos).
    bool keep_conditional_barriers = false;
    // Textures and images whose handle, at (cbuf_index << 16 | cbuf_offset), the game binds to an integer format
    // (R32UI…). NVN only knows the handle when drawing, so the runtime says which ones it has seen (program.cpp);
    // Eden then declares them with an integer type. As floats, ARM's driver read and wrote nothing through them.
    const uint32_t* integer_handles = nullptr;
    uint32_t integer_handles_count = 0;
    uint32_t workgroup[3] = {1, 1, 1};
    // Bindless de los uniform buffers del juego: arrays con índice dinámico contados hasta el final del cbuf (64 KB), con
    // la máscara y el sampler fijo del handle, y movidos al set 1. Sin esto (<datos>/no_bindless_arrays al traducir), como
    // antes. nonuniform_indexing: el dispositivo tiene shaderSampledImageArrayNonUniformIndexing (cada píxel lee su
    // decal o su sonda: el índice no es uniforme en el draw).
    bool bindless_arrays = true;
    bool nonuniform_indexing = false;
    uint32_t shared_memory = 0, local_memory = 0;
    // Geometry: genéricos que escribe la etapa anterior (solo esos se declaran como entrada: el Adreno
    // admite 128 componentes y declarar los 32 + la posición se pasa) y topología de entrada
    // (InputTopology de Eden: puntos 0, líneas 1, líneas con adyacencia 2, triángulos 3, con adyacencia 4).
    uint64_t previous_stores = ~0ull;
    // Tessellation evaluation: the domain instead, 1 + Eden's TessPrimitive (isolines, triangles, quads); 0, isolines.
    // NVN keeps it out of the shader's code; nvn::tess_domain reads it from what the control shader writes.
    int input_topology = 0;
    // Vertex: el tipo de cada atributo según el formato con el que llega (4 bits por atributo, el AttributeType de Eden:
    // 0 float, 1 entero con signo, 2 sin signo, 3 y 4 enteros que se pasan a float). El Maxwell lee los atributos
    // enteros tal cual, como bits en el registro; Vulkan solo define un formato UINT/SINT en una entrada entera. Con todo
    // declarado float, el Adreno y Turnip dan los bits igual, pero la Mali los convierte (5 → 5.0) y los índices de
    // hueso del skinning salían disparados: personajes con picos hasta el infinito. 0: todo float, como antes. El bit 3 (8):
    // un formato de tres componentes que se lee como de cuatro porque el driver no tiene el de tres, y w tiene que dar 1.
    uint64_t input_types = 0;
    // Subgrupos del dispositivo (VkPhysicalDeviceSubgroupProperties): tamaño, etapas (bits de
    // VkShaderStageFlagBits) y operaciones (VkSubgroupFeatureFlagBits). Sin nada, no se usan.
    uint32_t subgroup_size = 32, subgroup_stages = 0, subgroup_operations = 0;  // NVN NEAR_IS_MINUS_W: z de [-w,w] a [0,w] (Vulkan)
    // OpGroupNonUniformShuffle con índice dinámico roto en el driver propietario de Qualcomm: Eden lo emula con un
    // OpGroupNonUniformBroadcast por carril y selects (has_broken_spirv_subgroup_shuffle, que Eden pone para
    // VK_DRIVER_ID_QUALCOMM_PROPRIETARY). En MH Rise solo lo usan dos compute de reparto con atómicos por warp
    // (f9dd15e2e79505d8 y 6c483f3226c7c07b: ballot, atomicAdd del primer carril y su base repartida con shuffle).
    bool broken_subgroup_shuffle = false;
    // OpUnreachable tras un salto indirecto (BRX: ningún destino coincide) mal optimizado en el driver de Qualcomm: el
    // skinning de la cara del cazador (793657b4) tomaba el caso que pone los pesos a cero (1/0 → NaN, la cabeza no se
    // ve). Se emite OpReturn: nunca se ejecuta y no le da al compilador nada que suponer.
    bool broken_unreachable = false;
    // packHalf2x16 in a vertex stage: Mali-G68's compiler (driver r32, Vulkan 1.1.177) fails on it in the position shader
    // with an LLVM "Cannot select" and aborts the whole process. Built from integer operations there instead
    // (has_broken_pack_half, in runtime/eden).
    bool broken_pack_half = false;
    // Pixel discards (KIL) gathered into one at the end of the shader (Eden's needs_demote_reorder, which it sets for
    // AMD and Samsung's Xclipse). Their compilers get an early discard wrong: alpha-tested cards (foliage, smoke, the
    // edges of cliffs) came out as whole flat quads in the scene's fog colour, the big brown sheets on an Xclipse 530.
    bool demote_reorder = false;
    // Pixel shader that asks for the depth test before it runs (+0x718 of its control section, GLSL's
    // early_fragment_tests): what it writes to storage is then only written where the test passes.
    bool early_depth_test = false;
    // Compute of one Switch warp (32 invocations or fewer) on a GPU whose subgroups are smaller (the Mali: 16). Those
    // shaders share data through shared memory with no barrier, because a Maxwell warp runs in lockstep; split in two
    // subgroups, one half reads what the other hasn't written yet. With this a workgroup barrier goes in at each point
    // of the main flow (outside any if or loop) that follows shared memory writes.
    bool warp_barriers = false;
    // El dispositivo tiene multiViewport (gl_ViewportIndex fuera del geometry shader). Sin él, Eden no lo escribe y el
    // driver acepta el shader (antes se daba por hecho: lo tiene el Adreno, no todas las GPU de gama baja).
    bool multi_viewport = true;
    // Memoria compartida que solo es privada de cada invocación (el compilador de NVN derrama registros ahí, en
    // tid·28 + k en el skinning de la cara) a la memoria local (Private): con esos stores a Workgroup dentro de los casos
    // de un switch, el driver de Qualcomm dejaba los pesos a cero (NaN en todo el grupo). Solo si se demuestra que las
    // ventanas de las invocaciones no se solapan (nvn_shader.cpp, shared_to_local). <datos>/no_private_shared: como antes.
    bool shared_to_local = true;
    // Mali (ARM's driver): sin/cos of a big angle (a time in seconds times a speed, after some minutes of play) come out
    // wrong, and glittering surfaces and lights then blow up into huge glows (GOD EATER 3's floors on MediaTek, from its
    // port). precise_trig takes each angle down to [-pi, pi] first, in fp32 (x - 2pi * round(x / 2pi), the 2pi in two
    // parts). finite_colors: a pixel shader's colours with NaN as 0 and no bigger than 65504 (the most an RGBA16F target
    // holds), so one bad pixel can't spread through the bloom. Both on Mali unless <data>/no_mali_trig,
    // <data>/no_mali_finite (at translation).
    bool precise_trig = false;
    bool finite_colors = false;
    // Etapas (bit 1 << Stage) cuyo SPIR-V se pasa por el optimizador de SPIRV-Tools (spirv_opt.cpp: el -O de spirv-opt
    // sin tocar la interfaz ni los bindings) antes de devolverlo. El driver de Qualcomm compila mal el flujo con banderas
    // que deja Eden al estructurar los gotos (un BRX deshecho: el skinning de la cara del cazador, 793657b4, tomaba el
    // caso de los pesos a cero) y con -O se arregla. Si no valida o el optimizador falla, queda el de Eden
    // (Translated::spirv_opt). 0: nada (shadertool sin SPIRV_OPT).
    uint32_t optimize_stages = 0;
    // c1: las constantes que el compilador dejó tras el código (sección de control 0x700..0x704). Son parte
    // del programa, así que se conocen al traducir: Eden lee de ahí las tablas de salto de BRX/JMX
    // (un switch del shader). Sin ellas todas las entradas valían 0 y los casos no se traducían.
    const uint8_t* constants = nullptr;
    uint32_t constants_size = 0;
};

constexpr uint32_t kNvnHeaderSize = 0x30;
constexpr uint32_t kNvnCodeMagic = 0x12345678;         // gráficos: cabecera + SPH en 0x30, código en 0x80
constexpr uint32_t kNvnComputeCodeMagic = 0x12345679;  // compute: sin SPH, código donde diga el control

// code apunta a la cabecera NVN; max_size acota las lecturas (hasta el final del memory pool).
bool translate(const uint8_t* code, size_t max_size, const Options& options, Translated& out);

const char* stage_name(Stage s);

// Pasa un módulo por el optimizador (spirv_opt.cpp). Si no se puede (no valida, falla un pase, el resultado no valida o
// cambia la interfaz o los recursos) devuelve false con el motivo en error y deja spirv como estaba.
bool optimize_spirv(std::vector<uint32_t>& spirv, std::string& error);

// Cada etapa numera sus recursos desde su propia base (todas comparten el set 0 del pipeline).
constexpr uint32_t kBindingsPerStage = 64;
uint32_t binding_base(Stage s);

}  // namespace nvnshader
