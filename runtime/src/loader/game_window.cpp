// See game_window.h. Found by yun-wulian (github.com/yun-wulian/mhrise-recomp): Rise 16.0.1 builds its window with the
// sizes as literal numbers, 1280x720 handheld and 1920x1080 docked, once as it starts and again when the operation
// mode changes, and SceneView takes them from there. Each is a `movz wN, #value`; the new size goes in its place.
//
// The height stays and the width grows to the shape, but no further than 1920: the engine keeps a 1920x1080
// presentation texture in both modes, so a shape wider than 1920/720 takes off lines instead.

#include "loader/game_window.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>

#include "loader/nso.h"
#include "nnsdk/ini.h"

namespace game_window {
namespace {

double g_shape = 0;  // (0: the game's own 16:9 window)

struct Site {
    uint32_t offset;
    unsigned reg;
    unsigned original;
    bool width;     // the width (else the height)
    bool docked;    // of the docked size
};

// (movz wN, #imm16)
constexpr uint32_t movz(unsigned reg, unsigned value) { return 0x52800000u | (value << 5) | reg; }

constexpr Site kSites[] = {
    {0x6b03988, 3, 720, false, false}, {0x6b0398c, 2, 1280, true, false},
    {0x6b03b50, 3, 1080, false, true}, {0x6b03b54, 2, 1920, true, true},
    {0x6bbdefc, 22, 1280, true, false}, {0x6bbdf00, 24, 720, false, false},
    {0x6bbde3c, 22, 1920, true, true}, {0x6bbdc8c, 25, 1080, false, true},
};

// The shape chosen in the settings (0: the game's own 16:9)
double chosen_shape(int width, int height) {
    if (nnsdk::ini::on("aspect_4_3")) return 4.0 / 3.0;
    if (nnsdk::ini::on("aspect_16_10")) return 16.0 / 10.0;
    if (nnsdk::ini::on("aspect_21_9")) return 21.0 / 9.0;
    if (nnsdk::ini::on("aspect_stretch") && width > 0 && height > 0)
        return double(std::max(width, height)) / std::min(width, height);  // (the game starts in landscape)
    return 0;
}

// A size of `shape` for the game's w x h: its height, unless that would be wider than 1920
std::pair<int, int> fit(double shape, int w, int h) {
    const double lines = std::min({std::max(w / shape, double(h)), 1920 / shape, 1080.0});
    return {std::max(1, int(std::lround(lines * shape))), std::max(1, int(std::lround(lines)))};
}

}  // namespace

bool enabled() {
    static const bool on = !nnsdk::ini::on("no_native_aspect");
    return on;
}

void configure(Module& main, int width, int height) {
    if (!enabled()) {
        printf("[display] rendering at the chosen shape is off: the game stays 16:9, the picture is stretched\n");
        return;
    }
    // (hud_stretch no longer keeps the game at 16:9: the 3D is always drawn at the chosen shape; the HUD is the game's)
    const double shape = chosen_shape(width, height);
    if (shape <= 0 || std::fabs(shape / (16.0 / 9.0) - 1.0) < 0.005) return;
    const auto handheld = fit(shape, 1280, 720), docked = fit(shape, 1920, 1080);
    for (const Site& s : kSites)
        if (main.seg_off[0] != 0 || s.offset + 4 > main.seg_size[0] ||
            *reinterpret_cast<const uint32_t*>(main.addr(s.offset)) != movz(s.reg, s.original)) {
            printf("[display] not the known game window code: the game stays 16:9 and the picture is widened\n");
            return;
        }
    for (const Site& s : kSites) {
        const auto& size = s.docked ? docked : handheld;
        *reinterpret_cast<uint32_t*>(main.addr(s.offset)) = movz(s.reg, unsigned(s.width ? size.first : size.second));
    }
    g_shape = shape;
    printf("[display] the game's window at %.3f: %dx%d handheld, %dx%d docked\n", shape, handheld.first, handheld.second,
           docked.first, docked.second);
}

double shape() { return g_shape; }

}  // namespace game_window
