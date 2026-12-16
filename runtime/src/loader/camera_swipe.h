#pragma once
// Camera swipe turning the game's own camera angle (camera_swipe.cpp): the touch side adds drags, a Lua script in the
// game's frame turns the player camera by them, and says which axes it turns, so the rest go to the right stick.

struct lua_State;

namespace camera_swipe {
// A drag on the game, as fractions of the screen's height (Swipe speed applied): +x right, +y down
void add(float dx, float dy);
// The right stick the touch side sends (+x right, +y up), while a finger holds it (a swipe on the stick included): the
// script learns from it which way the stick turns the camera
void touch_stick(float rx, float ry, bool held);
// Axes the game's camera is turned directly right now: bit 0 across (yaw), bit 1 up and down (pitch). 0 while the
// script hasn't said so in the last quarter second (no Lua runtime, a menu, a cutscene, another camera)
unsigned direct();
}  // namespace camera_swipe

#ifdef MHRISE_LUA_DEBUG
namespace mod_lua {
// Puts the script that turns the camera into the Lua state
void add_camera_swipe(lua_State *L);
}  // namespace mod_lua
#endif
