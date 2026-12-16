// Camera swipe on the game's own camera angle (Settings → Controls → Camera swipe).
//
// Before, a drag turned the camera through the right stick: its speed became a stick position, so a fast drag hit the
// stick's edge (Swipe speed above that did nothing) and a slow one fell in the dead zone. Here the drag turns the
// player camera by an angle, as gu-native's mouse camera writes MHGU's camera angles: the same drag always turns it
// the same amount (about 92 degrees for a drag of the screen's height at 100 %, as gu-native's touch camera), Swipe
// speed scales it, and the camera turns with the finger in the same frame (both the angle it heads for and the one it
// is at, as gu-native writes both, so the game's easing adds no lag).
//
// The player camera (snow.CameraManager._RefPlayerCameraBehavior, a snow.camera.PlayerCamera) keeps where it wants to
// look in _CameraParamIdeal._CameraEulerAngle, a vector of angles, and eases _CameraParamReal towards it. The script
// adds the drag to that wanted angle, and to _CameraParamReal's, before each frame's update. Which component is the
// turn across and which is up and down, and which way each goes, isn't taken on trust: the script watches the game turn
// the camera by the right stick the touch side sends (not the game's CameraInput._CameraOperation, whose x and y aren't
// the stick's across and up: the first try learned up and down as the turn across from it) and learns both, so the
// camera options (reversed axes) are followed as they are. Until it has seen an axis turned by the stick, a drag on
// that axis still goes through the stick (the first drag of a session teaches it in a few frames); in menus, cutscenes
// and the other cameras (fixed, photo, drone...) drags go to the stick, which the game then uses or ignores as it
// always did. If the game is seen to put the angle back after it's written, the script gives up and the stick does it
// all.

#include "loader/camera_swipe.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>

namespace camera_swipe {
namespace {
std::atomic<uint64_t> g_dx{0}, g_dy{0};  // (float bits, added with compare-exchange)
std::atomic<unsigned> g_mask{0};
std::atomic<float> g_stick_x{0}, g_stick_y{0};
std::atomic<bool> g_stick_held{false};
std::atomic<int64_t> g_mask_at{0};

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
void accumulate(std::atomic<uint64_t> &slot, float v) {
    uint64_t old = slot.load(std::memory_order_relaxed);
    for (;;) {
        double d;
        memcpy(&d, &old, sizeof d);
        d += v;
        uint64_t next;
        memcpy(&next, &d, sizeof next);
        if (slot.compare_exchange_weak(old, next, std::memory_order_relaxed)) return;
    }
}
double drain(std::atomic<uint64_t> &slot) {
    const uint64_t bits = slot.exchange(0, std::memory_order_relaxed);
    double d;
    memcpy(&d, &bits, sizeof d);
    return d;
}
}  // namespace

void add(float dx, float dy) {
    if (dx != 0) accumulate(g_dx, dx);
    if (dy != 0) accumulate(g_dy, dy);
}

void touch_stick(float rx, float ry, bool held) {
    g_stick_x.store(held ? rx : 0, std::memory_order_relaxed);
    g_stick_y.store(held ? ry : 0, std::memory_order_relaxed);
    g_stick_held.store(held, std::memory_order_relaxed);
}

unsigned direct() {
    if (now_ms() - g_mask_at.load(std::memory_order_relaxed) > 250) return 0;
    return g_mask.load(std::memory_order_relaxed);
}
}  // namespace camera_swipe

#ifdef MHRISE_LUA_DEBUG
#include <cstdio>
#include <lua.hpp>

namespace mod_lua {
namespace {

constexpr char kScript[] = R"lua(
local take, set_direct, touch_stick = ...

-- A drag of the screen's height turns the camera this far at 100 % Swipe speed (radians)
-- (gu-native's touch camera: 1150 mouse counts a screen height at 0.08 degrees each, about 92 degrees)
local GAIN = math.rad(92)
local PITCH_LIMIT = 1.2     -- (how far up or down a drag takes it at most, unless the game's stick went further)
local TAU = math.pi * 2

local manager_name = "snow.CameraManager"
local PLAYER = 1
do
    local ok, value = pcall(function()
        return sdk.find_type_definition("snow.CameraManager.CameraType"):get_field("Player"):get_data(nil)
    end)
    if ok and math.type(value) == "integer" then PLAYER = value end
end

local function wrap(a) return (a + math.pi) % TAU - math.pi end
local function field(obj, name)
    local ok, v = pcall(obj.get_field, obj, name)
    if ok then return v end
end
local function component(v, i) return i == 1 and v.x or i == 2 and v.y or v.z end
local function set_component(v, i, a)
    if i == 1 then v.x = a elseif i == 2 then v.y = a else v.z = a end
end

-- What the stick showed: for each stick axis ("x" across, "y" up and down) the angle component it turns and the way
-- (+1 or -1), once seen three frames running
local learned = {x = nil, y = nil}
local votes = {x = {}, y = {}}
local reverse_seen
local scale = 1          -- 57.29... if the angles turn out to be in degrees
local scale_checked = false
local lo, hi             -- the up and down range the game's stick reached
local previous           -- last frame's angles {x, y, z}
local wrote              -- what was written last frame {stick axis, component, before, delta} for the check below
local misses, broken = 0, false
local stick_before       -- the touch right stick at last frame's update {x, y}, while a finger held it
local said = {}

local function say(key, text)
    if said[key] then return end
    said[key] = true
    log.info("[camera] " .. text)
end

local function off()
    take()               -- (drags made meanwhile are the stick's)
    set_direct(0)
    previous, wrote, stick_before = nil, nil, nil
end

local function learn(axis, op, other, angles)
    if not previous or math.abs(op) < 0.3 or math.abs(other) > 0.15 then
        votes[axis] = {}
        return
    end
    local best, size = 0, 0
    for i = 1, 3 do
        local d = math.abs(wrap(component(angles, i) - previous[i]))
        if d > size then best, size = i, d end
    end
    if size < 1e-4 then return end
    local turn = wrap(component(angles, best) - previous[best])
    local sign = (turn > 0) == (op > 0) and 1 or -1
    local v = votes[axis]
    if v.component == best and v.sign == sign then v.count = v.count + 1
    else votes[axis] = {component = best, sign = sign, count = 1}; v = votes[axis] end
    if v.count >= 3 then
        local was = learned[axis]
        if not was or was.component ~= best or was.sign ~= sign then
            learned[axis] = {component = best, sign = sign}
            say(axis .. best .. sign, string.format("the stick's %s turns angle %s %s", axis == "x" and "left/right"
                or "up/down", ({"x", "y", "z"})[best], sign > 0 and "up" or "down"))
        end
    end
end

re.on_pre_application_entry("UpdateBehavior", function()
    if broken then return off() end
    local manager = sdk.get_managed_singleton(manager_name)
    if not manager or field(manager, "_NowCameraType") ~= PLAYER then return off() end
    local camera = field(manager, "_RefPlayerCameraBehavior")
    local input = camera and field(camera, "_RefInput") or field(manager, "_RefCameraInput")
    local ideal = camera and field(camera, "_CameraParamIdeal")
    local angles = ideal and field(ideal, "_CameraEulerAngle")
    if not (input and angles) then
        say("missing", "the player camera's angles aren't there: camera swipe stays on the stick")
        return off()
    end
    if field(input, "_IgnoreAllInput") or field(input, "_IgnoreCameraOperation") then return off() end

    local reverse = field(input, "_CameraReverseType")
    if reverse ~= reverse_seen then  -- (the camera options changed: learn the ways again)
        reverse_seen = reverse
        learned = {x = nil, y = nil}
        votes = {x = {}, y = {}}
    end
    if not scale_checked and math.abs(angles.y) + math.abs(angles.x) > 0.05 then
        local ok, degrees = pcall(function() return ideal:call("get_CameraEulerAngle_Degree") end)
        if ok and degrees then
            local a, b = math.abs(angles.x) + math.abs(angles.y), math.abs(degrees.x) + math.abs(degrees.y)
            if b > 0 and math.abs(a - b) / b < 0.01 then scale = 180 / math.pi end
            scale_checked = true
            say("units", scale > 1 and "angles in degrees" or "angles in radians")
        end
    end

    -- The check on last frame's write: the angle should still have the drag in it
    if wrote and previous then
        local moved = wrap(component(angles, wrote.component) - wrote.before)
        if wrote.axis == "x" and math.abs(wrote.delta) > 0.002 * scale then
            if moved / wrote.delta < 0.3 then misses = misses + 1 else misses = 0 end
            if misses >= 6 then
                broken = true
                log.info("[camera] the game puts its camera angle back after a swipe: camera swipe stays on the stick")
                return off()
            end
        end
    elseif not wrote and stick_before then
        -- (the stick as it was in the frame that turned the camera from last time's angles to these)
        local sx, sy = stick_before[1], stick_before[2]
        learn("x", sx, sy, angles)
        learn("y", sy, sx, angles)
        if learned.x and learned.y and learned.x.component == learned.y.component then
            learned.y = nil  -- (both on one angle: up and down was seen wrong, see it again)
            votes.y = {}
        end
        local p = learned.y
        if p and previous and math.abs(sy) > 0.3 then
            local a = component(angles, p.component)
            lo, hi = math.min(lo or a, a), math.max(hi or a, a)
        end
    end
    do
        local sx, sy, held = touch_stick()
        stick_before = held and {sx, sy} or nil
    end

    local mask = (learned.x and 1 or 0) | (learned.y and 2 or 0)
    set_direct(mask)
    local dx, dy = take()
    wrote = nil
    local changed = false
    local turn_across, turn_up  -- {component, how far} for the smoothed angles too
    if learned.x and dx ~= 0 then
        local c = learned.x.component
        local before = component(angles, c)
        local delta = learned.x.sign * dx * GAIN * scale
        set_component(angles, c, scale > 1 and (before + delta + 180) % 360 - 180 or wrap(before + delta))
        wrote = {axis = "x", component = c, before = before, delta = delta}
        turn_across = {c, delta}
        changed = true
    end
    if learned.y and dy ~= 0 then
        local c = learned.y.component
        local before = component(angles, c)
        local limit = PITCH_LIMIT * scale
        local low, high = math.min(-limit, lo or -limit), math.max(limit, hi or limit)
        -- (a drag down is the stick down: -y)
        local a = math.max(low, math.min(high, before - learned.y.sign * dy * GAIN * scale))
        set_component(angles, c, a)
        wrote = wrote or {axis = "y", component = c, before = before, delta = a - before}
        turn_up = {c, a - before, low, high}
        changed = true
    end
    if changed then
        local ok, err = pcall(ideal.set_field, ideal, "_CameraEulerAngle", angles)
        if not ok then
            broken = true
            log.info("[camera] can't write the camera angle (" .. tostring(err) .. "): camera swipe stays on the stick")
            return off()
        end
        say("first", "camera swipe turns the camera's angle directly")
        -- And where the camera is now by the same turn, as gu-native's mouse camera does: the picture turns with the
        -- finger in this frame, rather than being eased after it over several (the "slow" feel of the first build)
        local real = field(camera, "_CameraParamReal")
        local now = real and field(real, "_CameraEulerAngle")
        if now then
            if turn_across then
                local c, d = turn_across[1], turn_across[2]
                local b = component(now, c)
                set_component(now, c, scale > 1 and (b + d + 180) % 360 - 180 or wrap(b + d))
            end
            if turn_up then
                local c, d = turn_up[1], turn_up[2]
                set_component(now, c, math.max(turn_up[3], math.min(turn_up[4], component(now, c) + d)))
            end
            if not pcall(real.set_field, real, "_CameraEulerAngle", now) then
                say("real", "the camera's smoothed angle can't be written: the game eases it after the drag")
            end
        end
    end
    previous = {angles.x, angles.y, angles.z}
end)
)lua";

int take(lua_State *L) {
    lua_pushnumber(L, camera_swipe::drain(camera_swipe::g_dx));
    lua_pushnumber(L, camera_swipe::drain(camera_swipe::g_dy));
    return 2;
}

int touch_stick(lua_State *L) {
    lua_pushnumber(L, camera_swipe::g_stick_x.load(std::memory_order_relaxed));
    lua_pushnumber(L, camera_swipe::g_stick_y.load(std::memory_order_relaxed));
    lua_pushboolean(L, camera_swipe::g_stick_held.load(std::memory_order_relaxed));
    return 3;
}

int set_direct(lua_State *L) {
    camera_swipe::g_mask.store(static_cast<unsigned>(luaL_checkinteger(L, 1)) & 3u, std::memory_order_relaxed);
    camera_swipe::g_mask_at.store(camera_swipe::now_ms(), std::memory_order_relaxed);
    return 0;
}

}  // namespace

void add_camera_swipe(lua_State *L) {
    const int top = lua_gettop(L);
    if (luaL_loadbufferx(L, kScript, sizeof kScript - 1, "=camera_swipe", "t") != LUA_OK) {
        fprintf(stderr, "[camera] %s\n", lua_tostring(L, -1));
    } else {
        lua_pushcfunction(L, take);
        lua_pushcfunction(L, set_direct);
        lua_pushcfunction(L, touch_stick);
        if (lua_pcall(L, 3, 0, 0) != LUA_OK) fprintf(stderr, "[camera] %s\n", lua_tostring(L, -1));
    }
    lua_settop(L, top);
}

}  // namespace mod_lua
#endif
