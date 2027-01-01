-- Opt-in presentation for independent counters and counterAtk rules.
local core = require("yunwulian.yun_modules.core")
local state = require("yunwulian.yun_modules.state")
local slowmo = require("yunwulian.yun_modules.slowmo")
local game_time = require("yunwulian.yun_modules.utils").get_game_time
local counter_effect = {}

local SLOWMO = "yun_modules.counter"
slowmo.register(SLOWMO, {
    speed = 0.15, duration = 0.3, recover_time = 0.2, total_duration = 0.4,
    priority = 10, allow_online = false,
})

local request_effect = sdk.find_type_definition("via.effect.script.ObjectEffectManager"):get_method(
    "requestEffect(via.effect.script.EffectID, via.vec3, via.Quaternion, via.GameObject, System.String, via.effect.script.EffectManager.WwiseTriggerInfo)")
local function effect_id(element)
    local id = sdk.create_instance("via.effect.script.EffectID", true):add_ref()
    id.ContainerID, id.ElementID = 0, element
    return id
end
-- Only the impact carries a sound trigger. Both layers use the same EPV delay.
local normal = { impact = effect_id(4761), blade = effect_id(4763) }
local immediate = { impact = effect_id(4762), blade = effect_id(4764) }
local default = {}
local function options(value)
    if value == true or value == nil then return default end
    return value
end

local owner, tracking
local hits, tracks = {}, {}
local camera_start, camera_from, camera_weight = nil, 0, 0

function counter_effect.clear_action()
    tracking = false
    for k in pairs(hits) do hits[k] = nil end
    for k in pairs(tracks) do tracks[k] = nil end
end

function counter_effect.reset()
    counter_effect.clear_action()
    owner, camera_start, camera_weight = nil, nil, 0
end

-- Rotate local +Y onto the weapon's world-space tangent.
local function swing_quaternion(dx, dy, dz)
    local length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length < 0.001 then return nil end
    local q = Quaternion.identity()
    if dy < -0.99999 * length then
        q.x, q.w = 1, 0
    else
        local norm = math.sqrt(2 * length * (length + dy))
        q.x, q.z, q.w = dz / norm, -dx / norm, (length + dy) / norm
    end
    return q
end

-- Subtract player translation, keeping the last valid tangent through hit-stop.
local function sample_swing(player, opt)
    local name, reach = opt.joint or "L_Weapon_00", opt.reach or 1.8
    local joint_tracks = tracks[name]
    if not joint_tracks then
        joint_tracks = {}
        tracks[name] = joint_tracks
    end
    local track = joint_tracks[reach]
    if not track then
        track = {}
        joint_tracks[reach] = track
    end
    local transform = player:get_GameObject():get_Transform()
    local joint = transform:getJointByName(name)
    if not joint or not joint:get_Valid() then return track.direction end
    local m, root = joint:get_WorldMatrix(), transform:get_Position()
    local tip = Vector3f.new(m[3].x + reach * m[2].x, m[3].y + reach * m[2].y, m[3].z + reach * m[2].z)
    local x, y, z = tip.x - root.x, tip.y - root.y, tip.z - root.z
    local last = track.last
    if last then
        local dx, dy, dz = x - last.x, y - last.y, z - last.z
        if dx * dx + dy * dy + dz * dz >= 1e-6 then
            track.direction = Vector3f.new(dx, dy, dz)
        end
    end
    track.last = Vector3f.new(x, y, z)
    return track.direction or m[2], tip
end

function counter_effect.update(counters, rule)
    local player = core.master_player
    if player ~= owner then
        counter_effect.reset()
        owner = player
    end
    tracking = false
    if not player or (not next(counters) and not rule.effect) then return end
    if not state.enabled() or state.is_pausing() then return end
    for _, entry in pairs(counters) do
        local scope = entry.scope
        if scope and scope.effect and entry.remaining_count > 0
            and (scope.weapon_type == nil or scope.weapon_type == core._wep_type)
            and (scope.bank_id == nil or scope.bank_id == core._action_bank_id) then
            tracking = true
            sample_swing(player, options(scope.effect))
        end
    end
    if rule.effect and rule[2] > 0 then
        tracking = true
        sample_swing(player, options(rule.effect))
    end
end

-- The camera envelope must survive the transition to the successful follow-up.
re.on_pre_application_entry("BeginRendering", function()
    if not camera_start then return end
    local elapsed = game_time() - camera_start
    if elapsed < 0 or elapsed >= 2.8 or not state.enabled() then
        camera_start, camera_weight = nil, 0
        return
    end
    local enter = elapsed < 0.8
    local t = enter and elapsed / 0.8 or (elapsed - 0.8) / 2.0
    local w = t < 0.5 and 2 * t * t or 1 - 2 * (1 - t) ^ 2
    camera_weight = enter and camera_from + (1 - camera_from) * w or 1 - w
    local camera = sdk.get_primary_camera()
    local go = camera and camera:get_GameObject()
    local transform = go and go:get_Transform()
    local joint = transform and transform:get_Joints():get_elements()[1]
    if not joint then return end
    local p = joint:get_LocalPosition()
    local k = camera_weight
    joint:set_LocalPosition(Vector3f.new(p.x + 0.22 * k, p.y - 0.10 * k, p.z - 0.60 * k))
    camera:set_FOV(camera:get_FOV() + 2.5 * k)
end)

local function dot_cross(a, b, c)
    return a.x * (b.y * c.z - b.z * c.y)
        + a.y * (b.z * c.x - b.x * c.z)
        + a.z * (b.x * c.y - b.y * c.x)
end

local function bind_hit_to_joint(joint, position)
    if not joint or not joint:get_Valid() then return nil end
    local matrix = joint:get_WorldMatrix()
    -- The inverse must account for monster scale.
    local a, b, c = matrix[0], matrix[1], matrix[2]
    local determinant = dot_cross(a, b, c)
    if math.abs(determinant) < 1e-8 then return nil end
    local d = Vector3f.new(position.x - matrix[3].x,
        position.y - matrix[3].y, position.z - matrix[3].z)
    return {
        joint = joint,
        local_position = Vector3f.new(dot_cross(d, b, c) / determinant,
            dot_cross(d, c, a) / determinant, dot_cross(d, a, b) / determinant),
    }
end

-- Called by the shared enemy-damage hook, only during opted-in actions.
function counter_effect.record_hit(args)
    if not tracking or owner ~= core.master_player or not core.master_player_index then return end
    local damage = sdk.to_managed_object(args[3])
    if not damage or damage:get_AttackerID() ~= core.master_player_index then return end
    local info = sdk.to_managed_object(args[4])
    if not info then return end
    local enemy = sdk.to_managed_object(args[2])
    local position = info:get_Position()
    local joints = info:get_DamageShapeFollowJoints()
    local joint = joints and joints:get_Count() > 0 and joints:get_Item(0) or nil
    hits[enemy:get_address()] = {
        position = Vector3f.new(position.x, position.y, position.z),
        anchor = bind_hit_to_joint(joint, position),
    }
end

local function hit_position(hit)
    if not hit then return end
    local anchor = hit.anchor
    if not anchor then return hit.position end
    if not anchor.joint:get_Valid() then return end
    local m, p = anchor.joint:get_WorldMatrix(), anchor.local_position
    return Vector3f.new(
        m[3].x + m[0].x * p.x + m[1].x * p.y + m[2].x * p.z,
        m[3].y + m[0].y * p.x + m[1].y * p.y + m[2].y * p.z,
        m[3].z + m[0].z * p.x + m[1].z * p.y + m[2].z * p.z)
end

local function nearby(position, root)
    if not position then return end
    local dx, dy, dz = position.x - root.x, position.y - root.y, position.z - root.z
    if dx * dx + dy * dy + dz * dz <= 25 then return position end
end

local function request_layer(manager, id, point, rotation)
    if not request_effect:call(manager, id, point, rotation, nil, nil, nil) then
        log.warn("[yun_modules] Could not start counter effect 0-" .. tostring(id.ElementID))
        return false
    end
    return true
end

-- Project the swing onto the camera plane without changing its screen position.
local function play_blade(manager, id, point, swing)
    local camera = sdk.get_primary_camera()
    if not camera then return false end
    local m = camera:get_WorldMatrix()
    local eye, normal = m[3], m[2]
    local x, y, z = point.x - eye.x, point.y - eye.y, point.z - eye.z
    local depth = x * normal.x + y * normal.y + z * normal.z
    if math.abs(depth) <= camera:get_NearClipPlane() then return false end
    local projection = camera:get_ProjectionMatrix()
    local front = math.max(1.45, math.min(2.55, 1.05 * math.abs(projection[1].y)))
    local k = front / math.abs(depth)
    local anchor = Vector3f.new(eye.x + k * x, eye.y + k * y, eye.z + k * z)
    local d = swing or m[1]
    local along = (d.x * normal.x + d.y * normal.y + d.z * normal.z) / depth
    local direction = swing_quaternion(d.x - along * x, d.y - along * y, d.z - along * z)
    if not direction then
        local up = m[1]
        direction = swing_quaternion(up.x, up.y, up.z)
    end
    return request_layer(manager, id, anchor, direction)
end

---@param context table set_counter / add_counter 的回调上下文
---@param config boolean|table|nil true 使用默认参数。可设置 immediate、joint、reach、camera 和 slowmo。
function counter_effect.play(context, config)
    if config == false then return false end
    local player = context.player
    if player ~= owner then
        counter_effect.reset()
        owner = player
    end
    local opt = options(config)
    local layers = opt.immediate and immediate or normal
    local swing, tip = sample_swing(player, opt)
    local root = player:get_GameObject():get_Transform():get_Position()
    local hit = context.enemy and hits[context.enemy:get_address()]
    local point = nearby(hit_position(hit), root) or nearby(context.position, root) or tip or context.position
    local manager = player:getObjectEffectManager()
    if not manager or not point then
        log.warn("[yun_modules] Missing counter effect manager or contact position")
        return false
    end
    if opt.slowmo ~= false then slowmo.trigger(SLOWMO, 0) end
    if opt.camera ~= false then camera_start, camera_from = game_time(), camera_weight end
    local rotation = swing and swing_quaternion(swing.x, swing.y, swing.z)
    local impact = request_layer(manager, layers.impact, point, rotation or Quaternion.identity())
    local blade = play_blade(manager, layers.blade, point, swing)
    return impact and blade
end

return counter_effect
