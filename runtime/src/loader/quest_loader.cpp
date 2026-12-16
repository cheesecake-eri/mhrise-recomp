// Quest Loader for the port. The PC plugin (RiseQuestLoader, github.com/Fexty12573/RiseQuestLoader) is a Windows DLL;
// this reads the same quest files and does the same job through the REFramework API the Lua mods use: each quest
// becomes a QuestData in QuestManager's dictionary, and hooks put it on the counter's lists and give it its text. Its
// custom spawns (quests/spawn/stage) answer EnemyManager when the game has no spawn of that name.
//
// The files: reframework/quests/*.json, as Quest Loader reads them, and reframework/data/quests/*.json, where newer
// monster mods ship theirs. A mod folder's reframework counts like the app's own. And the quest packs the menu adds
// (Mods → Custom quests): <data>/quests/<pack>/*.json with their spawns in spawn/stage. A pack whose folder starts
// with '#' is off, and so is a single quest renamed to .json.off. Also data/quest_icon_mappings.json, the icons newer
// builds of the plugin give monsters that mods add.

#include "loader/quest_loader.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <fstream>
#include <iterator>
#include <lua.hpp>
#include <string_view>
#include <utility>
#include <vector>

#include "loader/imports.h"
#include "loader/lua_data.h"
#include "nnsdk/ini.h"

namespace fs = std::filesystem;

namespace mod_lua {
namespace {

constexpr char kScript[] = R"lua(
local quest_files, spawn_files, language, reread, export_dir, show_ui, icon_files = ...

-- QuestText values getQuestTextCore is asked for, and the quest file's names for them
local TEXT_FIELDS = {[0] = "Name", [1] = "Client", [2] = "Description", [3] = "Target", [4] = "Fail"}
-- QuestType bits
local NORMAL, TOUR, ARENA, RAMPAGE, TRAINING, KYOUSEI = 1 | 2 | 4 | 8 | 16 | 128, 32, 64, 256, 512, 1024

local quests, ids, spawns = {}, {}, {}
local failed = {}
local originals = {}  -- the game's own quest each replacement stands in for, by ID

local reasons = {}  -- why each failed file failed, for the MOD UI
local function warn(what, err)
    failed[#failed + 1] = what
    reasons[what] = tostring(err)
    log.error("[quests] " .. what .. ": " .. tostring(err))
end

local function list_of(values, count, default)
    local out = {}
    for i = 1, count or #(values or {}) do
        local v = values and values[i]
        if v == nil then v = default end
        out[i] = v
    end
    return out
end

local function array(type_name, values)
    local a = sdk.create_managed_array(type_name, #values)
    for i, v in ipairs(values) do a[i - 1] = v end
    return a
end

-- A new object of the type. The game's QuestData has no constructor the reflection can call (Activator answers nil),
-- so then it's allocated plainly, as Quest Loader on PC makes all of them
local function new_object(type_name)
    local o = sdk.create_instance(type_name)
    if o == nil then o = sdk.create_instance(type_name, true) end
    if o == nil then error("can't create " .. type_name) end
    return o
end

local function set(object, field, value)
    if value ~= nil then object:set_field(field, value) end
end

local function column(rows, key, count, default)
    local out = {}
    for i = 1, count do
        local row = rows and rows[i]
        local v = row and row[key]
        if v == nil then v = default end
        out[i] = v
    end
    return out
end

-- The game's text language (OptionManager has it once a hunter is in), as quest files name languages
local LANGUAGES = {[0] = "JPN", [1] = "ENG", [2] = "FRE", [3] = "ITA", [4] = "GER", [5] = "SPA", [6] = "RUS",
                   [7] = "POL", [10] = "POR", [11] = "KOR", [12] = "ZHT", [13] = "ZHS", [21] = "ARA"}
local game_language
local function current_language()
    if game_language then return game_language end
    local ok, value = pcall(function()
        return sdk.get_managed_singleton("snow.gui.OptionManager"):call("getDisplayLanguage")
    end)
    local n = ok and (math.tointeger(value) or tonumber(tostring(value)))
    -- (0 is also what it answers before the options are read: it's trusted only with a hunter in the game)
    local pm = sdk.get_managed_singleton("snow.player.PlayerManager")
    local ready = pm and pcall(function() return pm:call("findMasterPlayer") end)
    if n and LANGUAGES[n] and ready then game_language = LANGUAGES[n] end
    return LANGUAGES[n] or language
end

-- The text for the game's language, else the file's fallback, else the first there is
local function pick_text(text, id, language)
    if not text or not text.QuestInfo then return nil end
    local chosen, fallback, first
    for _, info in ipairs(text.QuestInfo) do
        local filled = (info.Name or "") ~= "" or (info.Description or "") ~= "" or (info.Target or "") ~= ""
        first = first or info
        if info.Language == language and filled then chosen = info end
        if info.Language == text.FallbackLanguage then fallback = info end
    end
    local info = chosen or fallback or first
    if not info then return nil end
    return {Name = info.Name or ("Quest " .. id), Client = info.Client or "", Description = info.Description or "",
            Target = info.Target or "", Fail = info.Fail or ""}
end

local function build_normal(normal, data, id)
    set(normal, "_QuestType", data.QuestType)
    set(normal, "_QuestLv", data.QuestLevel)
    set(normal, "_EnemyLv", data.EnemyLevel)
    set(normal, "_MapNo", data.Map)
    set(normal, "_BaseTime", data.BaseTime)
    set(normal, "_TimeVariation", data.TimeVariation)
    set(normal, "_TimeLimit", data.TimeLimit)
    set(normal, "_QuestLife", data.Carts)
    normal:set_field("_OrderType", array("snow.quest.QuestOrderType", list_of(data.QuestConditions, nil, 0)))
    normal:set_field("_TargetType", array("snow.quest.QuestTargetType", list_of(data.TargetTypes, nil, 0)))
    normal:set_field("_TgtEmType", array("snow.enemy.EnemyDef.EmTypes", list_of(data.TargetMonsters, nil, 0)))
    normal:set_field("_TgtItemId", array("snow.data.ContentsIdSystem.ItemId", list_of(data.TargetItemIds, nil, 0)))
    normal:set_field("_TgtNum", array("System.UInt32", list_of(data.TargetAmounts, nil, 0)))
    normal:set_field("_BossEmType", array("snow.enemy.EnemyDef.EmTypes", column(data.Monsters, "Id", 7, 0)))
    normal:set_field("_BossSetCondition",
                     array("snow.QuestManager.BossSetCondition", column(data.Monsters, "SpawnCondition", 7, 0)))
    normal:set_field("_BossSetParam", array("System.UInt32", column(data.Monsters, "SpawnParam", 7, 0)))
    set(normal, "_InitExtraEmNum", data.ExtraMonsterCount)
    set(normal, "_IsSwapExitMarionette", data.SwapExitRide)
    normal:set_field("_SwapEmRate", array("System.Byte", list_of(data.SwapFrequencies, nil, 0)))
    normal:set_field("_SwapSetCondition",
                     array("snow.QuestManager.SwapSetCondition", list_of(data.SwapConditions, nil, 0)))
    normal:set_field("_SwapSetParam", array("System.Byte", list_of(data.SwapParams, nil, 0)))
    normal:set_field("_SwapExitTime", array("System.Byte", list_of(data.SwapExitTimes, nil, 0)))
    set(normal, "_SwapStopType", data.SwapStopType)
    set(normal, "_SwapStopParam", data.SwapStopParam)
    set(normal, "_SwapExecType", data.SwapExecType)
    local reward = data.Reward or {}
    set(normal, "_RemMoney", reward.Zenny)
    set(normal, "_RemVillagePoint", reward.Points)
    set(normal, "_RemRankPoint", reward.HRP)
    set(normal, "_SupplyTbl", data.SupplyTable)
    normal:set_field("_Icon", array("snow.gui.SnowGuiCommonUtility.Icon.EnemyIconFrameForQuestOrder",
                                    list_of(data.Icons, 5, 999)))
    set(normal, "_IsTutorial", data.Tutorial)
    set(normal, "_IsFromNpc", data.FromNpc)
    local arena = data.ArenaParam or {}
    set(normal, "_FenceDefaultActive", arena.FenceDefaultActive)
    set(normal, "_FenceActiveSec", arena.FenceUptime)
    set(normal, "_FenceDefaultWaitSec", arena.FenceInitialDelay)
    set(normal, "_FenceReloadSec", arena.FenceCooldown)
    normal:set_field("_IsUsePillar", array("System.Boolean", list_of(arena.Pillars, 3, false)))
    set(normal, "_AutoMatchHR", data.AutoMatchHR)
    set(normal, "_BattleBGMType", data.BattleBGMType)
    set(normal, "_ClearBGMType", data.ClearBGMType)
end

local function build_enemy(enemy, data)
    local small = data.SmallMonsters or {}
    set(enemy, "_EmsSetNo", small.SpawnType)
    set(enemy, "_ZakoVital", small.HealthTable)
    set(enemy, "_ZakoAttack", small.AttackTable)
    set(enemy, "_ZakoParts", small.PartTable)
    set(enemy, "_ZakoOther", small.OtherTable)
    set(enemy, "_ZakoMulti", small.MultiTable)
    local m = data.Monsters
    enemy:set_field("_RouteNo", array("System.Byte", column(m, "PathId", 7, 0)))
    enemy:set_field("_PartsTbl", array("System.UInt16", column(m, "PartTable", 7, 0)))
    enemy:set_field("_InitSetName", array("System.String", column(m, "SetName", 7, "")))
    enemy:set_field("_SubType", array("System.Byte", column(m, "SubType", 7, 0)))
    enemy:set_field("_VitalTbl", array("System.UInt16", column(m, "HealthTable", 7, 0)))
    enemy:set_field("_AttackTbl", array("System.UInt16", column(m, "AttackTable", 7, 0)))
    enemy:set_field("_OtherTbl", array("System.UInt16", column(m, "OtherTable", 7, 0)))
    enemy:set_field("_StaminaTbl", array("System.Byte", column(m, "StaminaTable", 7, 0)))
    enemy:set_field("_Scale", array("System.Byte", column(m, "Size", 7, 100)))
    enemy:set_field("_ScaleTbl", array("snow.enemy.EnemyDef.BossScaleTblType", column(m, "SizeTable", 7, 0)))
    enemy:set_field("_Difficulty", array("snow.enemy.EnemyDef.NandoYuragi", column(m, "Difficulty", 7, 0)))
    enemy:set_field("_BossMulti", array("System.Byte", column(m, "MultiTable", 7, 0)))
    enemy:set_field("_IndividualType",
                    array("snow.enemy.EnemyDef.EnemyIndividualType", column(m, "IndividualType", 7, 0)))
end

local function build_rampage(rampage, data)
    set(rampage, "_RandomSeed", data.Seed)
    set(rampage, "_Attr", data.QuestAttr)
    local waves = {}
    for i, wave in ipairs(data.Waves or {}) do
        local w = new_object("snow.quest.HyakuryuQuestData.WaveData")
        set(w, "_BossEm", wave.BossMonster)
        set(w, "_BossSubType", wave.BossSubType)
        set(w, "_OrderTblNo", wave.OrderTable)
        set(w, "_BossEmNandoTblNo", wave.BossMonsterNandoTable)
        set(w, "_WaveEmNandoTblNo", wave.WaveMonsterNandoTable)
        w:set_field("_EmTable", array("snow.enemy.EnemyDef.EmTypes", list_of(wave.Monsters, nil, 0)))
        waves[i] = w
    end
    rampage:set_field("_WaveData", array("snow.quest.HyakuryuQuestData.WaveData", waves))
    set(rampage, "_QuestLv", data.QuestLevel)
    set(rampage, "_MapNo", data.Map)
    set(rampage, "_Category", data.Category)
    set(rampage, "_IsVillage", data.IsVillage)
    set(rampage, "_BaseTime", data.BaseTime)
    set(rampage, "_StartBlockNo", data.StartBlock)
    set(rampage, "_EndBlockNo", data.EndBlock)
    set(rampage, "_ExtraEmWaveNo", data.ExtraWaveCount)
    set(rampage, "_ExtraEmNandoTblNo", data.ExtraMonsterNandoTable)
    set(rampage, "_NushiOrderTblNo", data.ApexOrderTable)
    set(rampage, "_HmUnlockTblNo", data.WeaponUnlockTable)
    rampage:set_field("_SubTarget", array("snow.quest.QuestTargetType", list_of(data.SubTargets, nil, 0)))
    set(rampage, "_SubTarget5WaveNo", data.SubTarget5Wave)
end

local function build(file)
    local id = file.QuestID
    local text = file.QuestText
    local normal = new_object("snow.quest.NormalQuestData.Param")
    local enemy = new_object("snow.quest.NormalQuestDataForEnemy.Param")
    normal:set_field("_QuestNo", id)
    normal:set_field("_DbgName", text and text.DebugName or "")
    normal:set_field("_DbgClient", text and text.DebugClient or "")
    normal:set_field("_DbgContent", text and text.DebugDescription or "")
    if file.QuestData then build_normal(normal, file.QuestData, id) end
    if file.EnemyData then build_enemy(enemy, file.EnemyData) end
    local quest = new_object("snow.quest.QuestData")
    quest:call("set_RawNormal", normal)
    quest:call("set_RawEnemy", enemy)
    local data = file.QuestData or {}
    local q = {object = quest, texts = text, text = {}, type = data.QuestType or 0,
               untitled = {Name = "Quest " .. id, Client = "", Description = "", Target = "", Fail = ""},
               level = data.QuestLevel or -1, enemy = data.EnemyLevel or -1}
    if file.RampageData and file.RampageData.Seed then
        local rampage = new_object("snow.quest.HyakuryuQuestData")
        build_rampage(rampage, file.RampageData)
        quest:call("set_Hyakuryu", rampage)
        q.rampage = true
        q.level = file.RampageData.QuestLevel or q.level
    end
    return q
end

-- Every quest and spawn file, built anew (at start and on Reload Quests). A file of a pack that's turned off in the
-- menu (.json.off) is still read, so the MOD UI can turn its quest on.
local function load_all(qf, sf)
    quests, ids, spawns, failed, reasons = {}, {}, {}, {}, {}
    for _, f in ipairs(qf) do
        local ok, err = pcall(function()
            local file = json.load_string(f.text)
            if type(file) ~= "table" or not file.QuestID then error("no QuestID: not a quest file") end
            local id = math.tointeger(file.QuestID)
            local q = build(file)
            q.id, q.path, q.source, q.on = id, f.path, f.source, f.on
            if not quests[id] or (q.on and not quests[id].on) then
                if not quests[id] then ids[#ids + 1] = id end
                quests[id] = q
            end
        end)
        if not ok then warn(f.name, err) end
    end
    table.sort(ids)
    for _, f in ipairs(sf) do
        local ok, err = pcall(function()
            local file = json.load_string(f.text)
            if type(file) ~= "table" or not file.Setters then error("no Setters: not a spawn file") end
            spawns[#spawns + 1] = file
        end)
        if not ok then warn(f.name, err) end
    end
end

local manager = sdk.get_managed_singleton("snow.QuestManager")
local function dictionary()
    manager = manager or sdk.get_managed_singleton("snow.QuestManager")
    return manager and manager:get_field("_QuestDataDictionary")
end

local function is_ours(object)
    if not object then return false end
    local address = object:get_address()
    for _, id in ipairs(ids) do
        if quests[id].object:get_address() == address then return true end
    end
    return false
end

-- Into the dictionary the game looks quests up in. A quest the game already has is replaced (Quest Loader's
-- replacement quests); its own text stays unless the file brings some, and it comes back when the quest is off.
local function put(dict, q)
    if dict:call("ContainsKey", q.id) then
        local current = dict:call("get_Item", q.id)
        if current and not is_ours(current) then originals[q.id] = current end
    end
    q.replaces = originals[q.id] ~= nil
    if q.on then
        dict:call("set_Item", q.id, q.object)
    elseif originals[q.id] then
        dict:call("set_Item", q.id, originals[q.id])
    elseif dict:call("ContainsKey", q.id) and is_ours(dict:call("get_Item", q.id)) then
        dict:call("Remove", q.id)
    end
end

local function install()
    local dict = dictionary()
    if not dict then return false end
    for _, id in ipairs(ids) do put(dict, quests[id]) end
    return true
end

-- Before a reload: the dictionary as the game had it
local function uninstall()
    local dict = dictionary()
    if not dict then return end
    for _, id in ipairs(ids) do
        if originals[id] then dict:call("set_Item", id, originals[id])
        elseif dict:call("ContainsKey", id) and is_ours(dict:call("get_Item", id)) then dict:call("Remove", id) end
    end
end

local hooked, missing, hooks_done = 0, {}, false
local function hook(type_name, method_name, pre, post)
    local t = sdk.find_type_definition(type_name)
    local m = t and t:get_method(method_name)
    local ok, err = pcall(function()
        if not m then error("not in this game") end
        sdk.hook(m, pre, post)
    end)
    if ok then hooked = hooked + 1 else missing[#missing + 1] = method_name .. " (" .. tostring(err) .. ")" end
end

local function int32(arg)
    local v = sdk.to_int64(arg) & 0xffffffff
    return v >= 0x80000000 and v - 0x100000000 or v
end

local function store() return thread.get_hook_storage() end

-- The hooks, once there's a quest or a spawn to serve (none before: nothing runs on the game's calls then)
local function install_hooks()
    if hooks_done or (#ids == 0 and #spawns == 0) then return end
    hooks_done = true

    -- (the game builds its dictionary again when it loads a save: the quests go back in)
    hook("snow.QuestManager", "initQuestDataDictionary", function(args)
        manager = sdk.to_managed_object(args[2]) or manager
        originals = {}
    end, function(retval)
        install()
        return retval
    end)

    hook("snow.quest.QuestData", "getQuestTextCore", function(args)
        local s = store()
        s.text = nil
        local field = TEXT_FIELDS[int32(args[3])]
        local this = field and sdk.to_managed_object(args[2])
        local id = this and this:call("getQuestNo")
        local q = id and quests[id]
        if not q or not q.on then return end
        local lang = current_language()
        if q.text[lang] == nil then q.text[lang] = pick_text(q.texts, id, lang) or false end
        local text = q.text[lang] or not q.replaces and q.untitled
        if text then s.text = text[field] end
    end, function(retval)
        local text = store().text
        if text == nil then return retval end
        return sdk.create_managed_string(text)
    end)

    -- The counter's selection decides which list is being made; its manager comes and goes with the counter menu
    local counter
    hook("snow.gui.fsm.questcounter.GuiQuestCounterFsmManager", "awake", function(args)
        counter = sdk.to_managed_object(args[2])
    end, nil)

    local function belongs(q, menu, level)
        if not q.on or q.replaces or q.rampage or q.level ~= level then return false end
        if menu == 0 then return q.enemy == 0 and q.type & NORMAL ~= 0 end
        if menu == 2 then return q.enemy == 1 and q.type & NORMAL ~= 0 end
        if menu == 1 then return q.enemy == 2 and q.type & NORMAL ~= 0 end
        if menu == 12 then return q.enemy == 3 and q.type & NORMAL ~= 0 end
        if menu == 20 then return (q.enemy == 1 or q.enemy == 2) and q.type & NORMAL ~= 0 end
        if menu == 4 then return q.type & TRAINING ~= 0 end
        if menu == 7 then return q.type & ARENA ~= 0 end
        if menu == 14 then return q.type & KYOUSEI ~= 0 end
        if menu == 6 then return q.type & TOUR ~= 0 end
        return false
    end

    hook("snow.QuestManager", "makeQuestNoList", nil, function(retval)
        local list = sdk.to_managed_object(retval)
        if not list or not counter then return retval end
        local ok, err = pcall(function()
            local menu = counter:call("getQuestCounterSelectedTopMenu")
            local level = counter:call("convertLeveLMenuToQuestLevel", counter:call("getQuestCounterSelectedLevelMenu"))
            for _, id in ipairs(ids) do
                if belongs(quests[id], menu, level) and not list:call("Contains", id) then list:call("Add", id) end
            end
        end)
        if not ok then log.error("[quests] quest list: " .. tostring(err)) end
        return retval
    end)

    hook("snow.QuestManager", "makeQuestList_Hyakuryu", function(args)
        local s = store()
        s.village = (sdk.to_int64(args[4]) & 1) == 1
        s.rank = int32(args[5])
    end, function(retval)
        local s = store()
        local list = sdk.to_managed_object(retval)
        if not list or s.village then return retval end
        for _, id in ipairs(ids) do
            local q = quests[id]
            if q.on and q.rampage and not q.replaces and q.type & RAMPAGE ~= 0 and
                ((s.rank == 0 and q.level >= 3) or (s.rank ~= 0 and q.level <= 2)) then
                list:call("Add", q.object)
            end
        end
        return retval
    end)

    -- Online quests are the game's own: a loaded one is offered as a single-player quest only
    hook("snow.quest.QuestUtility", "isSingleQuest", function(args)
        local q = quests[int32(args[2])]
        store().ours = q ~= nil and q.on
    end, function(retval)
        if store().ours then return false end
        return retval
    end)

    local last_setter

    local function set_info(setter)
        if setter.object then return setter.object end
        local lots = {}
        for i, spawn in ipairs(setter.Spawns or {}) do
            local lot = new_object("snow.enemy.EnemyBossInitSetData.LotInfo")
            lot:set_field("Lot", spawn.Chance or 0)
            lot:set_field("Block", spawn.Area or 0)
            lot:set_field("_ID", spawn.SubSpawn or 0)
            lots[i] = lot
        end
        local info = new_object("snow.enemy.EnemyBossInitSetData.SetInfo")
        info:set_field("_SetName", setter.SetName or "")
        info:set_field("Info", array("snow.enemy.EnemyBossInitSetData.LotInfo", lots))
        setter.object = info
        return info
    end

    local function position(spawn)
        if spawn.object then return spawn.object end
        local c = spawn.Coordinates
        local p = new_object("snow.EnemyBossInitSetInfo")
        p:set_field("_BlockNo", spawn.Area or 0)
        p:set_field("_UniqueID", spawn.SubSpawn or 0)
        p:set_field("_Pos", Vector3f.new(c.X or 0, c.Y or 0, c.Z or 0))
        p:set_field("_UniqueName", "CustomSpawn")
        p:set_field("_Radius", 10.0)
        p:set_field("_PosType", 0)
        p:set_field("_Angle", 10.0)
        spawn.object = p
        return p
    end

    local function text_of(arg)
        local v = sdk.to_managed_object(arg)
        if type(v) == "string" or v == nil then return v end
        return v:call("ToString")
    end

    hook("snow.enemy.EnemyManager", "findBossInitSetInfo", function(args)
        local s = store()
        s.map = int32(args[4])
        s.name = #spawns > 0 and text_of(args[5]) or nil
    end, function(retval)
        last_setter = nil
        if #spawns == 0 or sdk.to_int64(retval) ~= 0 then return retval end
        local s = store()
        local quest = manager and manager:call("getQuestNo")
        for _, spawn in ipairs(spawns) do
            if spawn.Map == s.map and (spawn.QuestID == nil or spawn.QuestID == quest) then
                for _, setter in ipairs(spawn.Setters) do
                    if setter.SetName == s.name then
                        last_setter = setter
                        return set_info(setter)
                    end
                end
            end
        end
        return retval
    end)

    hook("snow.enemy.EnemyManager", "findBossInitPosition", function(args)
        local s = store()
        s.block = int32(args[3])
        s.id = int32(args[4])
    end, function(retval)
        if sdk.to_int64(retval) ~= 0 or not last_setter then return retval end
        local s = store()
        for _, spawn in ipairs(last_setter.Spawns or {}) do
            if spawn.Area == s.block and spawn.SubSpawn == s.id and spawn.Coordinates then
                last_setter = nil
                return position(spawn)
            end
        end
        return retval
    end)
end

-- Quest icon mappings (reframework/data/quest_icon_mappings.json, as newer builds of Quest Loader read them for monster
-- mods that add a monster): [{"EnemyType": 356, "Frame": 356, "ReferenceFrame": 33}, ...]. A new monster's boss icon
-- is Frame (getBossEnemyIconFrame answers it for EnemyType), and a quest's icon list entry Frame is drawn as the game
-- draws ReferenceFrame (a monster it knows) but answers Frame, as the PC plugin's two hooks do.
local icon_by_enemy, icon_by_frame, icon_count = {}, {}, 0
local function read_icons()
    for _, f in ipairs(icon_files or {}) do
        local ok, list = pcall(json.load_string, f.text)
        if not ok or type(list) ~= "table" or (#list == 0 and next(list) ~= nil) then
            log.info("[QuestLoader] Icon mappings must be an array: " .. f.path)
        else
            for _, m in ipairs(list) do
                local enemy, frame, reference = m.EnemyType, m.Frame, m.ReferenceFrame
                if math.type(enemy) ~= "integer" or math.type(frame) ~= "integer" or math.type(reference) ~= "integer" then
                    log.info("[QuestLoader] Invalid icon mapping in " .. f.path)
                elseif icon_by_enemy[enemy] or icon_by_frame[frame] then
                    log.info(string.format("[QuestLoader] Duplicate enemy or icon frame (%d, %d) in %s", enemy, frame, f.path))
                else
                    local entry = {enemy = enemy, frame = frame, reference = reference}
                    icon_by_enemy[enemy], icon_by_frame[frame] = entry, entry
                    icon_count = icon_count + 1
                end
            end
        end
    end
end

local function install_icon_hooks()
    if icon_count == 0 then return end
    local icon = sdk.find_type_definition("snow.gui.SnowGuiCommonUtility.Icon")
    if not icon then missing[#missing + 1] = "icon mappings (no Icon type)"; return end
    -- The order icon's method: the one of that name answering a System.Single (Quest Loader's own test)
    local order
    for _, m in ipairs(icon:get_methods()) do
        if m:get_name() == "getEnemyIconFrameForQuestOrder" then
            local ok, rt = pcall(function() return m:get_return_type():get_full_name() end)
            if ok and rt == "System.Single" then
                if order then order = false; break end
                order = m
            end
        end
    end
    local boss = icon:get_method("getBossEnemyIconFrame(snow.enemy.EnemyDef.EmTypes, System.Boolean)")
    if not boss or not order then
        missing[#missing + 1] = order == false and "icon mappings (ambiguous quest icon method)"
            or "icon mappings (required icon methods missing)"
        return
    end
    local ok, err = pcall(function()
        sdk.hook(boss, function(args)
            local m = icon_by_enemy[int32(args[2])]
            if m then
                store().icon_boss = m.frame
                return sdk.PreHookResult.SKIP_ORIGINAL
            end
            store().icon_boss = nil
        end, function(retval)
            local frame = store().icon_boss
            if frame then store().icon_boss = nil; return sdk.to_ptr(frame) end
            return retval
        end)
        sdk.hook(order, function(args)
            local m = icon_by_frame[int32(args[2])]
            store().icon_order = m and m.frame or nil
            if m then args[2] = sdk.to_ptr(m.reference) end
        end, function(retval)
            local frame = store().icon_order
            if frame then store().icon_order = nil; return sdk.float_to_ptr(frame) end
            return retval
        end)
    end)
    if ok then
        hooked = hooked + 2
        log.info(string.format("[QuestLoader] Native icon mappings active: %d", icon_count))
    else
        missing[#missing + 1] = "icon mappings (" .. tostring(err) .. ")"
    end
end

local function summary()
    local on = 0
    for _, id in ipairs(ids) do if quests[id].on then on = on + 1 end end
    local text = string.format("Quest Loader: %d quests (%d on), %d spawn files", #ids, on, #spawns)
    if icon_count > 0 then text = text .. string.format(", %d icon mappings", icon_count) end
    if #failed > 0 then text = text .. string.format("; %d not loaded", #failed) end
    if #missing > 0 then text = text .. "; not hooked: " .. table.concat(missing, ", ") end
    return text
end

-- A quest on or off at once, and its file renamed (.json / .json.off) so the menu and the next start agree. A quest
-- from a mod's own folder changes only until the next start.
local function set_on(q, on)
    q.on = on
    local dict = dictionary()
    if dict then put(dict, q) end
    if q.path and q.source and q.source:sub(1, 5) == "pack:" then
        local to = on and q.path:gsub("%.off$", "") or q.path .. ".off"
        if to ~= q.path and os.rename(q.path, to) then q.path = to end
    end
end

-- Quest Loader's Reload Quests: a quest being played is cancelled first, as on PC
local function reload()
    pcall(function()
        if manager and manager:call("isActiveQuest") then manager:call("questCancel") end
    end)
    uninstall()
    originals = {}
    local qf, sf = reread()
    load_all(qf, sf)
    install()
    install_hooks()
    log.info("[quests] " .. summary())
end

-- ---- Quest Exporter: a quest of the game (or a loaded one) as a quest file, as Quest Loader's exporter writes them ----

-- A value from a managed array or field as plain Lua: numbers, booleans and text
local function plain(v)
    local t = type(v)
    if t == "number" or t == "boolean" or t == "string" or v == nil then return v end
    for _, field in ipairs({"value__", "mValue"}) do
        local ok, n = pcall(function() return v:get_field(field) end)
        if ok and n ~= nil then return n end
    end
    local ok, text = pcall(function() return v:call("ToString") end)
    if ok then return tonumber(text) or text end
    return nil
end

local function values(object, field)
    local a = object and object:get_field(field)
    local out = {}
    if not a then return out end
    local ok, list = pcall(function() return a:get_elements() end)
    for i, v in ipairs(ok and list or {}) do out[i] = plain(v) end
    return out
end

local function rows(object, columns)
    local cols, n = {}, 0
    for key, field in pairs(columns) do
        cols[key] = values(object, field)
        n = math.max(n, #cols[key])
    end
    local out = {}
    for i = 1, n do
        local row = {}
        for key in pairs(columns) do row[key] = cols[key][i] end
        out[i] = row
    end
    return out
end

local function get(object, field)
    local ok, v = pcall(function() return object:get_field(field) end)
    return ok and plain(v) or nil
end

local function export_quest(id)
    local dict = dictionary()
    if not dict or not dict:call("ContainsKey", id) then return nil, "no quest " .. id .. " in the game" end
    local quest = dict:call("get_Item", id)
    local normal, enemy = quest:call("get_RawNormal"), quest:call("get_RawEnemy")
    local file = {QuestID = id}
    local info = {Language = current_language()}
    for n, key in pairs(TEXT_FIELDS) do
        local ok, text = pcall(function() return quest:call("getQuestText", n, nil) end)
        info[key] = ok and text and tostring(text) or ""
    end
    file.QuestText = {QuestInfo = {info}, FallbackLanguage = info.Language,
                      DebugName = normal and get(normal, "_DbgName") or "",
                      DebugClient = normal and get(normal, "_DbgClient") or "",
                      DebugDescription = normal and get(normal, "_DbgContent") or ""}
    if normal then
        local d = {QuestType = get(normal, "_QuestType"), QuestLevel = get(normal, "_QuestLv"),
                   EnemyLevel = get(normal, "_EnemyLv"), Map = get(normal, "_MapNo"),
                   BaseTime = get(normal, "_BaseTime"), TimeVariation = get(normal, "_TimeVariation"),
                   TimeLimit = get(normal, "_TimeLimit"), Carts = get(normal, "_QuestLife"),
                   QuestConditions = values(normal, "_OrderType"), TargetTypes = values(normal, "_TargetType"),
                   TargetMonsters = values(normal, "_TgtEmType"), TargetItemIds = values(normal, "_TgtItemId"),
                   TargetAmounts = values(normal, "_TgtNum"),
                   Monsters = rows(normal, {Id = "_BossEmType", SpawnCondition = "_BossSetCondition",
                                            SpawnParam = "_BossSetParam"}),
                   ExtraMonsterCount = get(normal, "_InitExtraEmNum"), SwapExitRide = get(normal, "_IsSwapExitMarionette"),
                   SwapFrequencies = values(normal, "_SwapEmRate"), SwapConditions = values(normal, "_SwapSetCondition"),
                   SwapParams = values(normal, "_SwapSetParam"), SwapExitTimes = values(normal, "_SwapExitTime"),
                   SwapStopType = get(normal, "_SwapStopType"), SwapStopParam = get(normal, "_SwapStopParam"),
                   SwapExecType = get(normal, "_SwapExecType"),
                   Reward = {Zenny = get(normal, "_RemMoney"), Points = get(normal, "_RemVillagePoint"),
                             HRP = get(normal, "_RemRankPoint")},
                   SupplyTable = get(normal, "_SupplyTbl"), Icons = values(normal, "_Icon"),
                   Tutorial = get(normal, "_IsTutorial"), FromNpc = get(normal, "_IsFromNpc"),
                   ArenaParam = {FenceDefaultActive = get(normal, "_FenceDefaultActive"),
                                 FenceUptime = get(normal, "_FenceActiveSec"),
                                 FenceInitialDelay = get(normal, "_FenceDefaultWaitSec"),
                                 FenceCooldown = get(normal, "_FenceReloadSec"), Pillars = values(normal, "_IsUsePillar")},
                   AutoMatchHR = get(normal, "_AutoMatchHR"), BattleBGMType = get(normal, "_BattleBGMType"),
                   ClearBGMType = get(normal, "_ClearBGMType")}
        file.QuestData = d
    end
    if enemy then
        file.EnemyData = {
            SmallMonsters = {SpawnType = get(enemy, "_EmsSetNo"), HealthTable = get(enemy, "_ZakoVital"),
                             AttackTable = get(enemy, "_ZakoAttack"), PartTable = get(enemy, "_ZakoParts"),
                             OtherTable = get(enemy, "_ZakoOther"), MultiTable = get(enemy, "_ZakoMulti")},
            Monsters = rows(enemy, {PathId = "_RouteNo", PartTable = "_PartsTbl", SetName = "_InitSetName",
                                    SubType = "_SubType", HealthTable = "_VitalTbl", AttackTable = "_AttackTbl",
                                    OtherTable = "_OtherTbl", StaminaTable = "_StaminaTbl", Size = "_Scale",
                                    SizeTable = "_ScaleTbl", Difficulty = "_Difficulty", MultiTable = "_BossMulti",
                                    IndividualType = "_IndividualType"})}
    end
    local ok, rampage = pcall(function() return quest:call("get_Hyakuryu") end)
    if ok and rampage then
        local waves = {}
        local wa = rampage:get_field("_WaveData")
        local okw, list = pcall(function() return wa:get_elements() end)
        for i, w in ipairs(okw and list or {}) do
            waves[i] = {BossMonster = get(w, "_BossEm"), BossSubType = get(w, "_BossSubType"),
                        OrderTable = get(w, "_OrderTblNo"), BossMonsterNandoTable = get(w, "_BossEmNandoTblNo"),
                        WaveMonsterNandoTable = get(w, "_WaveEmNandoTblNo"), Monsters = values(w, "_EmTable")}
        end
        file.RampageData = {Seed = get(rampage, "_RandomSeed"), QuestAttr = get(rampage, "_Attr"), Waves = waves,
                            QuestLevel = get(rampage, "_QuestLv"), Map = get(rampage, "_MapNo"),
                            Category = get(rampage, "_Category"), IsVillage = get(rampage, "_IsVillage"),
                            BaseTime = get(rampage, "_BaseTime"), StartBlock = get(rampage, "_StartBlockNo"),
                            EndBlock = get(rampage, "_EndBlockNo"), ExtraWaveCount = get(rampage, "_ExtraEmWaveNo"),
                            ExtraMonsterNandoTable = get(rampage, "_ExtraEmNandoTblNo"),
                            ApexOrderTable = get(rampage, "_NushiOrderTblNo"),
                            WeaponUnlockTable = get(rampage, "_HmUnlockTblNo"),
                            SubTargets = values(rampage, "_SubTarget"), SubTarget5Wave = get(rampage, "_SubTarget5WaveNo")}
    else
        file.RampageData = {}
    end
    local dir = export_dir()
    local path = dir .. "/q" .. id .. ".json"
    local f = io.open(path, "w")
    if not f then return nil, "can't write " .. path end
    f:write(json.dump_string(file, 4))
    f:close()
    return path
end

-- Every quest the game has: the keys of its dictionary
local function game_quest_ids()
    local dict = dictionary()
    local out = {}
    local ok = pcall(function()
        for _, e in ipairs(dict:get_field("_entries"):get_elements()) do
            local key = plain(e:get_field("key"))
            local next = plain(e:get_field("hashCode"))
            if key and next and next >= 0 and dict:call("ContainsKey", key) then out[#out + 1] = key end
        end
    end)
    table.sort(out)
    return ok and out or nil
end

load_all(quest_files, spawn_files)
read_icons()
install_icon_hooks()  -- (before the quests: a monster mod's icons work even if its quests can't be added yet)
if #ids > 0 and not install() then return "Quest Loader: QuestManager isn't up yet; quests not added" end
install_hooks()
-- The scripts reloading (a mod or a quest pack changed): the dictionary goes back to the game's before the next run
-- of this puts its own quests in (tdb_lua.cpp calls it)
__quest_loader_unload = uninstall

-- The MOD UI's Quest Loader section, as the window of the PC plugin: reload, each quest on or off, the exporter
if show_ui then
    local export_id, status = 0, ""
    local function quest_name(q)
        local lang = current_language()
        if q.text[lang] == nil then q.text[lang] = pick_text(q.texts, q.id, lang) or false end
        return ((q.text[lang] or q.untitled).Name:gsub("<[^>]*>", ""))
    end
    local function quest_rows(replacements)
        for _, id in ipairs(ids) do
            local q = quests[id]
            if (originals[id] ~= nil) == replacements then
                local changed, on = imgui.checkbox(string.format("[%d] %s##q%d", id, quest_name(q), id), q.on)
                if changed then set_on(q, on) end
            end
        end
    end
    re.on_draw_ui(function()
        if not imgui.tree_node("Quest Loader") then return end
        if imgui.button("Reload Quests") then
            local ok, err = pcall(reload)
            status = ok and "Reloaded." or ("Reload failed: " .. tostring(err))
        end
        imgui.text(summary())
        if imgui.tree_node("Custom Quests") then
            quest_rows(false)
            imgui.tree_pop()
        end
        if imgui.tree_node("Replacement Quests") then
            quest_rows(true)
            imgui.tree_pop()
        end
        if imgui.tree_node("Quest Exporter") then
            local changed, value = imgui.drag_int("Quest ID", export_id, 1, 0, 9999999)
            if changed then export_id = value end
            if imgui.button("Export Quest") then
                local path, err = export_quest(export_id)
                status = path and ("Saved " .. path) or err
            end
            imgui.same_line()
            if imgui.button("Export All Quests") then
                local list = game_quest_ids()
                if not list then status = "Couldn't list the game's quests"
                else
                    local saved = 0
                    for _, id in ipairs(list) do
                        if pcall(export_quest, id) then saved = saved + 1 end
                    end
                    status = string.format("Saved %d quests in %s", saved, export_dir())
                end
            end
            imgui.tree_pop()
        end
        if #failed > 0 and imgui.tree_node(string.format("Not loaded (%d)", #failed)) then
            for _, name in ipairs(failed) do
                imgui.text_colored(name .. ": " .. (reasons[name] or "?"), 0xFF7080F0)
            end
            imgui.tree_pop()
        end
        if status ~= "" then imgui.text(status) end
        imgui.tree_pop()
    end)
end

if #ids == 0 and #spawns == 0 then
    return #failed > 0 and ("Quest Loader: nothing added; failed: " .. table.concat(failed, ", ")) or nil
end
return summary()
)lua";

struct QuestFile {
    std::string name, text, path, source;  // source: "pack:<name>" for the menu's packs, else the folder
    bool on = true;
};

// Its .json files (and with off, the ones a pack has turned off: .json.off), by name
void read_folder(const fs::path &dir, std::vector<QuestFile> &out, const std::string &source, bool off = false) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return;
    std::vector<std::pair<fs::path, bool>> paths;
    for (const auto &entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        auto ends = [&](const char *tail) {
            const size_t n = strlen(tail);
            return name.size() > n && strcasecmp(name.c_str() + name.size() - n, tail) == 0;
        };
        if (ends(".json")) paths.emplace_back(entry.path(), true);
        else if (off && ends(".json.off")) paths.emplace_back(entry.path(), false);
    }
    std::sort(paths.begin(), paths.end());
    for (const auto &[path, on] : paths) {
        std::ifstream in(path, std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (text.compare(0, 3, "\xEF\xBB\xBF") == 0) text.erase(0, 3);  // (editors on Windows save quests with one)
        out.push_back({path.filename().string(), std::move(text), path.string(), source, on});
    }
}

// Quest icon mappings: data/quest_icon_mappings.json of each reframework folder (the PC plugin reads that one file)
void collect_icons(const fs::path &framework, std::vector<QuestFile> &icons) {
    for (const auto &root : framework_roots(framework)) {
        const fs::path path = root / "data" / "quest_icon_mappings.json";
        std::error_code ec;
        if (!fs::is_regular_file(path, ec)) continue;
        std::ifstream in(path, std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (text.compare(0, 3, "\xEF\xBB\xBF") == 0) text.erase(0, 3);
        icons.push_back({path.filename().string(), std::move(text), path.string(), root.string(), true});
    }
}

void collect(const fs::path &framework, std::vector<QuestFile> &quests, std::vector<QuestFile> &spawns) {
    for (const auto &root : framework_roots(framework))
        for (const char *dir : {"quests", "data/quests"}) {
            read_folder(root / dir, quests, root.string());
            read_folder(root / dir / "spawn" / "stage", spawns, root.string());
        }
    if (const char *data = std::getenv("NIER_DATA")) {
        std::error_code ec;
        std::vector<fs::path> packs;
        for (const auto &entry : fs::directory_iterator(fs::path(data) / "quests", ec)) {
            const std::string name = entry.path().filename().string();
            if (entry.is_directory(ec) && !name.empty() && name.front() != '.') packs.push_back(entry.path());
        }
        std::sort(packs.begin(), packs.end());
        for (const auto &pack : packs) {
            // A pack turned off ('#') still lists its quests, off, for the MOD UI; its spawns stay out
            std::string name = pack.filename().string();
            const bool on = name.front() != '#';
            if (!on) name.erase(0, 1);
            const size_t first = quests.size();
            read_folder(pack, quests, "pack:" + name, true);
            if (!on)
                for (size_t i = first; i < quests.size(); ++i) quests[i].on = false;
            else
                read_folder(pack / "spawn" / "stage", spawns, "pack:" + name);
        }
    }
}

void push_files(lua_State *L, const std::vector<QuestFile> &files) {
    lua_createtable(L, int(files.size()), 0);
    for (size_t i = 0; i < files.size(); ++i) {
        lua_createtable(L, 0, 5);
        lua_pushlstring(L, files[i].name.data(), files[i].name.size());
        lua_setfield(L, -2, "name");
        lua_pushlstring(L, files[i].text.data(), files[i].text.size());
        lua_setfield(L, -2, "text");
        lua_pushlstring(L, files[i].path.data(), files[i].path.size());
        lua_setfield(L, -2, "path");
        lua_pushlstring(L, files[i].source.data(), files[i].source.size());
        lua_setfield(L, -2, "source");
        lua_pushboolean(L, files[i].on);
        lua_setfield(L, -2, "on");
        lua_rawseti(L, -2, lua_Integer(i + 1));
    }
}

// Reload Quests: the files again (upvalue: the app's reframework folder)
int reread(lua_State *L) {
    std::vector<QuestFile> quests, spawns;
    collect(lua_tostring(L, lua_upvalueindex(1)), quests, spawns);
    push_files(L, quests);
    push_files(L, spawns);
    return 2;
}

// Where the exporter writes: <data>/exported_quests, beside the game's other folders (PC's is
// reframework/exported_quests), outside the packs so it's never loaded
int export_dir(lua_State *L) {
    const char *data = std::getenv("NIER_DATA");
    const fs::path dir = data ? fs::path(data) / "exported_quests"
                              : fs::path(lua_tostring(L, lua_upvalueindex(1))) / "exported_quests";
    std::error_code ec;
    fs::create_directories(dir, ec);
    lua_pushstring(L, dir.c_str());
    return 1;
}

// The game's language, as quest files name them. The game takes its language from the one the port gives it.
const char *quest_language() {
    using Desired = uint64_t (*)();
    auto *desired = reinterpret_cast<Desired>(nnsdk_symbol("_ZN2nn2oe18GetDesiredLanguageEv"));
    char code[9] = {};
    if (desired) {
        const uint64_t raw = desired();
        memcpy(code, &raw, 8);
    }
    const std::string_view c = code;
    if (c.starts_with("zh"))
        return c.find("Hant") != std::string_view::npos || c.find("TW") != std::string_view::npos ? "ZHT" : "ZHS";
    static constexpr std::pair<std::string_view, const char *> kCodes[] = {
        {"ja", "JPN"}, {"fr", "FRE"}, {"de", "GER"}, {"it", "ITA"},
        {"es", "SPA"}, {"ru", "RUS"}, {"ko", "KOR"}, {"pt", "POR"},
    };
    const auto language = c.substr(0, c.find('-'));
    for (auto [nintendo, quest] : kCodes)
        if (language == nintendo) return quest;
    return "ENG";
}

}  // namespace

bool load_quests(lua_State *L, const fs::path &framework, std::string &message) {
    std::vector<QuestFile> quests, spawns, icons;
    collect(framework, quests, spawns);
    collect_icons(framework, icons);
    message.clear();
    // The MOD UI's section (Settings → Mods & cheats → Custom quests): with it off and no quests, nothing runs
    const bool ui = !nnsdk::ini::on("no_quest_loader_ui");
    if (quests.empty() && spawns.empty() && icons.empty() && !ui) return true;
    const int top = lua_gettop(L);
    if (luaL_loadbufferx(L, kScript, sizeof kScript - 1, "=quest_loader", "t") != LUA_OK) {
        message = lua_tostring(L, -1);
        lua_settop(L, top);
        return false;
    }
    push_files(L, quests);
    push_files(L, spawns);
    lua_pushstring(L, quest_language());
    lua_pushstring(L, framework.c_str());
    lua_pushcclosure(L, reread, 1);
    lua_pushstring(L, framework.c_str());
    lua_pushcclosure(L, export_dir, 1);
    lua_pushboolean(L, ui);
    push_files(L, icons);
    const bool ok = lua_pcall(L, 7, 1, 0) == LUA_OK;
    if (const char *text = lua_tostring(L, -1)) message = text;
    lua_settop(L, top);
    return ok;
}

}  // namespace mod_lua
