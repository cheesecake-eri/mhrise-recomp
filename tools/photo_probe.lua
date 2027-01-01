-- Photo probe: which of MH Rise's own methods run when a photo is taken with the camera and when the in-game album
-- shows it, so the port can put the picture where the album reads it (the PNG in capturas is right; the album's is
-- black). Needs Settings → Debug → Object Explorer on (it gives the type search) and the Lua runtime.
--
-- Install: copy this file into the game's reframework/autorun folder (Download/Games/MH Rise port/reframework/autorun),
-- start the game, take one photo, open the album and look at it, then save a bug report. The log gets "[photo]" lines:
-- first the album save service, photo camera, render target operator and screenshot types, with their methods; then each hooked
-- method's first calls (time, arguments) and a count every 10 s. Remove the file afterwards.

local KEYWORDS = { "albumsave", "photocamera", "phototexture", "rendertargetoperator", "rendertargettextureresource", "capturetotexture", "screenshot", "via.gui.capture" }
-- Methods worth watching: the ones that make, copy, save, load or show a picture
local VERBS = { "save", "load", "capture", "copy", "read", "write", "create", "make", "texture", "image", "thumb",
                "encode", "decode", "shot", "take", "request", "setup", "open", "show", "apply", "update", "buffer",
                "pixel", "jpeg", "jpg", "png", "render", "draw" }
local MAX_HOOKS, FIRST_CALLS = 400, 6

local function say(text) log.info("[photo] " .. text) end

-- The port gives the type search (__explorer_search) after the autorun scripts have loaded, so the probe starts at
-- the first frame, not when this file is loaded
local counts, hooks = {}, 0
local start = os.clock()

local function probe()
if not __explorer_search then
    say("Object Explorer is off (Settings → Debug → Object Explorer): no type search, nothing probed")
    return
end

local types, seen = {}, {}
for _, word in ipairs(KEYWORDS) do
    for _, name in ipairs(__explorer_search(word, 200) or {}) do
        if not seen[name] then
            seen[name] = true
            types[#types + 1] = name
        end
    end
end
table.sort(types)
say(#types .. " types found")

local function wanted(method_name)
    local lower = method_name:lower()
    for _, v in ipairs(VERBS) do
        if lower:find(v, 1, true) then return true end
    end
    return false
end

local function signature(m)
    local params = {}
    local ok, list = pcall(m.get_param_types, m)
    if ok and list then
        for i, p in ipairs(list) do params[i] = p and p:get_full_name() or "?" end
    end
    local ret = m:get_return_type()
    return string.format("%s(%s) : %s", m:get_name(), table.concat(params, ", "), ret and ret:get_full_name() or "void")
end

-- A managed array of bytes: its length and how many of a sample of its bytes aren't 0 (an all-black or empty photo
-- reads as 0 of N)
local function bytes_summary(obj)
    local okn, n = pcall(function() return obj:get_size() end)
    if not okn or type(n) ~= "number" then return nil end
    local step, lit, looked = math.max(1, n // 4096), 0, 0
    for i = 0, n - 1, step do
        local ok, b = pcall(function() return obj:get_element(i) end)
        if ok then
            looked = looked + 1
            local v = type(b) == "number" and b or (pcall(function() return b:get_field("mValue") end) and 1 or 0)
            if v ~= 0 then lit = lit + 1 end
        end
    end
    return string.format("array of %d, %d of %d sampled bytes not 0", n, lit, looked)
end

local function show(v)
    if v == nil then return "nil" end
    local kind = type(v)
    if kind == "number" then
        local n = math.tointeger(v) or 0
        -- A pointer (a hook's arguments come as addresses): the object, if it is one
        if n > 0x1000000000 then
            local ok, obj = pcall(sdk.to_managed_object, n)
            if ok and obj then v, kind = obj, "userdata" end
        end
        if kind == "number" then return string.format("0x%X", n) end
    end
    if kind == "userdata" then
        local obj = v
        pcall(function() obj = sdk.to_managed_object(v) or v end)
        local oka, a = pcall(function() return obj:get_address() end)
        local okt, td = pcall(function() return obj:get_type_definition() end)
        local name = okt and td and td:get_full_name() or "?"
        local extra = ""
        if name:find("%[%]$") then extra = " (" .. (bytes_summary(obj) or "?") .. ")" end
        return (oka and string.format("%s@0x%X", name, a) or name) .. extra
    end
    return tostring(v)
end

for _, name in ipairs(types) do
    local td = sdk.find_type_definition(name)
    if td then
        local ok, methods = pcall(td.get_methods, td)
        methods = ok and methods or {}
        say(string.format("type %s: %d methods", name, #methods))
        for _, m in ipairs(methods) do
            local okn, mname = pcall(m.get_name, m)
            if okn then
                local oks, sig = pcall(signature, m)
                say("  " .. (oks and sig or mname))
                if hooks < MAX_HOOKS and wanted(mname) then
                    local key = name .. "." .. mname
                    local params = 0
                    pcall(function() params = m:get_num_params() end)
                    local okh = pcall(sdk.hook, m, function(args)
                        local n = (counts[key] or 0) + 1
                        counts[key] = n
                        if n <= FIRST_CALLS then
                            local parts = {}
                            for i = 2, math.min(params + 2, 6) do parts[#parts + 1] = show(args[i]) end
                            say(string.format("%.2f s  %s  #%d  this %s  args %s", os.clock() - start, key, n,
                                              show(args[2]), table.concat(parts, ", ", 2)))
                        end
                    end, function(ret) return ret end)
                    if okh then hooks = hooks + 1 end
                end
            end
        end
    end
end
say(hooks .. " methods hooked")
end

local probed = false
local last = os.clock()
re.on_frame(function()
    if not probed then
        probed = true
        local ok, err = pcall(probe)
        if not ok then say("probe failed: " .. tostring(err)) end
        start = os.clock()
    end
    local now = os.clock()
    if now - last < 10 then return end
    last = now
    local lines = {}
    for key, n in pairs(counts) do lines[#lines + 1] = key .. " " .. n end
    if #lines > 0 then
        table.sort(lines)
        say("calls so far: " .. table.concat(lines, "; "))
    end
end)
