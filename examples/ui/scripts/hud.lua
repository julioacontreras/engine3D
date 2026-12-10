-- The in-game HUD and the game's small RPG layer, all drawn with ui.* every frame:
--   top left     portrait, level, life / mana / energy bars, experience, currencies
--   top right    minimap (north up: crystals and the fox), side buttons, quest tracker
--   bottom       chat with tabs, skill bar (keys 1-8, R for the ultimate) with cooldowns,
--                the menu grid (character, backpack, shop, dungeon, quests, friends)
--   windows      character and backpack sheets, a pause menu (Esc) and the options
-- Running spends energy, skills spend mana and give experience, crystals around the start
-- give gems and experience, long falls hurt (K hurts too, to try the bars).
-- Properties: name, class, level.

local theme = require("theme")
local fmt = theme.thousands

local SKILLS = {
  { key = "1", name = "Corte",          icon = "assets/ui/skills/sword.png",     mana = 0,  cd = 1.2 },
  { key = "2", name = "Flecha",         icon = "assets/ui/skills/bow.png",       mana = 6,  cd = 2.5 },
  { key = "3", name = "Bola de fuego",  icon = "assets/ui/skills/fire.png",      mana = 28, cd = 6 },
  { key = "4", name = "Escarcha",       icon = "assets/ui/skills/ice.png",       mana = 30, cd = 8 },
  { key = "5", name = "Égida",          icon = "assets/ui/skills/shield.png",    mana = 22, cd = 12 },
  { key = "6", name = "Rayo",           icon = "assets/ui/skills/lightning.png", mana = 40, cd = 10 },
  { key = "7", name = "Curación",       icon = "assets/ui/skills/heal.png",      mana = 35, cd = 15 },
  { key = "8", name = "Impulso",        icon = "assets/ui/skills/dash.png",      mana = 10, cd = 9 },
}

local MENU = {
  { id = "character", text = "PERSONAJE", icon = "assets/ui/menu/character.png" },
  { id = "backpack",  text = "MOCHILA",   icon = "assets/ui/menu/backpack.png" },
  { id = "shop",      text = "TIENDA",    icon = "assets/ui/menu/shop.png" },
  { id = "dungeon",   text = "MAZMORRA",  icon = "assets/ui/menu/dungeon.png" },
  { id = "quests",    text = "MISIONES",  icon = "assets/ui/menu/quests.png" },
  { id = "friends",   text = "AMIGOS",    icon = "assets/ui/menu/friends.png" },
}

local NPC_LINES = {
  { "all",   "Aria",  "#7fd1ff", "¿Alguien para la Caverna de Cristal?" },
  { "guild", "Brom",  "#ffb36b", "Esta noche hay reunión del gremio." },
  { "party", "Luna",  "#d9a3ff", "¡Voy para allá!" },
  { "all",   "Tomás", "#9be38f", "Vendo arco largo, buen precio." },
  { "guild", "Brom",  "#ffb36b", "Quien necesite pociones, que me avise." },
  { "all",   "Aria",  "#7fd1ff", "El valle está precioso hoy." },
  { "party", "Luna",  "#d9a3ff", "Te espero junto al viejo roble." },
}

local function xp_for(level) return 50000 + level * 1200 end

local function push_chat(self, channel, name, color, text)
  table.insert(self.chat, { channel = channel, name = name, color = color, text = text })
  if #self.chat > 40 then table.remove(self.chat, 1) end
end

local function toast(self, text, color)
  table.insert(self.toasts, { text = text, color = color or "#f2c25a", t = 0 })
  if #self.toasts > 3 then table.remove(self.toasts, 1) end
end

local function system(self, text) push_chat(self, "all", "Sistema", "#f2c25a", text) end

local function gain_xp(self, amount)
  self.xp = self.xp + amount
  while self.xp >= xp_for(self.level) do
    self.xp = self.xp - xp_for(self.level)
    self.level = self.level + 1
    self.max_hp = self.max_hp + 64
    self.max_mp = self.max_mp + 30
    self.hp, self.mp = self.max_hp, self.max_mp
    toast(self, "¡Nivel " .. self.level .. "!")
    system(self, "Has alcanzado el nivel " .. self.level .. ".")
    effects.spawn("builtin:magic_impact", self.fox, { loop = false, scale = 1.6, tint = { 1, 0.85, 0.4 } })
  end
end

local function hurt(self, amount)
  if self.shield_t > 0 then amount = amount * 0.4 end
  self.hp = math.max(0, self.hp - amount)
  self.hurt_flash = 1
  if self.hp <= 0 then
    self.hp = self.max_hp * 0.5
    toast(self, "Te has desmayado… y despiertas de nuevo", "#ff8a7a")
  end
end

local function spawn_crystals(self)
  self.crystals_left = {}
  local p = self.fox:world_position()
  random.seed(11)
  for i = 1, 6 do
    local a = (i / 6) * 360 + random.range(-20, 20)
    local d = random.range(10, 28)
    local x, z = p.x + math.sin(math.rad(a)) * d, p.z + math.cos(math.rad(a)) * d
    local y = (terrain.height(x, z) or p.y) + 0.6
    local fx = effects.spawn("builtin:magic_orb", vec3(x, y, z), { tint = { 0.45, 0.85, 1.0 }, scale = 0.6, loop = true })
    table.insert(self.crystals_left, { pos = vec3(x, y, z), fx = fx })
  end
end

function on_start(self)
  theme.apply()
  self.settings = theme.settings_from(scene.data().settings)
  theme.apply_settings(self.settings)
  self.fox = scene.find("fox")
  self.max_hp, self.max_mp, self.max_energy = 2856, 1240, 100
  self.hp, self.mp, self.energy = self.max_hp, self.max_mp, self.max_energy
  self.xp = 68420
  self.gems, self.gold = 2500, 226248
  self.cooldowns = {}
  for i = 1, #SKILLS do self.cooldowns[i] = 0 end
  self.ult = 0.35          -- ultimate charge 0..1
  self.shield_t, self.dash_t = 0, 0
  self.auto = false
  self.window = nil        -- nil | "pause" | "options" | a MENU id
  self.blocking = false
  self.chat, self.chat_tab, self.chat_t, self.chat_i = {}, "all", 0, 1
  self.toasts = {}
  self.hurt_flash = 0
  self.map_zoom = 1
  self.quest_done = 0
  self.t = 0
  system(self, "Bienvenida al valle, " .. self.name .. ".")
  push_chat(self, "all", "Aria", "#7fd1ff", "¡Hola! ¿Recién llegada?")
  spawn_crystals(self)
end

local function use_skill(self, i)
  local s = SKILLS[i]
  if self.cooldowns[i] > 0 then return end
  if self.mp < s.mana then
    toast(self, "No tienes maná suficiente", "#8fb8ff")
    return
  end
  self.mp = self.mp - s.mana
  self.cooldowns[i] = s.cd
  self.ult = math.min(1, self.ult + 0.08)
  gain_xp(self, 140 + s.mana * 4)
  local front = self.fox:world_position() + vec3.direction(self.fox:rotation().y, 0) * 1.4 + vec3.up * 0.4
  if i == 1 or i == 2 then
    effects.spawn("builtin:sparks", front, { loop = false, scale = 0.7 })
  elseif i == 3 then
    effects.spawn("builtin:magic_impact", front, { loop = false, tint = { 1, 0.45, 0.15 } })
  elseif i == 4 then
    effects.spawn("builtin:magic_impact", front, { loop = false, tint = { 0.5, 0.9, 1 } })
  elseif i == 5 then
    self.shield_t = 6
    effects.spawn("builtin:magic_orb", self.fox, { loop = false, tint = { 1, 0.8, 0.3 }, offset = vec3(0, 0.4, 0) })
  elseif i == 6 then
    effects.spawn("builtin:magic_impact", front, { loop = false, tint = { 0.75, 0.45, 1 }, scale = 1.3 })
  elseif i == 7 then
    self.hp = math.min(self.max_hp, self.hp + self.max_hp * 0.35)
    effects.spawn("builtin:sparks", self.fox, { loop = false, tint = { 0.4, 1, 0.5 } })
  elseif i == 8 then
    self.energy = self.max_energy
    self.dash_t = 3
  end
end

local function use_ultimate(self)
  if self.ult < 1 then
    toast(self, "La definitiva aún no está lista", "#ffb36b")
    return
  end
  self.ult = 0
  gain_xp(self, 2500)
  effects.spawn("builtin:magic_impact", self.fox:world_position() + vec3.up * 0.3,
                { loop = false, scale = 3, tint = { 1, 0.55, 0.2 }, intensity = 2 })
  toast(self, "¡Llama del alba!", "#ff9a4a")
end

local function update_game(self, dt)
  local player = self.fox:script()
  if player then
    player.demo = self.auto
    if player.running and player.speed > 2 then
      self.energy = math.max(0, self.energy - (self.dash_t > 0 and 0 or 14) * dt)
    else
      self.energy = math.min(self.max_energy, self.energy + 11 * dt)
    end
    if player.landing then
      if player.landing > 2.5 then hurt(self, (player.landing - 2.5) * 260) end
      player.landing = nil
    end
  end
  self.mp = math.min(self.max_mp, self.mp + 9 * dt)
  self.hp = math.min(self.max_hp, self.hp + 6 * dt)
  for i = 1, #SKILLS do self.cooldowns[i] = math.max(0, self.cooldowns[i] - dt) end
  self.shield_t = math.max(0, self.shield_t - dt)
  self.dash_t = math.max(0, self.dash_t - dt)
  self.ult = math.min(1, self.ult + dt * 0.01)
  self.hurt_flash = math.max(0, self.hurt_flash - dt * 2.5)

  if not self.blocking then
    for i = 1, #SKILLS do
      if input.key_pressed(SKILLS[i].key) then use_skill(self, i) end
    end
    if input.key_pressed("r") then use_ultimate(self) end
    if input.key_pressed("k") then hurt(self, 420) end
  end

  -- Crystals: walk into them.
  local p = self.fox:world_position()
  for i = #self.crystals_left, 1, -1 do
    local c = self.crystals_left[i]
    if (c.pos - p):length() < 1.6 then
      if c.fx:valid() then scene.destroy(c.fx) end
      effects.spawn("builtin:sparks", c.pos, { loop = false, tint = { 0.5, 0.9, 1 } })
      table.remove(self.crystals_left, i)
      self.gems = self.gems + 25
      self.quest_done = self.quest_done + 1
      gain_xp(self, 900)
      toast(self, "+25 cristales", "#7fd1ff")
      if #self.crystals_left == 0 then
        system(self, "Misión completada: Ecos de cristal.")
        self.gold = self.gold + 1500
      end
    end
  end

  -- Chat from other players now and then.
  self.chat_t = self.chat_t + dt
  if self.chat_t > 9 then
    self.chat_t = 0
    local l = NPC_LINES[self.chat_i]
    push_chat(self, l[1], l[2], l[3], l[4])
    self.chat_i = self.chat_i % #NPC_LINES + 1
  end
end

-- ---- HUD pieces ------------------------------------------------------------------------------

local function profile(self)
  ui.group({ id = "profile", x = 16, y = 16, w = 372, h = 132, background = true, padding = 12, shadow = 10 }, function()
    ui.image{ src = "assets/ui/portrait.png", x = 0, y = 0, size = 92, radius = 12, border = "#c9a25e", border_width = 2 }
    -- Level badge on the portrait's corner.
    ui.circle{ x = 66, y = 70, size = 34, fill = "#1a1410", border = "#f2c25a", border_width = 2 }
    ui.text{ text = tostring(self.level), x = 83, y = 87, anchor = "top_left", align = "center", valign = "middle",
             size = 16, font = "bold", color = "#ffe7b0" }
    ui.text{ text = self.name, x = 106, y = 0, size = 20, font = "bold" }
    ui.text{ text = self.class, x = 106 + 8 + #self.name * 11, y = 4, size = 14, color = "#b9ae98" }
    if self.shield_t > 0 then
      ui.text{ text = "Égida " .. math.ceil(self.shield_t) .. " s", x = 348, y = 4, anchor = "top_left", align = "right",
               size = 13, color = "#f2c25a" }
    end
    local bars = {
      { icon = "assets/ui/hud/heart.png",  v = self.hp / self.max_hp, c = "#e5484d", c2 = "#8c1d22",
        label = fmt(self.hp) .. " / " .. fmt(self.max_hp) },
      { icon = "assets/ui/hud/mana.png",   v = self.mp / self.max_mp, c = "#4f8ff7", c2 = "#1c3f8f",
        label = fmt(self.mp) .. " / " .. fmt(self.max_mp) },
      { icon = "assets/ui/hud/energy.png", v = self.energy / self.max_energy, c = "#b6e35a", c2 = "#4d7d1a",
        label = "Energía " .. math.floor(self.energy) .. " %" },
    }
    for i, b in ipairs(bars) do
      local y = 28 + (i - 1) * 22
      ui.image{ src = b.icon, x = 104, y = y, size = 18 }
      ui.bar{ id = "bar" .. i, x = 128, y = y + 1, w = 220, h = 16, value = b.v, color = b.c, color2 = b.c2,
              label = b.label, label_size = 11.5, segments = i == 1 and 10 or 0 }
    end
    -- Experience: a thin gold bar along the bottom.
    ui.bar{ id = "xp", x = 104, y = 96, w = 244, h = 10, value = self.xp / xp_for(self.level), color = "#f2c25a",
            color2 = "#9c6a1c", radius = 5 }
    ui.text{ text = fmt(self.xp) .. " / " .. fmt(xp_for(self.level)) .. "  EXP", x = 0, y = 94, size = 11,
             color = "#e9d3a0" }
  end)
  -- Currencies under the panel.
  ui.group({ id = "money", x = 16, y = 156, w = 230, h = 64, background = true, padding = 8, layout = "vertical",
             spacing = 2, radius = 8 }, function()
    ui.image{ src = "assets/ui/hud/crystal.png", x = 0, y = 0, size = 22 }
    ui.text{ text = fmt(self.gems), x = 30, y = 1, size = 17, font = "bold", color = "#bfe6ff" }
    ui.image{ src = "assets/ui/hud/coin.png", x = 0, y = 25, size = 22 }
    ui.text{ text = fmt(self.gold), x = 30, y = 26, size = 17, font = "bold", color = "#ffe08a" }
  end)
end

local function minimap(self)
  local d = 150
  local mx, my = -16 - 18, 16
  ui.group({ id = "minimap", anchor = "top_right", x = mx, y = my, w = d, h = d }, function()
    ui.circle{ x = -6, y = -6, size = d + 12, fill = "#0b0d10e8", border = "#8a6d3f", border_width = 2 }
    ui.image{ src = "assets/ui/minimap.png", x = 0, y = 0, size = d, circle = true, border = "#c9a25e", border_width = 2.5 }
    -- Crystals relative to the fox, north up, clamped to the edge.
    local p = self.fox:world_position()
    local range = 40 / self.map_zoom
    for _, c in ipairs(self.crystals_left) do
      local dx, dz = (c.pos.x - p.x) / range, (c.pos.z - p.z) / range
      local len = math.sqrt(dx * dx + dz * dz)
      if len > 0.88 then dx, dz = dx / len * 0.88, dz / len * 0.88 end
      ui.circle{ x = d / 2 + dx * d / 2 - 5, y = d / 2 + dz * d / 2 - 5, size = 10, fill = "#7fd1ff",
                 border = "#ffffff", border_width = 1.2 }
    end
    -- The fox, with its heading.
    local h = vec3.direction(self.fox:rotation().y, 0)
    ui.circle{ x = d / 2 + h.x * 9 - 3, y = d / 2 + h.z * 9 - 3, size = 6, fill = "#ffffff" }
    ui.circle{ x = d / 2 - 7, y = d / 2 - 7, size = 14, fill = "#f2c25a", border = "#1a1410", border_width = 2 }
    ui.text{ text = "N", x = d / 2, y = -2, anchor = "top_left", align = "center", valign = "middle", size = 15,
             font = "bold", color = "#ffe7b0", outline = 1 }
    if ui.button{ id = "zoom_in", text = "+", x = d - 26, y = d - 30, w = 30, h = 30, circle = true, text_size = 20 } then
      self.map_zoom = math.min(3, self.map_zoom * 1.5)
    end
    if ui.button{ id = "zoom_out", text = "–", x = d - 58, y = d - 12, w = 26, h = 26, circle = true, text_size = 18 } then
      self.map_zoom = math.max(0.5, self.map_zoom / 1.5)
    end
  end)
  -- Side buttons under the minimap.
  ui.group({ id = "side", anchor = "top_right", x = -16, y = 16 + d + 22, w = 48, h = 172, layout = "vertical",
             spacing = 10 }, function()
    if ui.button{ id = "settings", style = "icon", icon = "assets/ui/side/settings.png", w = 48, h = 48 } then
      self.window = "pause"
    end
    if ui.button{ id = "mail", style = "icon", icon = "assets/ui/side/mail.png", w = 48, h = 48 } then
      toast(self, "No tienes correo nuevo", "#e6dfd0")
    end
    if ui.button{ id = "map", style = "icon", icon = "assets/ui/side/map.png", w = 48, h = 48 } then
      self.map_zoom = self.map_zoom > 1 and 0.5 or 2
    end
  end)
  -- Quest tracker.
  local total = 6
  ui.group({ id = "quest", anchor = "top_right", x = -80, y = 16 + d + 26, w = 250, h = 70, background = true,
             padding = 10, fill = "#0c0f13b0", border = "#8a6d3f80", radius = 8 }, function()
    ui.text{ text = "Ecos de cristal", x = 0, y = 0, size = 15, font = "bold", color = "#f2c25a" }
    local done = self.quest_done >= total
    ui.text{ text = done and "¡Completada! Vuelve al roble." or
                     ("Recoge cristales del valle  " .. self.quest_done .. "/" .. total),
             x = 0, y = 22, size = 13, color = done and "#9be38f" or "#e6dfd0" }
    ui.bar{ id = "quest_bar", x = 0, y = 42, w = 230, h = 6, value = self.quest_done / total, color = "#7fd1ff",
            radius = 3 }
  end)
end

local function chat(self)
  ui.group({ id = "chat", anchor = "bottom_left", x = 16, y = -16, w = 380, h = 190, background = true, padding = 10,
             fill = "#0c0f13d0", fill2 = "#06080ae0" }, function()
    local tabs = { { "all", "TODOS" }, { "guild", "GREMIO" }, { "party", "GRUPO" } }
    for i, t in ipairs(tabs) do
      if ui.button{ id = "tab_" .. t[1], text = t[2], style = "tab", x = (i - 1) * 92, y = 0, w = 88, h = 26,
                    selected = self.chat_tab == t[1] } then
        self.chat_tab = t[1]
      end
    end
    ui.panel{ x = 0, y = 30, w = 360, h = 1, fill = "#8a6d3f80", border_width = 0, radius = 0, block = false }
    -- The last lines of the tab (TODOS shows everything).
    local lines = {}
    for i = #self.chat, 1, -1 do
      local m = self.chat[i]
      if self.chat_tab == "all" or m.channel == self.chat_tab then table.insert(lines, 1, m) end
      if #lines == 5 then break end
    end
    for i, m in ipairs(lines) do
      local tag = m.channel == "guild" and "{#ffb36b}[G] " or m.channel == "party" and "{#d9a3ff}[P] " or ""
      ui.text{ text = tag .. "{" .. m.color .. "}" .. m.name .. ":{} " .. m.text, x = 2, y = 36 + (i - 1) * 20,
               size = 13.5 }
    end
    ui.panel{ x = 0, y = 140, w = 360, h = 30, fill = "#00000080", border = "#8a6d3f60", radius = 6 }
    ui.text{ text = "Escribe un mensaje…", x = 10, y = 147, size = 13, color = "#8f877a" }
  end)
end

local function skill_bar(self)
  ui.group({ id = "skills", anchor = "bottom", y = -14, w = 700, h = 84, background = true, padding = 10,
             layout = "horizontal", spacing = 8, fill = "#0c0f13c8", fill2 = "#06080ae0", radius = 14, shadow = 10 }, function()
    local _, hovered
    if ui.button{ id = "auto", text = "AUTO", w = 60, h = 60, anchor = "left", circle = true, font = "bold",
                  text_size = 14, selected = self.auto, color = self.auto and "#2e5e8a" or nil } then
      self.auto = not self.auto
      toast(self, self.auto and "Paseo automático activado" or "Paseo automático desactivado", "#7fd1ff")
    end
    for i, s in ipairs(SKILLS) do
      local cd = self.cooldowns[i]
      local clicked
      clicked, hovered = ui.button{ id = "skill" .. i, icon = s.icon, w = 56, h = 56, anchor = "left", style = "icon",
                                    hotkey = s.key, cooldown = cd / s.cd, cooldown_text = cd > 0 and tostring(math.ceil(cd)) or "",
                                    disabled = self.mp < s.mana and cd <= 0, radius = 8 }
      if clicked and not self.blocking then use_skill(self, i) end
      if hovered then self.tooltip = { s = s, i = i } end
    end
    local ready = self.ult >= 1
    local pulse = ready and (0.5 + 0.5 * math.sin(self.t * 6)) or 0
    if ui.button{ id = "ult", icon = "assets/ui/skills/ultimate.png", w = 72, h = 72, anchor = "left", circle = true,
                  style = "icon", hotkey = "R", cooldown = 1 - self.ult, color = ready and "#7a3a12" or nil,
                  border = ready and "#ffd479" or nil } then
      use_ultimate(self)
    end
    if ready then
      ui.circle{ x = 700 - 20 - 72 - 4, y = (84 - 20 - 72) / 2 - 4, size = 80, fill = "#00000000",
                 border = "#ffb347", border_width = 2 + 2 * pulse, alpha = 0.5 + 0.5 * pulse }
    end
  end)
  -- Tooltip over the bar for the hovered skill.
  if self.tooltip then
    local s, i = self.tooltip.s, self.tooltip.i
    ui.group({ id = "tooltip", anchor = "bottom", x = -350 + 78 + (i - 1) * 64 + 28, y = -108, w = 210, h = 74,
               background = true, padding = 10, shadow = 8, block = false }, function()
      ui.text{ text = s.name, x = 0, y = 0, size = 16, font = "bold", color = "#f2c25a" }
      ui.text{ text = "Tecla " .. s.key, x = 190, y = 2, anchor = "top_left", align = "right", size = 12, color = "#b9ae98" }
      ui.text{ text = (s.mana > 0 and (s.mana .. " de maná") or "Sin coste") .. "   ·   " .. s.cd .. " s",
               x = 0, y = 26, size = 13, color = "#8fb8ff" }
    end)
  end
  self.tooltip = nil
end

local function menu_grid(self)
  ui.group({ id = "menu_grid", anchor = "bottom_right", x = -16, y = -16, w = 3 * 74 + 2 * 8 + 20, h = 2 * 74 + 8 + 20,
             background = true, padding = 10, layout = "grid", columns = 3, spacing = 8, fill = "#0c0f13c8",
             fill2 = "#06080ae0" }, function()
    for _, m in ipairs(MENU) do
      if ui.button{ id = m.id, style = "icon", icon = m.icon, caption = m.text, w = 74, h = 74, icon_size = 40,
                    radius = 10 } then
        self.window = m.id
      end
    end
  end)
end

local function toasts(self, dt)
  for i = #self.toasts, 1, -1 do
    local t = self.toasts[i]
    t.t = t.t + dt
    if t.t > 3 then table.remove(self.toasts, i) end
  end
  for i, t in ipairs(self.toasts) do
    local a = math.min(1, t.t * 5) * math.min(1, (3 - t.t) * 2)
    ui.text{ text = t.text, anchor = "top", y = 110 + (i - 1) * 34 - math.min(t.t, 0.2) * 20, size = 24, color = t.color,
             font = theme.font_title, outline = 1.2, alpha = a }
  end
end

-- ---- Windows ---------------------------------------------------------------------------------

local function window_frame(self, title, w, h, body)
  local close = false
  ui.group({ id = "win_" .. title, anchor = "center", w = w, h = h, background = true, padding = 22, modal = true,
             menu = true, title = title, title_size = 30, shadow = 24 }, function()
    body()
    if ui.button{ id = "close", text = "Cerrar", anchor = "bottom", y = 0, w = 180, h = 42, font = theme.font_title,
                  text_size = 18 } then
      close = true
    end
  end)
  if close or input.key_pressed("escape") or input.gamepad_pressed("east") then self.window = nil end
end

local function character_window(self)
  window_frame(self, "Personaje", 520, 420, function()
    ui.image{ src = "assets/ui/portrait.png", x = 0, y = 0, size = 120, radius = 14, border = "#c9a25e", border_width = 2 }
    ui.text{ text = self.name, x = 140, y = 4, size = 26, font = "bold" }
    ui.text{ text = self.class .. " · nivel " .. self.level, x = 140, y = 38, size = 16, color = "#b9ae98" }
    local rows = {
      { "Vida", fmt(self.hp) .. " / " .. fmt(self.max_hp) },
      { "Maná", fmt(self.mp) .. " / " .. fmt(self.max_mp) },
      { "Fuerza", tostring(80 + self.level * 3) },
      { "Agilidad", tostring(120 + self.level * 4) },
      { "Sabiduría", tostring(60 + self.level * 2) },
    }
    for i, r in ipairs(rows) do
      local y = 140 + (i - 1) * 30
      ui.panel{ x = 0, y = y, w = 476, h = 26, fill = i % 2 == 0 and "#ffffff08" or "#ffffff12", border_width = 0,
                radius = 4, block = false }
      ui.text{ text = r[1], x = 10, y = y + 4, size = 15, color = "#b9ae98" }
      ui.text{ text = r[2], x = 466, y = y + 4, anchor = "top_left", align = "right", size = 15, font = "bold" }
    end
  end)
end

local ITEMS = { "assets/ui/skills/sword.png", "assets/ui/skills/bow.png", "assets/ui/skills/shield.png",
                "assets/ui/hud/crystal.png", "assets/ui/hud/coin.png", "assets/ui/skills/heal.png",
                "assets/ui/menu/quests.png" }

local function backpack_window(self)
  window_frame(self, "Mochila", 520, 440, function()
    ui.group({ id = "slots", x = 6, y = 0, w = 470, h = 290, layout = "grid", columns = 6, spacing = 8 }, function()
      for i = 1, 18 do
        local icon = ITEMS[i]
        if ui.button{ id = "slot" .. i, style = "icon", icon = icon, w = 70, h = 70, radius = 8,
                      hotkey = icon and (i <= 3 and "" or tostring(i * 3)) or "", color = "#1b1915f0" } and icon then
          toast(self, "Objeto " .. i, "#e6dfd0")
        end
      end
    end)
    ui.text{ text = "Capacidad 7 / 18", x = 6, y = 302, size = 14, color = "#b9ae98" }
  end)
end

local function placeholder_window(self, title)
  window_frame(self, title, 460, 260, function()
    ui.text{ text = "Próximamente.", anchor = "top", y = 40, size = 20, color = "#b9ae98" }
  end)
end

local function pause_menu(self)
  local action = nil
  ui.group({ id = "pause", anchor = "center", w = 380, h = 380, background = true, padding = 28, layout = "vertical",
             spacing = 10, modal = true, menu = true, title = "Pausa", title_size = 34, shadow = 24 }, function()
    local function b(text) return ui.button{ text = text, h = 50, font = theme.font_title, text_size = 20 } end
    if b("Continuar") then action = "resume" end
    if b("Opciones") then action = "options" end
    if b("Volver al título") then action = "title" end
    if b("Salir del juego") then action = "quit" end
  end)
  if input.key_pressed("escape") or input.gamepad_pressed("east") then action = "resume" end
  if action == "resume" then self.window = nil
  elseif action == "options" then self.window = "options"
  elseif action == "title" then scene.load("scenes/title.json", { settings = self.settings })
  elseif action == "quit" then game.quit() end
end

function on_update(self, dt)
  self.t = self.t + dt
  -- Esc opens the pause menu when nothing else is open (windows close themselves on Esc).
  local opened_now = false
  if self.window == nil and (input.key_pressed("escape") or input.gamepad_pressed("start")) then
    self.window = "pause"
    opened_now = true
  end
  self.blocking = self.window ~= nil
  update_game(self, dt)

  -- A red edge when hurt.
  if self.hurt_flash > 0 then theme.cover("#a01010", self.hurt_flash * 0.25) end

  profile(self)
  minimap(self)
  chat(self)
  skill_bar(self)
  menu_grid(self)
  toasts(self, dt)
  if self.settings.hints and not self.blocking then
    ui.text{ text = "WASD mover · Shift correr · Espacio saltar · botón derecho girar cámara · 1-8 habilidades · R definitiva · K daño (prueba) · Esc pausa",
             anchor = "top", y = 14, size = 13, color = "#e6dfd0", alpha = 0.8 }
  end

  if self.window ~= nil then theme.cover("#000000", 0.35) end
  if self.window == "pause" then
    if not opened_now then pause_menu(self) end
  elseif self.window == "options" then
    if theme.options(self.settings) then self.window = "pause" end
  elseif self.window == "character" then character_window(self)
  elseif self.window == "backpack" then backpack_window(self)
  elseif self.window ~= nil then
    for _, m in ipairs(MENU) do
      if m.id == self.window then placeholder_window(self, m.text:sub(1, 1) .. m.text:sub(2):lower()) end
    end
  end
end
