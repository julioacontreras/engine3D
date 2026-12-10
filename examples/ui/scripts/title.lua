-- Title screen: the camera drifts slowly over the valley where the fox rests, with the game's
-- title and its menu on the left. Mouse, keyboard (arrows, Enter) and gamepad (d-pad, A) all
-- drive the menu. "Nueva partida" fades to black and loads the game scene with the settings.
-- Properties: version (shown bottom right), view_yaw (where the camera looks, degrees),
-- drift (how much the camera sways).

local theme = require("theme")

local function smooth(a, b, t)
  local x = math.clamp((t - a) / (b - a), 0, 1)
  return x * x * (3 - 2 * x)
end

function on_start(self)
  theme.apply()
  self.settings = theme.settings_from(scene.data().settings)
  theme.apply_settings(self.settings)
  input.set_mouse_captured(false)
  self.t = 0
  self.screen = "main"     -- main | options | credits | starting
  self.start_t = nil
  self.fox = scene.find("title_fox")
  local p = self.fox:position()
  self.fox_ground = vec3(p.x, (terrain.height(p.x, p.z) or 0) + 0.02, p.z)
  self.fox:set_position(self.fox_ground)
  self.fox:set_anim_param("speed", 0)
end

local function place_camera(self)
  -- A slow sway around the fox, which sits on the right third of the picture.
  local yaw = (self.view_yaw or 160) + math.sin(self.t * 0.045) * 9 * self.drift
  local target = self.fox_ground + vec3.up * 0.45
  local back = vec3.direction(yaw, 0) * -1
  local side = vec3.direction(yaw + 90, 0)
  local pos = target + back * 4.2 + side * 1.4 + vec3.up * (0.75 + math.sin(self.t * 0.07) * 0.08)
  local ground = terrain.height(pos.x, pos.z)
  if ground and pos.y < ground + 0.4 then pos = vec3(pos.x, ground + 0.4, pos.z) end
  self.entity:set_position(pos)
  local look_yaw, look_pitch = vec3.yaw_pitch((target + side * 1.15) - pos)
  self.entity:set_rotation(vec3(look_pitch + 4, look_yaw, 0))
end

local function main_menu(self, a)
  local menu_alpha = smooth(1.6, 2.8, self.t)
  -- Title, subtitle and an ornament under them.
  ui.text{ text = "ECOS DEL VALLE", font = theme.font_title, size = 86, anchor = "left", x = 92, y = -150,
           color = "#f7f0e1", outline = 1.2, alpha = a }
  ui.text{ text = "LA SENDA DE LOS CRISTALES", font = theme.font_title, size = 22, anchor = "left", x = 98, y = -84,
           color = "#e9c98a", alpha = a }
  ui.panel{ anchor = "left", x = 98, y = -60, w = 380, h = 2, fill = "#e9c98a", fill2 = "#e9c98a00",
            border_width = 0, radius = 1, block = false, alpha = a * 0.8 }

  ui.group({ id = "menu", anchor = "left", x = 112, y = 70, w = 340, h = 220, layout = "vertical", spacing = 2,
             menu = true, alpha = menu_alpha }, function()
    local style = { style = "text", font = theme.font_title, text_size = 27, h = 50 }
    local function entry(text, extra)
      local t = { text = text }
      for k, v in pairs(style) do t[k] = v end
      for k, v in pairs(extra or {}) do t[k] = v end
      return ui.button(t)
    end
    if entry("Nueva partida") then
      self.screen = "starting"
      self.start_t = self.t
    end
    entry("Cargar partida", { disabled = true })
    if entry("Opciones") then self.screen = "options" end
    if entry("Créditos") then self.screen = "credits" end
    if entry("Salir") then game.quit() end
  end)

  if self.settings.hints then
    ui.text{ text = "↑ ↓  elegir      Enter  aceptar      Esc  volver", anchor = "bottom_left", x = 112, y = -26,
             size = 14, color = "#d9d2c2", alpha = menu_alpha * 0.75 }
  end
end

local function credits(self)
  local back = false
  ui.group({ anchor = "center", w = 520, h = 300, background = true, padding = 28, layout = "vertical", spacing = 6,
             menu = true, modal = true, title = "Créditos", title_size = 32, shadow = 22 }, function()
    ui.text{ text = "Un ejemplo de la interfaz de juego del motor:", color = "#b9ae98", size = 16 }
    ui.text{ text = "paneles, barras, botones, sliders y menús en Lua.", color = "#b9ae98", size = 16 }
    ui.text{ text = "", h = 6 }
    ui.text{ text = "Zorro: modelo de muestra glTF (CC BY 4.0)", size = 16 }
    ui.text{ text = "Fuente de títulos: Cinzel (SIL Open Font License)", size = 16 }
    ui.text{ text = "", h = 10 }
    if ui.button{ text = "Volver", w = 200, anchor = "top", font = theme.font_title, text_size = 20 } then back = true end
  end)
  if input.key_pressed("escape") or input.gamepad_pressed("east") then back = true end
  return back
end

function on_update(self, dt)
  self.t = self.t + dt
  place_camera(self)

  -- A soft darkening toward the bottom, for the text.
  local w, h = ui.size()
  ui.panel{ x = 0, y = h * 0.45, w = w, h = h * 0.55, fill = "#00000000", fill2 = "#000000a0", border_width = 0,
            radius = 0, block = false }

  local a = smooth(0.4, 2.0, self.t)
  if self.screen == "main" then
    main_menu(self, a)
  elseif self.screen == "options" then
    main_menu(self, a * 0.35)
    if theme.options(self.settings) then self.screen = "main" end
  elseif self.screen == "credits" then
    main_menu(self, a * 0.35)
    if credits(self) then self.screen = "main" end
  elseif self.screen == "starting" then
    local f = smooth(0, 0.9, self.t - self.start_t)
    main_menu(self, a * (1 - f))
    theme.cover("#000000", f)
    if f >= 1 and not self.loading then
      self.loading = true
      local data = { settings = {} }
      for k, v in pairs(self.settings) do data.settings[k] = v end
      scene.load("scenes/game.json", data)
    end
    if self.loading then
      ui.text{ text = "Cargando el valle…", font = theme.font_title, size = 26, anchor = "bottom_right", x = -60,
               y = -78, color = "#e9c98a" }
      ui.bar{ anchor = "bottom_right", x = -60, y = -52, w = 300, h = 8, value = scene.load_progress(),
              color = "#e9c98a", radius = 4 }
    end
  end

  ui.text{ text = "Versión " .. self.version, anchor = "bottom_right", x = -24, y = -16, size = 14,
           color = "#e6dfd0", alpha = a * 0.7 }

  -- Fade in from black at the start.
  theme.cover("#000000", 1 - smooth(0, 1.6, self.t))
end
