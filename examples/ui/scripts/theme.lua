-- The example's look and what the title screen and the game share: the UI theme, number
-- formatting, the player's settings (they travel between scenes in scene.load's data) and
-- the options panel both menus open.

local M = {}

M.font_title = "title"  -- main.json ui.fonts

function M.apply()
  ui.set_theme{
    text = "#f3ede0", text_dim = "#b9ae98", accent = "#f2c25a", focus = "#ffd479",
    panel = "#141a21e6", panel2 = "#07090ced", panel_border = "#8a6d3fd8",
    button = "#2a2620f0", button2 = "#121115f0", button_hover = "#54452cf5", button_border = "#7d6440e6",
    bar_back = "#050608cc", shadow = "#0000008c",
    radius = 10, border = 1.5, text_size = 17, title_font = M.font_title,
  }
end

-- 226248 -> "226.248" (Spanish thousands separator).
function M.thousands(n)
  local s = tostring(math.floor(n + 0.5))
  local sign = ""
  if s:sub(1, 1) == "-" then sign, s = "-", s:sub(2) end
  local out = s:reverse():gsub("(%d%d%d)", "%1."):reverse()
  if out:sub(1, 1) == "." then out = out:sub(2) end
  return sign .. out
end

function M.percent(v) return math.floor(v * 100 + 0.5) .. " %" end

M.defaults = { master = 1.0, music = 0.8, sfx = 1.0, sensitivity = 1.0, brightness = 0.0, invert_y = false, hints = true }

-- Settings from a scene's data (missing keys keep the defaults).
function M.settings_from(data)
  local s = {}
  for k, v in pairs(M.defaults) do s[k] = v end
  if type(data) == "table" then
    for k, v in pairs(data) do if M.defaults[k] ~= nil then s[k] = v end end
  end
  return s
end

function M.apply_settings(s)
  if audio.available() then
    audio.set_bus_volume("master", s.master)
    audio.set_bus_volume("music", s.music)
    audio.set_bus_volume("sfx", s.sfx)
  end
  exposure.set_offset(s.brightness)
end

-- The options panel (modal, keyboard and gamepad friendly). Changes apply at once.
-- Returns true when the player leaves it ("Volver", or Escape / the gamepad's east button).
function M.options(s, alpha)
  local back = false
  ui.group({ anchor = "center", w = 560, h = 470, background = true, padding = 26, layout = "vertical",
             spacing = 8, menu = true, modal = true, title = "Opciones", title_size = 32, shadow = 22,
             alpha = alpha or 1 }, function()
    local changed
    s.master, changed = ui.slider{ label = "Volumen general", value = s.master, min = 0, max = 1, step = 0.05,
                                   display = M.percent(s.master) }
    if changed then M.apply_settings(s) end
    s.music, changed = ui.slider{ label = "Música", value = s.music, min = 0, max = 1, step = 0.05,
                                  display = M.percent(s.music) }
    if changed then M.apply_settings(s) end
    s.sfx, changed = ui.slider{ label = "Efectos", value = s.sfx, min = 0, max = 1, step = 0.05,
                                display = M.percent(s.sfx) }
    if changed then M.apply_settings(s) end
    s.brightness, changed = ui.slider{ label = "Brillo", value = s.brightness, min = -1.5, max = 1.5, step = 0.1,
                                       display = string.format("%+.1f", s.brightness) }
    if changed then M.apply_settings(s) end
    s.sensitivity = ui.slider{ label = "Sensibilidad", value = s.sensitivity, min = 0.2, max = 3, step = 0.1,
                               display = string.format("%.1fx", s.sensitivity) }
    s.invert_y = ui.toggle{ label = "Invertir eje vertical", value = s.invert_y }
    s.hints = ui.toggle{ label = "Mostrar ayudas en pantalla", value = s.hints }
    ui.text{ text = "", h = 8 }
    if ui.button{ text = "Volver", w = 220, h = 46, anchor = "top", font = M.font_title, text_size = 20 } then
      back = true
    end
  end)
  if input.key_pressed("escape") or input.gamepad_pressed("east") then back = true end
  return back
end

-- A full-screen colour wash (fades, loading screens).
function M.cover(color, alpha)
  if alpha <= 0.001 then return end
  local w, h = ui.size()
  ui.panel{ x = 0, y = 0, w = w, h = h, fill = color, border_width = 0, radius = 0, alpha = alpha, block = alpha > 0.5 }
end

return M
