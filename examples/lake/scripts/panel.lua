-- The control panel and HUD of "Embalse" (immediate-mode ui.*, drawn every frame). It only
-- reads and calls the director (activities, light, sliders). H hides or shows the panel.
local V = require("valley")

local ACTIVITIES = {
  { 1, "1  Motorboat", "motorboat" },
  { 2, "2  Kayak", "kayak" },
  { 3, "3  Spillway", "spillway" },
  { 4, "4  Paper boats", "race" },
  { 5, "5  Storm refill", "storm" },
  { 6, "6  Free camera", "free" },
  { 7, "7  Overview", "overview" },
}

local function hm3(v) return string.format("%.2f hm3", v / 1.0e6) end

function on_start(self)
  self.visible = true
  self.dir = scene.find("director"):script()
  self.race = scene.find("race"):script()
  self.sky = scene.find("sky_control"):script()
end

local function row(opts, fn) ui.group(opts, fn) end

function on_update(self, dt)
  local d = self.dir
  if input.key_pressed("h") then self.visible = not self.visible end

  -- race board (top right)
  local r = self.race
  if r.running then
    ui.group({ anchor = "top_right", x = -16, y = 16, w = 270, h = 176, background = true, padding = 12, layout = "vertical",
               spacing = 4, title = "Paper boat race", title_size = 18 }, function()
      ui.text{ text = string.format("Boats in the water: %d / %d", r.spawned, r.count), size = 15 }
      ui.text{ text = string.format("Time: %.1f s", r.elapsed), size = 15 }
      if r.leader_id then
        ui.text{ text = string.format("Leader: #%d  (%.0f m to go)", r.leader_id, r.remaining), size = 15, color = "#ff8a7a" }
      end
      ui.text{ text = string.format("Finished: %d", r.finished), size = 15 }
      if r.winner then
        ui.text{ text = string.format("Winner: #%d in %.1f s", r.winner, r.winner_time), size = 15, color = "#f2c25a" }
      end
    end)
  end

  -- boat speed and the toast (bottom centre)
  local boat = d.activity == "motorboat" and scene.find("motorboat") or d.activity == "kayak" and scene.find("kayak")
  if boat then
    local kmh = boat:velocity():length() * 3.6
    ui.text{ text = string.format("%.0f km/h", kmh), size = 34, anchor = "bottom", y = -60, shadow = true, align = "center" }
  end
  if d.message_t > 0 then
    ui.text{ text = d.message, size = 20, anchor = "bottom", y = -24, shadow = true, align = "center",
             alpha = math.min(1, d.message_t) }
  end

  if d.demo then
    ui.text{ text = "EMBALSE", size = 26, anchor = "top_left", x = 20, y = 14, shadow = true }
    ui.text{ text = string.format("Level %.1f m   Volume %s (%.0f%%)", d.level, hm3(d.volume), d.fraction * 100),
             size = 16, anchor = "top_left", x = 20, y = 46, shadow = true }
    return
  end
  if not self.visible then
    ui.text{ text = "H: controls", size = 14, anchor = "top_left", x = 16, y = 12, shadow = true }
    return
  end

  ui.group({ anchor = "top_left", x = 14, y = 14, w = 310, h = 560, background = true, padding = 12, layout = "vertical",
             spacing = 5, title = "EMBALSE", title_size = 24 }, function()
    ui.text{ text = string.format("Level %.1f m   Volume %s", d.level, hm3(d.volume)), size = 14, h = 20 }
    ui.bar{ value = d.fraction, h = 10, color = "#4aa3c8" }
    ui.text{ text = string.format("Spillway outflow %.0f m3/s   gorge %.0f m3/s", d.outflow or 0, d.tail or 0),
             size = 12, color = "#9fb4bd", h = 16 }
    ui.group({ layout = "grid", columns = 2, spacing = 4, w = 286, h = 136 }, function()
      for _, a in ipairs(ACTIVITIES) do
        if ui.button{ text = a[2], w = 140, h = 30, text_size = 14, selected = d.activity == a[3] or (a[3] == "spillway" and d.open) } then
          d:activity_key(a[1])
        end
      end
    end)
    ui.text{ text = "Light (T)", size = 13, color = "#9fb4bd", h = 16 }
    ui.group({ layout = "horizontal", spacing = 4, w = 286, h = 30 }, function()
      for _, p in ipairs({ { "Morning", "morning" }, { "Midday", "midday" }, { "Sunset", "sunset" } }) do
        if ui.button{ text = p[1], w = 92, h = 28, text_size = 14, selected = self.sky.name == p[2] } then
          self.sky:set_preset(p[2])
        end
      end
    end)
    local v, changed
    v, changed = ui.slider{ label = "Wind", value = d.wind, min = 0, max = 25, step = 0.5, display = string.format("%.1f m/s", d.wind) }
    if changed then d:set_wind(v) end
    v, changed = ui.slider{ label = "Clarity", value = d.clarity, min = 0.5, max = 20, step = 0.5, display = string.format("%.1f m", d.clarity) }
    if changed then d:set_clarity(v) end
    v, changed = ui.slider{ label = "Spillway gate", value = d.gate, min = 0.05, max = 1, step = 0.05, display = string.format("%.0f%%", d.gate * 100) }
    if changed then d:set_gate(v) end
    v, changed = ui.slider{ label = "Rain", value = d.rain, min = 0, max = 60, step = 1, display = string.format("%.0f mm/h", d.rain) }
    if changed then d:set_rain(v) end
    ui.text{ text = "V camera   R restart   8 whirlpool close-up   H hide   click water: ripple", size = 11,
             color = "#9fb4bd", wrap = true, h = 40 }
  end)
end
