-- The wind of the vegetation example (scene entity "wind"): it starts as the scene file's
-- `wind` component and, with `cycle` on, slowly moves through calm, breeze and gusty weather
-- (the grass, the trees, the ferns and any particles follow the same wind). Keys: 1 calm,
-- 2 breeze, 3 storm, 0 back to the cycle. The HUD shows the wind at the camera.
-- Properties: cycle (bool).

local presets = {
  { name = "calm",   speed = 1.2, gusts = 0.2,  turbulence = 0.15, gust_size = 60 },
  { name = "breeze", speed = 5.0, gusts = 0.5,  turbulence = 0.3,  gust_size = 35 },
  { name = "storm",  speed = 13,  gusts = 0.85, turbulence = 0.55, gust_size = 25 },
}

local function blend(a, b, t)
  return {
    speed = math.lerp(a.speed, b.speed, t),
    gusts = math.lerp(a.gusts, b.gusts, t),
    turbulence = math.lerp(a.turbulence, b.turbulence, t),
    gust_size = math.lerp(a.gust_size, b.gust_size, t),
  }
end

function on_start(self)
  self.time = 0
  self.fixed = nil
  self.direction = wind.direction()
end

function on_update(self, dt)
  self.time = self.time + dt
  for i = 1, 3 do
    if input.key_pressed(tostring(i)) then self.fixed = presets[i] end
  end
  if input.key_pressed("0") then self.fixed = nil end

  local w
  if self.fixed then
    w = self.fixed
  elseif self.cycle then
    -- 40 s per step: calm -> breeze -> storm -> breeze -> calm ...
    local phase = (self.time / 40) % 4
    local from = ({ 1, 2, 3, 2 })[math.floor(phase) + 1]
    local to = ({ 2, 3, 2, 1 })[math.floor(phase) + 1]
    local t = phase - math.floor(phase)
    w = blend(presets[from], presets[to], t * t * (3 - 2 * t))
    -- The direction wanders a little.
    self.direction = self.direction + math.sin(self.time * 0.05) * 2 * dt
  end
  if w then
    wind.set { speed = w.speed, gusts = w.gusts, turbulence = w.turbulence, gust_size = w.gust_size,
               direction = self.direction }
  end

  local cam = scene.find("camera")
  local at = cam and wind.at(cam:world_position()) or wind.velocity()
  hud.text(string.format("wind %.1f m/s (mean %.1f, gusts %.2f)   1 calm  2 breeze  3 storm  0 cycle",
                         at:length(), wind.speed(), select(1, wind.gusts())))
end
