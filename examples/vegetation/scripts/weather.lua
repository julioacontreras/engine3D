-- The weather of the vegetation example (scene entity "wind"): it starts as the scene file's
-- `weather` component and, with `cycle` on, moves through the weather states on its own, one
-- every `period` seconds with `transition`-second blends (clouds, light, fog, wind, rain and
-- wet ground change together). Keys: 1 clear, 2 cloudy, 3 rain, 4 fog, 5 storm, 6 snow,
-- 0 back to the cycle. The HUD shows the state, the wind at the camera and the rain.
-- Properties: cycle (bool), period (s), transition (s).

local keys = { "clear", "cloudy", "rain", "fog", "storm", "snow" }
local cycle = { "clear", "cloudy", "rain", "storm", "rain", "cloudy", "fog", "clear" }

function on_start(self)
  self.time = 0
  self.step = 1
  self.manual = false
  self.period = self.period or 60
  self.transition = self.transition or 15
end

function on_update(self, dt)
  for i, name in ipairs(keys) do
    if input.key_pressed(tostring(i)) then
      self.manual = true
      weather.set_state(name, 6)
    end
  end
  if input.key_pressed("0") then
    self.manual = false
    self.time = self.period  -- the next state now
  end

  if self.cycle and not self.manual then
    self.time = self.time + dt
    if self.time >= self.period then
      self.time = 0
      self.step = self.step % #cycle + 1
      weather.set_state(cycle[self.step], self.transition)
    end
  end

  local cam = scene.find("camera")
  local at = cam and wind.at(cam:world_position()) or wind.velocity()
  hud.text(string.format("%s%s  wind %.1f m/s  rain %.2f  wet %.2f   1 clear 2 cloudy 3 rain 4 fog 5 storm 6 snow 0 cycle",
                         weather.state(), weather.progress() < 1 and "..." or "", at:length(), weather.get("rain"),
                         weather.wetness()))
end
