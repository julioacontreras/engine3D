-- Keys: R rain on/off, T snow on/off (one at a time), G cycles the wind, F shows or hides the
-- campfire. The rain and snow entities always exist; their rate is set to 0 when off.

local winds = {
  { name = "calm",   v = vec3(0, 0, 0) },
  { name = "breeze", v = vec3(1.5, 0, 0.5) },
  { name = "gale",   v = vec3(5, 0, 1.5) },
  { name = "gale (other way)", v = vec3(-5, 0, -1.5) },
}

function on_start(self)
  self.mode = "none"
  self.wind = 1
  self.rain = scene.find("rain")
  self.snow = scene.find("snow")
  self.fire = scene.find("campfire")
  self.fire_on = true
  scene.set_wind(winds[1].v)
end

local function apply(self)
  self.rain:set_effect_rate(self.mode == "rain" and 3.5 or 0)
  self.snow:set_effect_rate(self.mode == "snow" and 3 or 0)
end

function on_update(self, dt)
  if input.key_pressed("r") then self.mode = (self.mode == "rain") and "none" or "rain"; apply(self) end
  if input.key_pressed("t") then self.mode = (self.mode == "snow") and "none" or "snow"; apply(self) end
  if input.key_pressed("g") then
    self.wind = self.wind % #winds + 1
    scene.set_wind(winds[self.wind].v)
  end
  if input.key_pressed("f") then
    self.fire_on = not self.fire_on
    self.fire:set_effect_rate(self.fire_on and 1 or 0)
  end
  hud.text("R rain   T snow   G wind   F campfire   |   weather: ", self.mode, "   wind: ", winds[self.wind].name)
  hud.text("WASD move   Shift run   Space jump   mouse look")
end
