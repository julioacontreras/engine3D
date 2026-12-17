-- Light presets: morning, midday, sunset. A change blends the sun's direction, colour and
-- strength over about 3 s, and the weather's exposure and fog (weather.set) with them.
-- Other scripts: sky:script():set_preset("sunset"), :cycle(), :reapply() (after weather.set_state,
-- which drops earlier weather.set changes). Property: preset (the starting one).
local PRESETS = {
  morning = { pitch = -12, yaw = 82,  color = vec3(1.0, 0.74, 0.52),  intensity = 52000,  exposure = 0.6, fog = 0.00045, sky = 1.0 },
  midday  = { pitch = -56, yaw = 125, color = vec3(1.0, 0.96, 0.9),   intensity = 100000, exposure = 0.0, fog = 0.0,     sky = 1.0 },
  sunset  = { pitch = -5,  yaw = 262, color = vec3(1.0, 0.52, 0.26),  intensity = 60000,  exposure = 1.2, fog = 0.0005,  sky = 1.0 },
}
local ORDER = { "morning", "midday", "sunset" }
local BLEND = 3.0

local function angle_delta(a, b) return (a - b + 180) % 360 - 180 end

function on_start(self)
  self.sun = scene.find("sun")
  self.name = self.preset or "midday"
  local p = PRESETS[self.name]
  self.cur = { pitch = p.pitch, yaw = p.yaw, color = p.color, intensity = p.intensity }
  self.from, self.to, self.t = self.cur, self.cur, 1

  function self:set_preset(name)
    local to = PRESETS[name]
    if not to then return end
    self.name = name
    self.from = { pitch = self.cur.pitch, yaw = self.cur.yaw, color = self.cur.color, intensity = self.cur.intensity }
    self.to, self.t = to, 0
    self:reapply(BLEND)
  end
  function self:cycle()
    for i, n in ipairs(ORDER) do
      if n == self.name then self:set_preset(ORDER[i % #ORDER + 1]) return end
    end
    self:set_preset("midday")
  end
  function self:reapply(seconds)
    local p2 = PRESETS[self.name]
    weather.set{ exposure = p2.exposure, fog = p2.fog, sky = p2.sky, seconds = seconds or BLEND }
  end
  self.sun:set_rotation(vec3(p.pitch, p.yaw, 0))
  self.sun:set_light_color(p.color)
  self.sun:set_light_intensity(p.intensity)
  self:reapply(0)
end

function on_update(self, dt)
  if self.t >= 1 then return end
  self.t = math.min(1, self.t + dt / BLEND)
  local k = self.t * self.t * (3 - 2 * self.t)
  local a, b = self.from, self.to
  self.cur = {
    pitch = math.lerp(a.pitch, b.pitch, k),
    yaw = a.yaw + angle_delta(b.yaw, a.yaw) * k,
    color = a.color:lerp(b.color, k),
    intensity = math.lerp(a.intensity, b.intensity, k),
  }
  self.sun:set_rotation(vec3(self.cur.pitch, self.cur.yaw, 0))
  self.sun:set_light_color(self.cur.color)
  self.sun:set_light_intensity(self.cur.intensity)
end
