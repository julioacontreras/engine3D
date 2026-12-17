-- "Embalse": the director. Activities on keys 1-7 (and the buttons of panel.lua), the drain ->
-- reveal -> storm refill sequence, the tailrace that follows the spillway, light and camera keys,
-- click-to-ripple, and an unattended cinematic run (property demo).
--
--   1 motorboat   2 kayak   3 open / close the spillway   4 paper-boat race   5 storm refill
--   6 free camera 7 overview     R restart   T light (morning / midday / sunset)   V camera
--   click on the water: a ripple.   Boats: W / S throttle, A / D steer.
--
-- Properties: demo (run the cinematic), drain_rate (m3/s with the gate wide open), fill_rate
-- (m3/s of the storm refill), tailrace_cap (m3/s the gorge can carry).
local V = require("valley")

local SPILL = V.spillway
local VIEWS = { "orbit", "follow", "overhead", "free" }

-- The demo: seconds -> what happens.
local DEMO = {
  { 0,   "cruise" },
  { 14,  "open" },
  { 42,  "village_wide" },
  { 74,  "village_close" },
  { 94,  "race" },
  { 172, "storm" },
  { 215, "sunset" },
}

local function lake_level()
  local h = water.height(V.lake_centre.x, V.lake_centre.z)
  if h then return h end
  return water.bed(V.lake_centre.x, V.lake_centre.z) or 0
end

function on_start(self)
  self.cam = scene.find("camera"):script()
  self.sky = scene.find("sky_control"):script()
  self.race = scene.find("race"):script()
  self.t = 0
  self.activity = "overview"
  self.view = 1
  self.gate = 1.0
  self.open = false
  self.storm = false
  self.wind = 5.0
  self.clarity = 6.0
  self.rain = 0.0
  self.tail = 4.0
  self.volume, self.level, self.fraction, self.outflow = 0, V.level, 1, 0
  self.drain_rate = self.drain_rate or V.drain_rate
  self.fill_rate = self.fill_rate or V.drain_rate * 1.1
  self.tailrace_cap = self.tailrace_cap or 450
  self.demo_i = 0
  self.primed = false
  self.message, self.message_t = "", 0
  self.last_leader = nil

  function self:say(text)
    self.message, self.message_t = text, 4
  end

  function self:drive(name)
    local boat = scene.find(name)
    self:release_boats()
    for _, n in ipairs({ "motorboat", "kayak" }) do
      local s = scene.find(n):script()
      s.driven = (n == name)
    end
    self.activity = name
    self.cam:set_mode("follow", { target = boat, dist = name == "kayak" and 9 or 15, height = 4 })
    self:say(name == "kayak" and "Kayak: W paddles, A / D steer" or "Motorboat: W / S throttle, A / D steer")
  end

  function self:overview(angle)
    self.activity = "overview"
    self:release_boats()
    self.cam:set_mode("orbit", { orbit = { x = V.lake_centre.x + 40, y = V.level, z = V.lake_centre.z, radius = 430,
                                           height = 230, speed = 2.5, look_height = -20 } })
  end

  function self:release_boats()
    scene.find("motorboat"):script().driven = false
    scene.find("motorboat"):script().auto = nil
    scene.find("kayak"):script().driven = false
  end

  function self:open_spillway()
    self.open = true
    water.set_drain("spillway", { enabled = true, rate = self.gate * self.drain_rate })
    self.activity = "spillway"
    self:release_boats()
    self.cam:set_mode("orbit", { orbit = { x = SPILL.x, y = V.level - 12, z = SPILL.z, radius = 75, height = 42,
                                           speed = 9, look_height = 0 } })
    self:say("Spillway open: the reservoir drains through the whirlpool")
  end

  function self:close_spillway()
    self.open = false
    water.set_drain("spillway", { enabled = false })
    self:say("Spillway closed: the river refills the reservoir slowly (5: storm refill)")
  end

  function self:toggle_spillway()
    if self.open then self:close_spillway() else self:open_spillway() end
  end

  function self:start_race()
    self.race:start()
    self.activity = "race"
    self:release_boats()
    self.cam:set_mode("orbit", { orbit = { x = V.river_source.x + 60, y = 145, z = V.river_source.z, radius = 90,
                                           height = 40, speed = 6, look_height = 0 } })
    self:say("1,000 paper boats are off!")
  end

  function self:storm_refill()
    self.storm, self.storm_t = true, 0
    self.open = false
    water.set_drain("spillway", { enabled = false })
    weather.set_state("storm", 8)
    water.fill_to(V.level, self.fill_rate, V.lake_centre.x, V.lake_centre.z)
    water.set_source("river", { rate = 150 })
    self.activity = "storm"
    self:release_boats()
    self:overview()
    self.activity = "storm"
    self:say("Storm: the reservoir refills")
  end

  function self:end_storm()
    self.storm = false
    weather.set_state("clear", 15)
    self.sky:reapply(15)
    water.set_source("river", { rate = 45 })
    self:say("The storm has passed")
  end

  function self:set_view(i)
    self.view = i
    local mode = VIEWS[i]
    if mode == "free" then
      self.activity = "free"
      self.cam:set_mode("free")
    elseif mode == "overhead" then
      local boat = scene.find(self.activity == "kayak" and "kayak" or "motorboat")
      self.cam:set_mode("overhead", { target = self.race.leader or boat, height = 140 })
    elseif mode == "follow" then
      local boat = scene.find(self.activity == "kayak" and "kayak" or "motorboat")
      self.cam:set_mode("follow", { target = boat, dist = 15, height = 4 })
    else
      self:overview()
    end
  end

  function self:activity_key(n)
    if n == 1 then self:drive("motorboat")
    elseif n == 2 then self:drive("kayak")
    elseif n == 3 then self:toggle_spillway()
    elseif n == 4 then self:start_race()
    elseif n == 5 then self:storm_refill()
    elseif n == 6 then self:set_view(4)
    elseif n == 7 then self:overview() end
  end

  function self:set_wind(v)
    self.wind = v
    water.set_wind(v)
  end
  function self:set_clarity(v)
    self.clarity = v
    water.set_look{ clarity = v }
  end
  function self:set_gate(v)
    self.gate = v
    if self.open then water.set_drain("spillway", { enabled = true, rate = v * self.drain_rate }) end
  end
  function self:set_rain(v)
    self.rain = v
    water.set_rain(v)
  end

  -- Screen position -> a ray from the camera.
  function self:mouse_ray()
    local mx, my = input.mouse_position()
    local vw, vh = input.view_size()
    local nx = (mx / vw) * 2 - 1
    local ny = 1 - (my / vh) * 2
    local c = scene.find("camera")
    local half = math.tan(math.rad(c:fov()) / 2)
    local aspect = vw / vh
    local dir = c:forward() + c:right() * (nx * aspect * half) + c:up() * (ny * half)
    return c:world_position(), dir:normalized()
  end

  self.demo = self.demo or false
  if self.demo then self.activity = "demo" end
end

-- The river is dry above the lake when the scene starts: put a little water into the channel so
-- the current is there from the first seconds (the source keeps it going).
local function prime_river(self)
  local path = V.river_path
  for i = 1, #path do
    local p = path[i]
    water.add(p[1], p[2], 6, 300)
  end
  self.primed = true
end

local function demo_step(self, name)
  if name == "overview" then
    self:overview()
  elseif name == "cruise" then
    self:drive("motorboat")
    scene.find("motorboat"):script().auto = { throttle = 0.8, steer = 0.28 }
  elseif name == "open" then
    self:open_spillway()
  elseif name == "village_wide" then
    self.cam:set_mode("orbit", { orbit = { x = V.village.x + 20, y = V.village.y, z = V.village.z - 20, radius = 190,
                                           height = 95, speed = -6, look_height = 0 } })
  elseif name == "village_close" then
    self.cam:set_mode("orbit", { orbit = { x = V.village.x + 70, y = V.village.y + 8, z = V.village.z + 20, radius = 80,
                                           height = 30, speed = 7, look_height = 0 } })
    self:say("The drowned village")
  elseif name == "race" then
    self:start_race()
  elseif name == "storm" then
    self:storm_refill()
  elseif name == "sunset" then
    self.sky:set_preset("sunset")
  end
end

function on_update(self, dt)
  self.t = self.t + dt
  self.message_t = math.max(0, self.message_t - dt)
  if not self.primed and self.t > 0.3 then prime_river(self) end

  -- keys
  for n = 1, 7 do
    if input.key_pressed(tostring(n)) then self:activity_key(n) end
  end
  if input.key_pressed("t") then self.sky:cycle() end
  if input.key_pressed("v") then self:set_view(self.view % #VIEWS + 1) end
  if input.key_pressed("r") then scene.load("scenes/main.json") end
  if input.key_pressed("8") then scene.load("scenes/spillway.json") end

  -- the demo timeline
  if self.demo then
    while self.demo_i < #DEMO and self.t >= DEMO[self.demo_i + 1][1] do
      self.demo_i = self.demo_i + 1
      demo_step(self, DEMO[self.demo_i][2])
    end
  end

  -- the race camera follows whoever leads
  if self.activity == "race" and self.race.leader and self.race.leader ~= self.last_leader
     and self.race.elapsed > 4 and not self.demo_orbit then
    self.last_leader = self.race.leader
    self.cam:set_mode("follow", { target = self.race.leader, dist = 26, height = 10, smooth = 1.2 })
  end

  -- the tailrace follows the spillway's outflow (capped: the gorge is narrow)
  local drain = water.drain("spillway")
  local out = drain and drain.outflow or 0
  local target = math.min(self.tailrace_cap, 4 + out * 0.03)
  self.tail = self.tail + (target - self.tail) * math.min(1, dt * 0.7)
  water.set_source("tailrace", { rate = self.tail })
  self.outflow = out

  -- readouts
  self.volume = water.volume()
  self.level = lake_level()
  self.fraction = math.clamp(self.volume / V.basin_volume, 0, 1)

  -- the storm ends when the reservoir is full again
  if self.storm then
    self.storm_t = self.storm_t + dt
    if self.storm_t > 6 and not water.filling() then self:end_storm() end
  end

  -- sound follows the flow
  scene.find("snd_spillway"):set_audio_source({ volume = math.clamp(out / self.drain_rate, 0, 1) * 1.2 })
  scene.find("snd_tailrace"):set_audio_source({ volume = 0.15 + 0.85 * self.tail / self.tailrace_cap })

  -- click on the water: a ripple
  if input.mouse_pressed("left") and not ui.mouse_over() then
    local origin, dir = self:mouse_ray()
    local hit = water.raycast(origin, dir, 4000)
    if hit then
      water.ripple(hit.x, hit.z, 1.2, 6)
      if audio.available() then
        audio.play("assets/sounds/splash.wav", { position = hit, volume = 0.8, pitch = random.range(0.9, 1.15) })
      end
    end
  end
end
