-- Pilot the drone through the arena.
--
-- Keys: mouse look, W/A/S/D move (relative to the view), Space up, C or Ctrl down, Shift boost,
-- left click fires plasma bolts (barrels alternate), R rebuilds every target, Tab frees the mouse.
-- Properties: speed (m/s), boost (multiplier), fire_interval (s), bolt_speed (m/s),
-- demo (true for unattended runs: the drone turns and fires on its own).
--
-- The model faces +Z while an entity faces -Z, so the drone's yaw is the view's yaw + 180.

local BOLT_TINT = { 0.35, 0.7, 1.0 }
-- Muzzle tips in model space (metres): right top, left top, right bottom, left bottom.
local MUZZLES = { { 0.71, 0.08 }, { -0.71, 0.08 }, { 0.71, -0.08 }, { -0.71, -0.08 } }
local MUZZLE_Z = 0.78
local HULL_RADIUS = 0.8          -- collision sphere (body + arms)

local function angle_lerp(a, b, t)
  local d = (b - a + 180) % 360 - 180
  return a + d * t
end

function on_start(self)
  self.cam = scene.find("camera")
  self.yaw, self.pitch = 0, -8
  self.body_yaw = self.yaw
  self.pos = self.entity:position()
  self.vel = vec3()
  self.time, self.cooldown, self.barrel, self.fire_anim = 0, 0, 0, 0
  self.ready = false
  self.score, self.shots = 0, 0
  self.targets = scene.entities{ tag = "target" }
  if not self.demo then input.set_mouse_captured(true) end
  -- The scene starts the Deploy clip: the arms unfold, then the drone idles and can fire.
  timer.after(1.6, function()
    self.entity:cross_fade("Idle", 0.25)
    self.ready = true
  end)
end

-- Targets that are broken (or breaking): a bolt can break one by its impact alone.
local function count_broken(self)
  if not destructible.available() then return 0 end
  local n = 0
  for _, t in ipairs(self.targets) do
    if t:valid() and (destructible.is_fractured(t) or destructible.is_pending(t)) then n = n + 1 end
  end
  return n
end

local function fire(self, look)
  -- Aim where the screen centre points, so bolts from offset barrels converge on it.
  local origin = self.cam:world_position()
  local hit = physics.raycast(origin, look, 200)
  local aim = hit and hit.point or (origin + look * 200)

  local m = MUZZLES[self.barrel % #MUZZLES + 1]
  self.barrel = self.barrel + 1
  local e = self.entity
  local front = -e:forward()
  local muzzle = e:world_position() + e:right() * m[1] + e:up() * m[2] + front * MUZZLE_Z
  local dir = (aim - muzzle):normalized()
  if dir:dot(front) < 0.2 then dir = front end          -- never shoot backwards through the hull

  scene.spawn{
    tags = { "bolt" },
    transform = { position = muzzle },
    particles = { effect = "builtin:magic_orb", tint = BOLT_TINT, scale = 0.35, intensity = 2 },
    rigid_body = { type = "dynamic", gravity_scale = 0, mass = 4, continuous = true,
                   velocity = dir * self.bolt_speed },
    collider = { shape = "sphere", radius = 0.08, layer = "projectile" },
    script = { path = "scripts/bolt.lua" },
  }
  effects.spawn("builtin:sparks", muzzle, { loop = false, scale = 0.3, tint = vec3(0.5, 0.8, 1.0), intensity = 2 })
  audio.play("assets/sounds/impact.wav", { position = muzzle, volume = 0.35, pitch = 2.4 })
  self.shots = self.shots + 1

  e:play_animation("Fire", { loop = false, restart = true, speed = 1.6 })
  self.fire_anim = 0.5
end

function on_update(self, dt)
  self.time = self.time + dt
  local e = self.entity

  -- view
  if input.key_pressed("tab") then input.set_mouse_captured(not input.mouse_captured()) end
  if self.demo then
    self.yaw = self.yaw + 40 * dt
  elseif input.mouse_captured() then
    local dx, dy = input.mouse_delta()
    self.yaw = self.yaw - dx * 0.12
    self.pitch = math.clamp(self.pitch - dy * 0.12, -55, 35)
  end
  local look = vec3.direction(self.yaw, self.pitch)
  local fwd = vec3.direction(self.yaw, 0)
  local right = vec3.direction(self.yaw - 90, 0)

  -- movement: smoothed velocity, a sphere sweep keeps the hull out of walls and pillars
  local f = (input.key_down("w") and 1 or 0) - (input.key_down("s") and 1 or 0)
  local r = (input.key_down("d") and 1 or 0) - (input.key_down("a") and 1 or 0)
  local u = (input.key_down("space") and 1 or 0)
          - ((input.key_down("c") or input.key_down("left_ctrl")) and 1 or 0)
  local wish = fwd * f + right * r + vec3.up * u
  if wish:length() > 0 then wish = wish:normalized() end
  local speed = self.speed * (input.key_down("left_shift") and self.boost or 1)
  self.vel = self.vel:lerp(wish * speed, 1 - math.exp(-4 * dt))
  local delta = self.vel * dt
  local len = delta:length()
  if len > 1e-5 then
    local hit = physics.sphere_cast(self.pos, HULL_RADIUS, delta, len, { "default", "static" })
    if hit then
      delta = delta * (math.max(0, hit.distance - 0.02) / len)
      self.vel = self.vel * 0.2
    end
    self.pos = self.pos + delta
  end
  self.pos.y = math.clamp(self.pos.y, 1.0, 9.0)

  -- body: follows the view with a little lag, banks and pitches with its motion, bobs
  self.body_yaw = angle_lerp(self.body_yaw, self.yaw, 1 - math.exp(-6 * dt))
  local fs, rs = self.vel:dot(fwd), self.vel:dot(right)
  local bob = math.sin(self.time * 2.1) * 0.035
  e:set_position(self.pos + vec3(0, bob, 0))
  e:set_rotation(vec3(fs * 2.2 + math.cos(self.time * 2.1) * 1.2, self.body_yaw + 180, rs * 3.0))

  -- chase camera, kept above the ground
  local target = self.pos + vec3(0, 0.55, 0)
  local cam_pos = target - look * 4.3
  cam_pos.y = math.max(cam_pos.y, 0.35)
  self.cam:set_position(cam_pos)
  self.cam:set_rotation(vec3(self.pitch, self.yaw, 0))

  -- weapons
  self.cooldown = self.cooldown - dt
  if self.ready and self.cooldown <= 0 and (input.mouse_down("left") or (self.demo and self.time > 2)) then
    fire(self, look)
    self.cooldown = self.fire_interval
  end
  if self.fire_anim > 0 then
    self.fire_anim = self.fire_anim - dt
    if self.fire_anim <= 0 then e:cross_fade("Idle", 0.15) end
  end

  if input.key_pressed("r") and destructible.available() then
    for _, t in ipairs(self.targets) do
      if t:valid() then destructible.restore(t) end
    end
  end
  self.score = count_broken(self)

  hud.text("DRONE 07   targets destroyed: ", self.score, "/", #self.targets, "   shots: ", self.shots)
  hud.text("mouse aim | WASD move | Space/C up-down | Shift boost | click fire | R rebuild | Tab mouse")
end
