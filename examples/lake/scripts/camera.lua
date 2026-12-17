-- The camera rig of "Embalse": one script, several modes (the director picks them).
--   orbit     circles a point: orbit = { x, y, z, radius, height, speed (deg/s), look_height }
--   follow    chases a target entity (a boat, the race leader); right mouse drag turns around it,
--             the wheel zooms
--   overhead  looks straight down at a target
--   free      fly with W/A/S/D, Q/E down/up, Shift faster, hold the right mouse button to look
-- Every mode moves toward its wanted pose with an ease (`smooth`), so a change of mode is a glide.
-- Methods for other scripts: cam:script():set_mode(mode, { target =, orbit =, smooth =, cut = })
-- Properties: mode, orbit, speed (free flight m/s), look_speed (deg per pixel).
local V = require("valley")

local function angle_delta(a, b)  -- shortest signed angle from b to a, degrees
  return (a - b + 180) % 360 - 180
end

local function above_ground(p, clearance)
  local top = terrain.height(p.x, p.z) or -1e9
  if water.exists() then
    local h = water.height(p.x, p.z)
    if h and h > top then top = h end
  end
  if top > -1e8 and p.y < top + clearance then return vec3(p.x, top + clearance, p.z) end
  return p
end

function on_start(self)
  self.mode = self.mode or "orbit"
  self.orbit = self.orbit or { x = V.lake_centre.x + 40, y = V.level, z = V.lake_centre.z, radius = 430, height = 230,
                               speed = 2.5, look_height = -20, angle = 200 }
  self.angle = self.orbit.angle or 200
  self.pos = self.entity:world_position()
  self.look = self.pos + self.entity:forward() * 50
  self.smooth = 2.5
  self.follow_yaw = 0
  self.yaw_off, self.pitch_off, self.dist = 0, 14, 16
  self.height = 120
  local r = self.entity:rotation()
  self.fly_pitch, self.fly_yaw = r.x, r.y

  function self:set_mode(mode, opts)
    opts = opts or {}
    if mode == "free" and self.mode ~= "free" then
      local r2 = self.entity:rotation()
      self.fly_pitch, self.fly_yaw = r2.x, r2.y
      self.pos = self.entity:world_position()
    end
    self.mode = mode
    self.target = opts.target or self.target
    if opts.orbit then
      self.orbit = opts.orbit
      -- start the circle at the angle where the camera already is: no jump
      if opts.orbit.angle then self.angle = opts.orbit.angle
      else
        local d = self.pos - vec3(opts.orbit.x, 0, opts.orbit.z)
        self.angle = select(1, vec3.yaw_pitch(vec3(d.x, 0, d.z))) + 180
      end
    end
    if mode == "follow" and self.target and self.target:valid() then
      local f = self.target:forward()
      self.follow_yaw = select(1, vec3.yaw_pitch(vec3(f.x, 0, f.z)))
      self.dist = opts.dist or self.dist
      self.height = opts.height or 4
    end
    if mode == "overhead" then self.height = opts.height or 140 end
    self.smooth = opts.smooth or 2.5
    if opts.cut then self.cut = true end
  end
end

local function wanted(self, dt)
  local m = self.mode
  if m == "orbit" then
    local o = self.orbit
    self.angle = self.angle + (o.speed or 0) * dt
    local dir = vec3.direction(self.angle, 0)
    return vec3(o.x, o.y, o.z) + dir * o.radius + vec3.up * o.height,
           vec3(o.x, o.y + (o.look_height or 0), o.z)
  elseif (m == "follow" or m == "overhead") and self.target and self.target:valid() then
    local tp = self.target:world_position()
    if m == "overhead" then
      return tp + vec3(0, self.height, self.height * 0.12), tp
    end
    local f = self.target:forward()
    local want_yaw = select(1, vec3.yaw_pitch(vec3(f.x, 0, f.z)))
    self.follow_yaw = self.follow_yaw + angle_delta(want_yaw, self.follow_yaw) * math.min(1, dt * 1.6)
    if input.mouse_down("right") then
      local dx, dy = input.mouse_delta()
      self.yaw_off = self.yaw_off - dx * 0.25
      self.pitch_off = math.clamp(self.pitch_off + dy * 0.2, 2, 70)
    else
      self.yaw_off = self.yaw_off * (1 - math.min(1, dt * 0.5))
    end
    local wheel = select(2, input.mouse_wheel())
    if wheel ~= 0 then self.dist = math.clamp(self.dist * (1 - wheel * 0.1), 4, 120) end
    local back = vec3.direction(self.follow_yaw + self.yaw_off, -self.pitch_off) * -1
    return tp + back * self.dist + vec3.up * 1.5, tp + vec3.up * 0.8 + f * 2
  end
  return nil
end

function on_update(self, dt)
  if self.mode == "free" then
    if input.mouse_down("right") then
      local dx, dy = input.mouse_delta()
      self.fly_yaw = self.fly_yaw - dx * self.look_speed
      self.fly_pitch = math.clamp(self.fly_pitch - dy * self.look_speed, -89, 89)
    end
    local f = (input.key_down("w") and 1 or 0) - (input.key_down("s") and 1 or 0)
    local r = (input.key_down("d") and 1 or 0) - (input.key_down("a") and 1 or 0)
    local u = (input.key_down("e") and 1 or 0) - (input.key_down("q") and 1 or 0)
    local speed = self.speed * (input.key_down("shift") and 6 or 1)
    local move = vec3.direction(self.fly_yaw, self.fly_pitch) * f + vec3.direction(self.fly_yaw - 90, 0) * r + vec3.up * u
    local p = above_ground(self.entity:position() + move * speed * dt, 1.0)
    self.entity:set_position(p)
    self.entity:set_rotation(vec3(self.fly_pitch, self.fly_yaw, 0))
    self.pos = p
    return
  end
  local want_pos, want_look = wanted(self, dt)
  if not want_pos then return end
  want_pos = above_ground(want_pos, 2.5)
  local k = self.cut and 1 or math.min(1, dt * self.smooth)
  self.cut = nil
  self.pos = self.pos + (want_pos - self.pos) * k
  self.look = self.look + (want_look - self.look) * k
  local d = self.look - self.pos
  if d:length() < 0.01 then return end
  local yaw, pitch = vec3.yaw_pitch(d:normalized())
  self.entity:set_position(self.pos)
  self.entity:set_rotation(vec3(pitch, yaw, 0))
end
