-- The fox, third person (from examples/vegetation/scripts/fox.lua), set up for a game with a
-- clickable HUD: the cursor stays free, and the camera orbits while the right mouse button is
-- held (or with the right stick). WASD moves, Shift runs while there is energy, Space jumps.
-- The HUD (scripts/hud.lua) owns the stats; it reads `speed`, `running` and the landings this
-- script reports, and while one of its windows is open (`hud.blocking`) the fox stands still.
-- Properties: walk_speed, run_speed, turn_speed (deg/s), look_speed, camera_height,
-- demo (debug only: walks in a circle by itself, for headless checks).

local function deadzone(v) return math.abs(v) < 0.15 and 0 or v end

local function angle_delta(from, to)
  local d = (to - from) % 360
  if d > 180 then d = d - 360 end
  return d
end

function on_start(self)
  local p = self.entity:position()
  local ground = terrain.height(p.x, p.z)
  if ground then self.entity:set_position(vec3(p.x, ground + 0.1, p.z)) end
  self.model = scene.find("fox_model")
  self.rig = scene.find("cam_yaw")
  self.camera = scene.find("camera")
  self.pitch_node = scene.find("cam_pitch")
  self.cam_distance = self.camera:position().z
  self.cam_current = self.cam_distance
  self.cam_yaw = self.rig:rotation().y
  self.cam_pitch = self.pitch_node:rotation().x
  self.heading = self.entity:rotation().y
  self.speed = 0
  self.running = false
  self.air_top = nil   -- highest point of the current fall
  self.landing = nil   -- metres fallen, for the HUD (cleared by it)
  input.set_mouse_captured(false)
end

function on_update(self, dt)
  local hud = scene.find("hud")
  hud = hud and hud:script()
  local blocked = hud ~= nil and hud.blocking
  local settings = hud and hud.settings or { sensitivity = 1, invert_y = false }

  -- Camera orbit: right mouse button held (the cursor hides meanwhile), or the right stick.
  local orbit = not blocked and input.mouse_down("right") and not (input.mouse_pressed("right") and ui.mouse_over())
  if orbit ~= input.mouse_captured() then input.set_mouse_captured(orbit) end
  local dx, dy = 0, 0
  if orbit then dx, dy = input.mouse_delta() end
  if settings.invert_y then dy = -dy end
  local rx, ry = deadzone(input.gamepad_axis("right_x")), deadzone(input.gamepad_axis("right_y"))
  local look = self.look_speed * settings.sensitivity
  self.cam_yaw = self.cam_yaw - dx * look - rx * 120 * dt
  self.cam_pitch = math.clamp(self.cam_pitch - dy * look - ry * 90 * dt, -60, 10)
  local wheel_x, wheel_y = input.mouse_wheel()
  if not ui.mouse_over() then self.cam_distance = math.clamp(self.cam_distance - wheel_y * 0.4, 1.5, 9) end

  -- Movement relative to the camera.
  local forward, strafe = 0, 0
  local running = false
  if not blocked then
    forward = (input.key_down("w") and 1 or 0) - (input.key_down("s") and 1 or 0) - deadzone(input.gamepad_axis("left_y"))
    strafe = (input.key_down("d") and 1 or 0) - (input.key_down("a") and 1 or 0) + deadzone(input.gamepad_axis("left_x"))
    running = input.key_down("left_shift") or input.gamepad_axis("left_trigger") > 0.3
  end
  local dir = vec3.direction(self.cam_yaw, 0) * forward + vec3.direction(self.cam_yaw - 90, 0) * strafe
  if self.demo then
    self.t = (self.t or 0) + dt
    if self.t > 0.5 then
      dir = vec3.direction(self.cam_yaw + self.t * 25, 0)
      running = self.t > 2.5
    end
  end
  if dir:length() > 1 then dir = dir:normalized() end
  running = running and dir:length() > 0.1 and (hud == nil or hud.energy > 0)
  self.running = running
  local target_speed = dir:length() * (running and self.run_speed or self.walk_speed)
  self.speed = math.lerp(self.speed, target_speed, math.min(1, dt * 6))
  if self.speed < 0.02 then self.speed = 0 end

  if dir:length() > 0.01 then
    local want = vec3.yaw_pitch(dir)
    local step = self.turn_speed * dt
    self.heading = self.heading + math.clamp(angle_delta(self.heading, want), -step, step)
  end
  self.entity:set_rotation(vec3(0, self.heading, 0))
  self.entity:set_walk_velocity(vec3.direction(self.heading, 0) * self.speed)
  if not blocked and (input.key_pressed("space") or input.gamepad_pressed("south")) then
    self.entity:jump(4.5)
  end
  self.model:set_anim_param("speed", self.speed)

  -- Falls: the HUD turns a long drop into damage.
  local y = self.entity:world_position().y
  if self.entity:is_grounded() then
    if self.air_top and self.air_top - y > 0.5 then self.landing = self.air_top - y end
    self.air_top = nil
  else
    self.air_top = math.max(self.air_top or y, y)
  end

  -- The rig follows the fox; the camera stays out of walls.
  self.rig:set_position(self.entity:world_position() + vec3.up * self.camera_height)
  self.rig:set_rotation(vec3(0, self.cam_yaw, 0))
  self.pitch_node:set_rotation(vec3(self.cam_pitch, 0, 0))
  local pivot = self.entity:world_position() + vec3.up * self.camera_height
  local back = vec3.direction(self.cam_yaw, self.cam_pitch) * -1
  local hit = physics.sphere_cast(pivot, 0.2, back, self.cam_distance, nil, self.entity)
  local want = hit and math.max(0.4, hit.distance - 0.05) or self.cam_distance
  if want < self.cam_current then
    self.cam_current = want
  else
    self.cam_current = math.lerp(self.cam_current, want, math.min(1, dt * 4))
  end
  self.camera:set_position(vec3(0, 0, self.cam_current))
end
