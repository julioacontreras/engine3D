-- Third-person fox on the terrain (from examples/animation): a physics character (this entity)
-- that walks on the terrain's height field, with the animated model on the child
-- "fox_model" and an orbit camera rig ("cam_yaw" > "cam_pitch" > "camera") that follows it.
-- WASD moves relative to the camera, Shift runs, Space jumps, the mouse orbits the camera.
-- The fox turns smoothly toward where it moves; its speed drives the walk/run blend.
-- Properties: walk_speed, run_speed, turn_speed (deg/s), look_speed, camera_height,
-- autoplay (debug only, keep false: walks, then runs in a circle by itself for headless checks).

local function deadzone(v) return math.abs(v) < 0.15 and 0 or v end

-- Shortest signed difference between two angles in degrees, in (-180, 180].
local function angle_delta(from, to)
  local d = (to - from) % 360
  if d > 180 then d = d - 360 end
  return d
end

function on_start(self)
  -- Stand on the ground wherever the scene file put the fox (x, z): the terrain's height there.
  local p = self.entity:position()
  local ground = terrain.height(p.x, p.z)
  if ground then self.entity:set_position(vec3(p.x, ground + 0.1, p.z)) end
  self.model = scene.find("fox_model")
  self.rig = scene.find("cam_yaw")
  self.camera = scene.find("camera")
  self.cam_distance = self.camera:position().z
  self.cam_current = self.cam_distance
  self.pitch_node = scene.find("cam_pitch")
  self.cam_yaw = self.rig:rotation().y
  self.cam_pitch = self.pitch_node:rotation().x
  self.heading = self.entity:rotation().y
  self.speed = 0
  input.set_mouse_captured(true)
end

function on_update(self, dt)
  -- Camera orbit.
  local dx, dy = input.mouse_delta()
  local rx, ry = deadzone(input.gamepad_axis("right_x")), deadzone(input.gamepad_axis("right_y"))
  self.cam_yaw = self.cam_yaw - dx * self.look_speed - rx * 120 * dt
  self.cam_pitch = math.clamp(self.cam_pitch - dy * self.look_speed - ry * 90 * dt, -60, 10)

  -- Movement relative to the camera.
  local forward = (input.key_down("w") and 1 or 0) - (input.key_down("s") and 1 or 0) - deadzone(input.gamepad_axis("left_y"))
  local strafe = (input.key_down("d") and 1 or 0) - (input.key_down("a") and 1 or 0) + deadzone(input.gamepad_axis("left_x"))
  local dir = vec3.direction(self.cam_yaw, 0) * forward + vec3.direction(self.cam_yaw - 90, 0) * strafe
  if dir:length() > 1 then dir = dir:normalized() end

  local running = input.key_down("shift") or input.gamepad_axis("left_trigger") > 0.3
  if self.autoplay then
    self.t = (self.t or 0) + dt
    if self.t > 0.5 then
      dir = vec3.direction(self.cam_yaw + self.t * 25, 0)
      running = self.t > 2.5
    end
  end
  local target_speed = dir:length() * (running and self.run_speed or self.walk_speed)
  -- Ease the speed so the walk/run blend and the transitions stay smooth.
  self.speed = math.lerp(self.speed, target_speed, math.min(1, dt * 6))
  if self.speed < 0.02 then self.speed = 0 end

  if dir:length() > 0.01 then
    local want = vec3.yaw_pitch(dir)
    local step = self.turn_speed * dt
    self.heading = self.heading + math.clamp(angle_delta(self.heading, want), -step, step)
  end
  self.entity:set_rotation(vec3(0, self.heading, 0))
  self.entity:set_walk_velocity(vec3.direction(self.heading, 0) * self.speed)

  if input.key_pressed("space") or input.gamepad_pressed("south") then
    self.entity:jump(4.5)  -- only when standing on the ground
  end

  self.model:set_anim_param("speed", self.speed)

  -- The rig follows the fox (it is not parented, so it does not turn with it).
  self.rig:set_position(self.entity:world_position() + vec3.up * self.camera_height)
  self.rig:set_rotation(vec3(0, self.cam_yaw, 0))
  self.pitch_node:set_rotation(vec3(self.cam_pitch, 0, 0))

  -- Keep the camera out of walls: sweep a small sphere from the pivot toward the camera and
  -- pull it in to the first hit; ease back out when the way is clear.
  local pivot = self.entity:world_position() + vec3.up * self.camera_height
  local back = vec3.direction(self.cam_yaw, self.cam_pitch) * -1
  local hit = physics.sphere_cast(pivot, 0.2, back, self.cam_distance, nil, self.entity)
  local want = hit and math.max(0.4, hit.distance - 0.05) or self.cam_distance
  if want < self.cam_current then
    self.cam_current = want  -- in at once, so a wall never shows in between
  else
    self.cam_current = math.lerp(self.cam_current, want, math.min(1, dt * 4))
  end
  self.camera:set_position(vec3(0, 0, self.cam_current))

  local p = self.entity:world_position()
  hud.text("WASD move   Shift run   Space jump   mouse orbit      altitude ", math.floor(p.y + 0.5), " m")
end
