-- A free camera for looking at the terrain (scenes/viewer.json): it starts at `start`
-- (x, z), `eye_height` metres above the ground, looking along `yaw` / `pitch`, and can fly
-- with W/A/S/D (Q/E down/up, Shift faster) and the mouse. With `glide` > 0 it moves forward
-- by itself at that speed (m/s), keeping its height above the ground: for checking LOD
-- transitions in a moving view without input (headless runs).
-- Properties: start {x, z}, eye_height, yaw, pitch, speed, look_speed, glide.

function on_start(self)
  self.yaw, self.pitch = self.yaw or 0, self.pitch or 0
  local x, z = self.start[1], self.start[2]
  local h = terrain.height(x, z) or 0
  self.entity:set_position(vec3(x, h + self.eye_height, z))
  self.entity:set_rotation(vec3(self.pitch, self.yaw, 0))
  input.set_mouse_captured(true)
end

function on_update(self, dt)
  local dx, dy = input.mouse_delta()
  self.yaw = self.yaw - dx * self.look_speed
  self.pitch = math.clamp(self.pitch - dy * self.look_speed, -89, 89)
  self.entity:set_rotation(vec3(self.pitch, self.yaw, 0))
  local f = (input.key_down("w") and 1 or 0) - (input.key_down("s") and 1 or 0)
  local r = (input.key_down("d") and 1 or 0) - (input.key_down("a") and 1 or 0)
  local u = (input.key_down("e") and 1 or 0) - (input.key_down("q") and 1 or 0)
  local speed = self.speed * (input.key_down("shift") and 6 or 1)
  local move = vec3.direction(self.yaw, self.pitch) * f + vec3.direction(self.yaw - 90, 0) * r + vec3.up * u
  local p = self.entity:position() + move * speed * dt
  if self.glide > 0 then
    p = p + vec3.direction(self.yaw, 0) * self.glide * dt
    local h = terrain.height(p.x, p.z)
    if h then p = vec3(p.x, h + self.eye_height, p.z) end
  end
  -- Never below the ground.
  local ground = terrain.height(p.x, p.z)
  if ground and p.y < ground + 0.5 then p = vec3(p.x, ground + 0.5, p.z) end
  self.entity:set_position(p)
end
