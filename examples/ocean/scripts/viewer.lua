-- A free camera for looking at the sea (scenes/viewer.json): it starts at `start` (x, z),
-- `eye_height` metres above the ground or the calm sea (whichever is higher), looking along
-- `yaw` / `pitch`, and flies with W/A/S/D (Q/E down/up, Shift faster) and the mouse. With
-- `glide` > 0 it moves forward by itself at that speed (m/s), keeping its height: for checking
-- the water in a moving view without input (headless runs). With `coast` set, `start` is
-- ignored and the camera starts at the island's beach in that direction (degrees), facing out.
-- Properties: start {x, z}, coast, offshore (m past the beach along `coast`; with a negative
-- eye_height the camera starts under water), eye_height, yaw, pitch, speed, look_speed, glide.

local function surface(x, z)
  local ground = terrain.height(x, z)
  local sea = ocean.sea_level() or -1e9
  return ground and math.max(ground, sea) or sea
end

function on_start(self)
  self.yaw, self.pitch = self.yaw or 0, self.pitch or 0
  local x, z = self.start[1], self.start[2]
  if self.coast then
    local centre = terrain.center() or vec3(0, 0, 0)
    local dir = vec3.direction(self.coast, 0)
    local beach = centre
    for r = 0, 2000, 2 do
      local p = centre + dir * r
      local h = terrain.height(p.x, p.z)
      if not h or h < (ocean.sea_level() or 0) + 1.0 then break end
      beach = p
    end
    beach = beach + dir * (self.offshore or 0)
    x, z = beach.x, beach.z
  end
  self.entity:set_position(vec3(x, surface(x, z) + self.eye_height, z))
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
    p = vec3(p.x, surface(p.x, p.z) + self.eye_height, p.z)
  end
  -- Never below the ground.
  local ground = terrain.height(p.x, p.z)
  if ground and p.y < ground + 0.5 then p = vec3(p.x, ground + 0.5, p.z) end
  self.entity:set_position(p)
end
