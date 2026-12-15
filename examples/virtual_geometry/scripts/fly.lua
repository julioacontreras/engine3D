-- A free camera for the virtual geometry field. W/A/S/D fly (Q/E down/up, Shift faster) and the
-- mouse looks around. With `auto` it flies a slow loop by itself (headless runs and measurements):
-- a circle of `radius` metres around the origin at `height`, once every `period` seconds, looking
-- ahead and slightly down, low over the rocks and between the columns.
-- Properties: speed, look_speed, auto, radius, height, period, yaw, pitch.

function on_start(self)
  self.yaw, self.pitch = self.yaw or 0, self.pitch or -10
  self.time = 0
  self.entity:set_rotation(vec3(self.pitch, self.yaw, 0))
  if not self.auto then input.set_mouse_captured(true) end
end

function on_update(self, dt)
  if self.auto then
    self.time = self.time + dt
    local a = 2 * math.pi * self.time / self.period
    local r = self.radius * (0.75 + 0.25 * math.sin(3 * a))
    local h = self.height + 2.5 * math.sin(2 * a)
    self.entity:set_position(vec3(r * math.cos(a), h, r * math.sin(a)))
    -- Tangent of the loop (counter-clockwise seen from above), a little inward.
    local yaw = -math.deg(a) - 5
    self.entity:set_rotation(vec3(-8, yaw, 0))
    return
  end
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
  if p.y < 0.5 then p = vec3(p.x, 0.5, p.z) end
  self.entity:set_position(p)
end
