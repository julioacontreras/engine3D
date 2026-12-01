-- Walks around a circle at a steady speed, facing the way it goes.
-- Properties: radius (m), speed (m/s), clockwise.
function on_start(self)
  self.center = self.entity:position()
  self.angle = 0
end

function on_update(self, dt)
  local dir = self.clockwise and -1 or 1
  self.angle = self.angle + dir * self.speed / self.radius * dt
  local offset = vec3(math.cos(self.angle), 0, math.sin(self.angle)) * self.radius
  self.entity:set_position(self.center + offset)
  local tangent = vec3(-math.sin(self.angle), 0, math.cos(self.angle)) * dir
  local yaw = vec3.yaw_pitch(tangent)
  self.entity:set_rotation(vec3(0, yaw + self.facing_offset, 0))
end
