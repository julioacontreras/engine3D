-- Hovering drone: a slow vertical bob and a gentle yaw sway around its starting pose.
-- Properties: bob_height (m), bob_period (s), sway_degrees.
function on_start(self)
  self.home = self.entity:position()
  self.yaw = -12
  self.time = 0
end

function on_update(self, dt)
  self.time = self.time + dt
  local w = 2 * math.pi / self.bob_period
  local bob = math.sin(self.time * w) * self.bob_height
  local sway = math.sin(self.time * w * 0.37) * self.sway_degrees
  local tilt = math.cos(self.time * w) * 1.5
  self.entity:set_position(self.home + vec3(0, bob, 0))
  self.entity:set_rotation(vec3(tilt, self.yaw + sway, 0))
end
