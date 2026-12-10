-- Swings a hanging lantern (a point light entity) like a pendulum in the wind: the light
-- moves, so its shadow follows every frame (the other lanterns' shadows stay cached).
-- Properties: length (m, rope from the hook), amplitude (degrees), period (s).
function on_start(self)
  self.hook = self.entity:position() + vec3(0, self.length, 0)
  self.time = 0
end

function on_update(self, dt)
  self.time = self.time + dt
  local a = math.rad(self.amplitude) * math.sin(self.time * 2 * math.pi / self.period)
  self.entity:set_position(self.hook + vec3(math.sin(a) * self.length, -math.cos(a) * self.length, 0))
end
