-- A fire bolt (the magic_orb effect, tinted red-orange in the scene) that flies
-- in a circle around the campfire; its trail follows because the entity moves.
-- Every impact_every seconds a magic_impact bursts where the bolt is.
-- Properties: radius, height, speed (radians per second), impact_every.

function on_start(self)
  self.angle = 0
  self.since = 0
end

function on_update(self, dt)
  self.angle = self.angle + self.speed * dt
  local bob = 0.4 * math.sin(self.angle * 3)
  self.entity:set_position(vec3(math.cos(self.angle) * self.radius, self.height + bob, math.sin(self.angle) * self.radius))
  self.since = self.since + dt
  if self.since >= self.impact_every then
    self.since = 0
    effects.spawn("builtin:magic_impact", self.entity:world_position(), { scale = 1.5, tint = vec3(1.0, 0.55, 0.3) })
  end
end
