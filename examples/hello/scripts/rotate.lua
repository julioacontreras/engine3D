-- Spins the entity about an axis.
-- Properties (from the scene file):
--   degrees_per_second  rotation speed (default 45)
--   axis                local axis as [x, y, z] (default [0, 1, 0])

function on_start(self)
  local a = self.axis or { 0, 1, 0 }
  self.spin_axis = vec3(a[1], a[2], a[3])
  self.speed = self.degrees_per_second or 45
  log.info("spinning", self.id, "at", self.speed, "degrees per second")
end

function on_update(self, dt)
  self.entity:rotate(self.spin_axis, self.speed * dt)
end
