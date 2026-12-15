-- Gently bobs the entity up and down and sways it, like something hovering in the air.
-- Properties (from the scene file):
--   bob_height    metres up and down (default 0.05)
--   bob_period    seconds per bob (default 3)
--   sway_degrees  side-to-side roll (default 4)

function on_start(self)
  self.base = self.entity:position()
  self.base_rotation = self.entity:rotation()
  self.t = 0
end

function on_update(self, dt)
  self.t = self.t + dt
  local w = 2 * math.pi / (self.bob_period or 3)
  local h = self.bob_height or 0.05
  local sway = self.sway_degrees or 4
  self.entity:set_position(self.base + vec3(0, math.sin(self.t * w) * h, 0))
  self.entity:set_rotation(self.base_rotation + vec3(math.sin(self.t * w * 0.5) * sway * 0.5, 0, math.sin(self.t * w * 0.7) * sway))
end
