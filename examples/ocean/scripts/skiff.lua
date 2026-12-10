-- A floating crate pushed around a circle in the water in front of the beach, so its wake
-- shows (the ocean's local wave simulation: ripples and a V behind it). It floats with its
-- buoyancy; the script only sets its horizontal velocity, keeping the vertical one.
-- Properties: coast_direction (degrees, as the fox's), distance (m out to sea), radius (m),
-- speed (m/s).

function on_start(self)
  local centre = terrain.center() or vec3(0, 0, 0)
  local dir = vec3.direction(self.coast_direction or 0, 0)
  local sea = ocean.sea_level() or 0
  local beach = centre
  for r = 0, 2000, 2 do
    local p = centre + dir * r
    local h = terrain.height(p.x, p.z)
    if not h or h < sea + 1.0 then break end
    beach = p
  end
  self.centre = beach + dir * self.distance
  self.angle = 0
  local start = self.centre + vec3(self.radius, 0, 0)
  self.entity:set_position(vec3(start.x, sea + 0.3, start.z))
end

function on_update(self, dt)
  self.angle = self.angle + self.speed / self.radius * dt
  local c, s = math.cos(self.angle), math.sin(self.angle)
  local target = self.centre + vec3(c, 0, s) * self.radius
  local tangent = vec3(-s, 0, c) * self.speed
  local p = self.entity:position()
  local pull = vec3(target.x - p.x, 0, target.z - p.z) * 1.5
  local v = self.entity:velocity()
  self.entity:set_velocity(vec3(tangent.x + pull.x, v.y, tangent.z + pull.z))
end
