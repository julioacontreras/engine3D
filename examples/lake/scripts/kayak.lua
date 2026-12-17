-- The kayak: W paddles (a stroke every ~1.2 s, so it surges), S backs water, A / D steer, while
-- the director says it is being driven (key 2). Properties: thrust (N), steer (N m), max_speed (m/s).
function on_start(self)
  self.driven = false
  self.phase = 0
  self.wake_t = 0
end

function on_fixed_update(self, dt)
  local e = self.entity
  local p = e:world_position()
  local vel = e:velocity()
  local fwd = e:forward()
  local right = e:right()
  local in_water = (water.depth(p.x, p.z) or 0) > 0.3
  local want, steer = 0, 0
  if self.driven then
    want = (input.key_down("w") and 1 or 0) - (input.key_down("s") and 0.6 or 0)
    steer = (input.key_down("a") and 1 or 0) - (input.key_down("d") and 1 or 0)
  end
  self.phase = self.phase + dt * (want ~= 0 and 5.2 or 0)
  local stroke = 0.35 + 0.65 * math.max(0, math.sin(self.phase))
  if in_water then
    local along = vel:dot(fwd)
    local limit = math.max(0, 1 - math.max(0, along) / self.max_speed)
    e:add_force(vec3(fwd.x, 0, fwd.z):normalized() * (self.thrust * want * stroke * limit))
    e:add_force(right * (-vel:dot(right) * 160))
    e:add_torque(vec3(0, steer * self.steer * (0.4 + math.min(1, math.abs(along) / 2)), 0))
  end
  self.wake_t = self.wake_t + dt
  if in_water and vel:length() > 0.8 and self.wake_t > 0.2 then
    self.wake_t = 0
    water.ripple(p.x + fwd.x * 1.8, p.z + fwd.z * 1.8, math.min(0.8, vel:length() * 0.1), 1.8)
  end
end

function on_update(self, dt)
  self.speed_kmh = self.entity:velocity():length() * 3.6
end
