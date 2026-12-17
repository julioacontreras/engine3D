-- The motorboat: W / S throttle, A / D steer while the director says it is being driven
-- (key 1). Forces in on_fixed_update on a buoyant rigid body (buoyancy in the scene); the engine
-- thrusts only where there is water under the hull. `auto` = { throttle, steer } drives it by itself (the demo). Properties: thrust (N), steer (N m), max_speed (m/s).
local V = require("valley")

function on_start(self)
  self.driven = false
  self.throttle = 0
  self.wake_t = 0
end

function on_fixed_update(self, dt)
  local e = self.entity
  local p = e:world_position()
  local vel = e:velocity()
  local fwd = e:forward()
  local right = e:right()
  local speed = vel:length()
  local in_water = (water.depth(p.x, p.z) or 0) > 0.45
  local want = 0
  if self.auto then
    want = self.auto.throttle
  elseif self.driven then
    want = (input.key_down("w") and 1 or 0) - (input.key_down("s") and 0.5 or 0)
  end
  self.throttle = self.throttle + (want - self.throttle) * math.min(1, dt * 3)
  if in_water then
    local along = vel:dot(fwd)
    local limit = math.max(0, 1 - math.max(0, along) / self.max_speed)
    e:add_force(vec3(fwd.x, 0, fwd.z):normalized() * (self.thrust * self.throttle * limit), p - fwd * 2.5)
    -- keel: kill most of the sideways drift
    e:add_force(right * (-vel:dot(right) * 900))
    local steer = 0
    if self.auto then
      steer = self.auto.steer
    elseif self.driven then
      steer = (input.key_down("a") and 1 or 0) - (input.key_down("d") and 1 or 0)
    end
    local grip = math.min(1, 0.25 + math.abs(along) / 6)
    e:add_torque(vec3(0, steer * self.steer * grip, 0))
  end
  -- engine note follows the throttle and speed
  local vol = (self.driven or self.auto) and (0.25 + 0.75 * math.abs(self.throttle)) or 0.05
  e:set_audio_source({ volume = vol, pitch = 0.8 + 0.9 * math.abs(self.throttle) + speed * 0.02 })
  -- the wake: splashes behind the stern, stronger when it goes faster
  self.wake_t = self.wake_t + dt
  if in_water and speed > 1.5 and self.wake_t > 0.12 then
    self.wake_t = 0
    water.ripple(p.x + fwd.x * 2.6, p.z + fwd.z * 2.6, math.min(1.5, speed * 0.12), 3.5)
  end
end

function on_update(self, dt)
  self.speed_kmh = self.entity:velocity():length() * 3.6
end
