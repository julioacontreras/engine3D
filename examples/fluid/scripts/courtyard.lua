-- The fluid courtyard (Phase 9d): a sunken pool with a fountain, a wooden bucket of water hanging
-- over it, a spout in the west wall and a plughole. The camera orbits the pool.
--
-- Keys: arrows orbit, W/S zoom; T tips the bucket (again: sets it back up), B drops a block of
-- water into the pool (dam break), Space throws a ball, F fountain on/off, P spout on/off,
-- D opens/closes the plughole, R refills (clears the water, fills the pool again).
-- Property `demo` (true for unattended runs): a timeline that does all of that by itself.

local POOL_MIN, POOL_MAX = vec3(-1.5, -0.6, -1.2), vec3(1.5, -0.27, 1.2)

local function orbit(self)
  local dir = vec3.direction(self.yaw, self.pitch)
  local eye = self.target - dir * self.distance
  self.entity:set_position(eye)
  self.entity:set_rotation(vec3(self.pitch, self.yaw, 0))
end

local function throw_ball(self)
  self.next_ball = self.next_ball % #self.balls + 1
  local ball = self.balls[self.next_ball]
  local dir = vec3.direction(self.yaw, self.pitch + 12)
  ball:set_position(self.entity:position() + dir * 0.6)
  ball:set_velocity(dir * 7.5)
  ball:set_angular_velocity(vec3(0, 0, 0))
end

local function dam_break(self)
  -- A block of water above the pool's south-west corner.
  local n = fluid.spawn_block(vec3(-1.45, 0.0, -1.15), vec3(-0.65, 0.8, -0.35))
  log.info("dam break:", n, "particles")
end

local function refill(self)
  fluid.clear()
  fluid.spawn_block(POOL_MIN, POOL_MAX)
end

function on_start(self)
  self.target = vec3(0, -0.15, 0)
  self.yaw, self.pitch, self.distance = 47, -26, 5.6
  self.balls = scene.entities{ tag = "ball" }
  self.next_ball = 0
  self.pivot = scene.find("bucket_pivot")
  self.tip, self.tip_target = 0, 0
  self.fountain, self.spout, self.drain = true, false, false
  self.t = 0
  self.step = 1
  orbit(self)
end

-- The demo's timeline: seconds -> action.
local DEMO = {
  { 1.0, function(self) dam_break(self) end },
  { 2.5, function(self) self.tip_target = 105 end },
  { 4.0, function(self) throw_ball(self) end },
  { 5.0, function(self) self.spout = true; fluid.set_emitter_enabled("spout", true) end },
  { 6.5, function(self) throw_ball(self) end },
}

function on_update(self, dt)
  self.t = self.t + dt
  if self.demo then
    local e = DEMO[self.step]
    if e and self.t >= e[1] then
      e[2](self)
      self.step = self.step + 1
    end
  end
  -- Camera.
  local turn = (input.key_down("left") and 1 or 0) - (input.key_down("right") and 1 or 0)
  local tilt = (input.key_down("up") and 1 or 0) - (input.key_down("down") and 1 or 0)
  local zoom = (input.key_down("s") and 1 or 0) - (input.key_down("w") and 1 or 0)
  self.yaw = self.yaw + turn * 60 * dt
  self.pitch = math.clamp(self.pitch + tilt * 40 * dt, -80, -5)
  self.distance = math.clamp(self.distance + zoom * 3 * dt, 2.0, 12.0)
  orbit(self)

  -- Actions.
  if input.key_pressed("t") then self.tip_target = self.tip_target > 0 and 0 or 105 end
  if input.key_pressed("b") then dam_break(self) end
  if input.key_pressed("space") then throw_ball(self) end
  if input.key_pressed("f") then
    self.fountain = not self.fountain
    fluid.set_emitter_enabled("fountain", self.fountain)
  end
  if input.key_pressed("p") then
    self.spout = not self.spout
    fluid.set_emitter_enabled("spout", self.spout)
  end
  if input.key_pressed("d") then
    self.drain = not self.drain
    fluid.set_drain_enabled(1, self.drain)
  end
  if input.key_pressed("r") then refill(self) end

  -- The bucket turns about its pivot (kinematic colliders follow and push the water out).
  local speed = 60  -- degrees per second
  local d = self.tip_target - self.tip
  self.tip = self.tip + math.clamp(d, -speed * dt, speed * dt)
  self.pivot:set_rotation(vec3(0, 0, self.tip))

  hud.text(string.format("Water: %d particles (%.2f m3), level %.2f m%s", fluid.count(), fluid.volume(),
                         fluid.fill_level(), fluid.dropped() > 0 and string.format(", %d dropped", fluid.dropped()) or ""))
  hud.text("T tip bucket   B dam break   Space throw ball   F fountain   P spout   D drain   R refill   arrows/W/S camera")
end
