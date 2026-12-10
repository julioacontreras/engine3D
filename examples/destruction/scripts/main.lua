-- The destruction courtyard (Phase 11): walls and pillars made of Voronoi pieces. The camera is a
-- free first-person view with the cannon.
--
-- Keys: WASD move, mouse look, left click (or Space) fires a cannonball, E detonates everything
-- that is still whole (a scripted break: the back wall only breaks this way), R restores the
-- courtyard (pieces removed, intact models back).
-- The two side walls have `impact_fracture`: a hit cuts them again around the point on a worker
-- (smaller pieces where the ball struck); they break a few frames after the hit, under the dust.
-- Property `demo` (true for unattended runs): a timeline that fires, detonates and restores.
-- Sound: cannonballs thud on hard hits (scripts/ball.lua), a wall or pillar that breaks plays a
-- debris clatter at its position (below), and wind plays in the background (the scene's ambience).

local SPEED = 5.0
local MUZZLE_SPEED = 28.0

local function fire(self)
  self.next_ball = self.next_ball % #self.balls + 1
  local ball = self.balls[self.next_ball]
  local dir = vec3.direction(self.yaw, self.pitch)
  ball:set_position(self.entity:position() + dir * 1.0)
  ball:set_velocity(dir * MUZZLE_SPEED)
  ball:set_angular_velocity(vec3(0, 0, 0))
end

-- Breaks every destructible that is whole, pushing the pieces away from `center`.
local function detonate(self, center)
  local count = 0
  for _, e in ipairs(self.targets) do
    if e:valid() and e:has_component("destructible") and not destructible.is_fractured(e)
        and not destructible.is_pending(e) then
      local p = e:world_position()
      local out = p - center
      out.y = math.max(out.y, 0.3)
      if e:fracture(p, out:normalized() * 90) then count = count + 1 end
    end
  end
  return count
end

local function restore(self)
  for _, e in ipairs(self.targets) do
    if e:valid() then destructible.restore(e) end
  end
end

function on_start(self)
  self.yaw, self.pitch = 0, -3
  self.balls = scene.entities{ tag = "ball" }
  self.targets = scene.entities{ tag = "destructible" }
  self.next_ball = 0
  self.was_broken = {} -- per target: broken at the last update (a new break plays the debris sound)
  self.t, self.step = 0, 1
  -- Without the destruction system (an older build) destructible.* raises: the courtyard is then
  -- just a shooting range and the script says so instead of failing every frame.
  self.system = destructible.available()
  if not self.system then log.warn("destruction: no destruction system in this build; walls will not break") end
  input.set_mouse_captured(true)
  self.entity:set_rotation(vec3(self.pitch, self.yaw, 0))
end

local DEMO = {
  { 1.0, function(self) self.yaw, self.pitch = 20, 1; fire(self) end },
  { 2.0, function(self) detonate(self, vec3(0, 0, 12)) end },
  { 6.0, function(self) restore(self) end },
}

function on_update(self, dt)
  self.t = self.t + dt
  if self.demo then
    local e = self.system and DEMO[self.step]
    if e and self.t >= e[1] then
      e[2](self)
      self.step = self.step + 1
    end
  end

  local dx, dy = input.mouse_delta()
  self.yaw = self.yaw - dx * 0.1
  self.pitch = math.clamp(self.pitch - dy * 0.1, -80, 80)
  local forward = (input.key_down("w") and 1 or 0) - (input.key_down("s") and 1 or 0)
  local strafe = (input.key_down("d") and 1 or 0) - (input.key_down("a") and 1 or 0)
  local move = vec3.direction(self.yaw, 0) * forward + vec3.direction(self.yaw - 90, 0) * strafe
  if move:length() > 1 then move = move:normalized() end
  self.entity:translate(move * SPEED * dt)
  self.entity:set_rotation(vec3(self.pitch, self.yaw, 0))

  if input.mouse_pressed("left") or input.key_pressed("space") then fire(self) end
  if not self.system then
    hud.text("No destruction system in this build. Click/Space fires.")
    return
  end
  if input.key_pressed("e") then
    local n = detonate(self, self.entity:position())
    log.info("detonated", n, "pieces of the courtyard")
  end
  if input.key_pressed("r") then restore(self) end

  local whole, breaking, broken = 0, 0, 0
  for i, e in ipairs(self.targets) do
    local is_broken = destructible.is_fractured(e)
    if is_broken then
      broken = broken + 1
    elseif destructible.is_pending(e) then
      breaking = breaking + 1
    else
      whole = whole + 1
    end
    if is_broken and not self.was_broken[i] and audio.available() then
      audio.play("assets/sounds/debris.wav", { position = e:world_position(), volume = 1.2, min_distance = 3, max_distance = 80 })
    end
    self.was_broken[i] = is_broken
  end
  hud.text(string.format("%d whole, %d breaking, %d broken", whole, breaking, broken))
  hud.text("WASD move   mouse look   click/Space fire   E detonate   R restore")
end
