-- A floating, spinning, bobbing bottle with a trigger sphere (its collider). When the player
-- walks into the trigger it is collected: it shrinks quickly, bursts into sparks, tells "game" and is destroyed.
-- Properties: spin_degrees_per_second, bob_height.

function on_start(self)
  self.base = self.entity:position()
  self.base_scale = self.entity:scale().x
  self.phase = random.range(0, 2 * math.pi)
  self.shrink = nil -- seconds left of the collect animation
end

function on_trigger_enter(self, other)
  if self.shrink or other:id() ~= "player" then return end
  self.shrink = 0.25
  self.entity:remove_tag("collectible")
  effects.spawn("effects/pickup_burst.json", self.entity:world_position())
  -- A chime at the bottle (spatial), slightly different every time.
  if audio.available() then
    audio.play("assets/sounds/pickup.wav", { position = self.entity:world_position(), pitch = random.range(0.95, 1.08) })
  end
  scene.send("game", "collected", { id = self.id })
end

function on_update(self, dt)
  if self.shrink then
    self.shrink = self.shrink - dt
    local t = math.max(self.shrink, 0) / 0.25
    self.entity:set_scale(self.base_scale * t)
    self.entity:rotate(vec3.up, 600 * dt)
    self.entity:translate(vec3.up * 2 * dt)
    if self.shrink <= 0 then self.entity:destroy() end
    return
  end
  self.entity:rotate(vec3.up, self.spin_degrees_per_second * dt)
  self.entity:set_position(vec3(self.base.x, self.base.y + self.bob_height * math.sin(time.elapsed() * 1.8 + self.phase), self.base.z))
end
