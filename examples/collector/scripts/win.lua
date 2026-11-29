-- Win scene: a slow, calm sweep along the atrium. R or gamepad A (south) plays again.
-- Properties: turn_degrees_per_second, sway.

function on_start(self)
  input.set_mouse_captured(false)
  self.base_yaw = self.entity:rotation().y
  self.base = self.entity:position()
end

function on_update(self, dt)
  self.yaw = self.base_yaw - 18 * math.sin(time.elapsed() * self.turn_degrees_per_second / 30)
  self.entity:set_rotation(vec3(-4, self.yaw, 0))
  self.entity:set_position(vec3(self.base.x, self.base.y + 0.15 * math.sin(time.elapsed() * 0.5), self.base.z))
  hud.text("All bottles collected!")
  hud.text("Press R (or gamepad A) to play again")
  if input.key_pressed("r") or input.gamepad_pressed("south") then scene.load("scenes/main.json") end
end
