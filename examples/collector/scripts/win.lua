-- Win scene: a slow, calm sweep along the atrium and the final time. R or gamepad A
-- (south) plays again. Properties: turn_degrees_per_second, sway.
-- scene.data() holds what game.lua passed to scene.load: final_time and bottles.

local function clock(t) return string.format("%d:%04.1f", math.floor(t / 60), t % 60) end

function on_start(self)
  input.set_mouse_captured(false)
  self.result = scene.data()
  self.base_yaw = self.entity:rotation().y
  self.base = self.entity:position()
end

function on_update(self, dt)
  self.yaw = self.base_yaw - 18 * math.sin(time.elapsed() * self.turn_degrees_per_second / 30)
  self.entity:set_rotation(vec3(-4, self.yaw, 0))
  self.entity:set_position(vec3(self.base.x, self.base.y + 0.15 * math.sin(time.elapsed() * 0.5), self.base.z))
  if self.result.final_time then
    hud.text("All", self.result.bottles, "bottles collected in", clock(self.result.final_time))
  else
    hud.text("All bottles collected!")
  end
  hud.text("Press R (or gamepad A) to play again")
  if input.key_pressed("r") or input.gamepad_pressed("south") then scene.load("scenes/main.json") end
end
