-- Win scene: a slow, calm sweep along the atrium, magic bursts and the final time. R or gamepad A
-- (south) plays again. Properties: turn_degrees_per_second, sway.
-- scene.data() holds what game.lua passed to scene.load: final_time and bottles.

local function clock(t)
  local tenths = math.floor(t * 10 + 0.5)  -- round first, so 59.97 s reads 1:00.0, not 0:60.0
  return string.format("%d:%04.1f", math.floor(tenths / 600), (tenths % 600) / 10)
end

function on_start(self)
  input.set_mouse_captured(false)
  self.result = scene.data()
  self.base_yaw = self.entity:rotation().y
  self.base = self.entity:position()
  -- Magic bursts over the atrium: a first volley, then one every second or so.
  local function burst()
    local at = vec3(random.range(-4.5, 1), random.range(1.3, 3.2), random.range(-2.2, 2.2))
    effects.spawn("effects/win_magic.json", at, { scale = 1.6, tint = vec3(random.range(0.6, 1), random.range(0.6, 1), 1) })
  end
  for i = 0, 3 do timer.after(0.2 + i * 0.3, burst) end
  timer.every(1.1, burst)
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
