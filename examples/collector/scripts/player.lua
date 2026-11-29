-- First-person player: a physics character (the "character" component) with the camera on
-- its child "eye". Mouse look, WASD, Shift to run, Space to jump; gamepad: left stick moves,
-- right stick looks, left trigger or left shoulder runs, A (south) jumps.
-- Walls, columns and steps are physical: the character walks along the floor, climbs steps,
-- falls and jumps. Yaw turns this entity, pitch turns the eye.
-- Properties: move_speed, run_multiplier, look_speed, jump_speed,
-- autoplay (debug only: walks to the nearest bottle by itself; keep false).

local function deadzone(v) return math.abs(v) < 0.15 and 0 or v end

function on_start(self)
  self.eye = scene.find("eye")
  self.yaw = self.entity:rotation().y
  self.pitch = self.eye:rotation().x
  input.set_mouse_captured(true)
end

local function autoplay_dir(self)
  local pos = self.entity:world_position()
  local best, best_d
  for _, b in ipairs(scene.entities{ tag = "collectible" }) do
    local d = b:world_position():distance(pos)
    if not best_d or d < best_d then best, best_d = b, d end
  end
  if not best then return nil end
  local to = best:world_position() - self.eye:world_position()
  local yaw, pitch = vec3.yaw_pitch(to)
  self.yaw, self.pitch = yaw, pitch * 0.5
  return vec3.direction(yaw, 0)
end

function on_update(self, dt)
  local dir
  if self.autoplay then
    dir = autoplay_dir(self) or vec3.zero
  else
    -- moving the mouse right (dx > 0) turns right, which is a smaller yaw
    local dx, dy = input.mouse_delta()
    local rx, ry = deadzone(input.gamepad_axis("right_x")), deadzone(input.gamepad_axis("right_y"))
    self.yaw = self.yaw - dx * self.look_speed - rx * 120 * dt
    self.pitch = math.clamp(self.pitch - dy * self.look_speed - ry * 90 * dt, -89, 89)
    local forward = (input.key_down("w") and 1 or 0) - (input.key_down("s") and 1 or 0) - deadzone(input.gamepad_axis("left_y"))
    local strafe = (input.key_down("d") and 1 or 0) - (input.key_down("a") and 1 or 0) + deadzone(input.gamepad_axis("left_x"))
    dir = vec3.direction(self.yaw, 0) * forward + vec3.direction(self.yaw - 90, 0) * strafe
    if dir:length() > 1 then dir = dir:normalized() end
    if input.key_pressed("space") or input.gamepad_pressed("south") then
      self.entity:jump(self.jump_speed)  -- only when standing on the ground
    end
  end
  self.entity:set_rotation(vec3(0, self.yaw, 0))
  self.eye:set_rotation(vec3(self.pitch, 0, 0))

  local running = input.key_down("shift") or input.gamepad_axis("left_trigger") > 0.3 or input.gamepad_down("left_shoulder")
  local speed = self.move_speed * ((running or self.autoplay) and self.run_multiplier or 1)
  self.entity:set_walk_velocity(dir * speed)
end
