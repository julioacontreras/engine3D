-- A plasma bolt fired by the drone: breaks what it hits if it is destructible, then vanishes.

function on_start(self)
  self.life = 3
end

function on_update(self, dt)
  self.life = self.life - dt
  if self.life <= 0 then self.entity:destroy() end
end

function on_collision(self, other, info)
  if self.done then return end
  self.done = true
  local dir = self.entity:velocity():normalized()
  effects.spawn("builtin:magic_impact", info.point, { tint = vec3(0.35, 0.7, 1.0), scale = 0.9, intensity = 2 })
  audio.play("assets/sounds/impact.wav", { position = info.point, volume = 0.9, pitch = 1.25 })
  if other and other:valid() and other:has_component("destructible") and destructible.available()
      and not destructible.is_fractured(other) and not destructible.is_pending(other) then
    if destructible.fracture(other, info.point, dir * 900) then
      audio.play("assets/sounds/debris.wav", { position = info.point, volume = 1.0 })
    end
  end
  self.entity:destroy()
end
