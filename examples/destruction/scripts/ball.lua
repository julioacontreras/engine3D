-- A cannonball: a thud on every hard hit, louder and deeper the faster it hits. on_collision's
-- info.speed is how fast the two bodies approached (m/s); info.point is where they touched.

function on_start(self)
  self.last_hit = -1
end

function on_collision(self, other, info)
  if info.speed < 1.5 or not audio.available() then return end
  if time.elapsed() - self.last_hit < 0.08 then return end -- no rattle while it bounces and rolls
  self.last_hit = time.elapsed()
  local strength = math.min(info.speed / 20, 1)
  audio.play("assets/sounds/impact.wav", {
    position = info.point,
    volume = 0.3 + 0.9 * strength,
    pitch = 1.15 - 0.3 * strength + random.range(-0.05, 0.05),
    min_distance = 2,
    max_distance = 60,
  })
end
