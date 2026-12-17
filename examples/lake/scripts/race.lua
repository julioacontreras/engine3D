-- The paper-boat race: 1,000 small red boats are let into the upper river (batches of 50 a
-- second, spread across the channel) and the current carries them to the lake. The finish line
-- is the river mouth. Tracks the leader, the finishers and the clock.
-- Methods: race:script():start(), :stop(). Fields for the HUD: running, spawned, leader (entity),
-- leader_id, remaining (m to the finish for the leader), elapsed, finished, winner, winner_time.
-- Property: count (boats), batch.
local V = require("valley")

local MODEL = "assets/props/paper_boat.glb"

local function river_z(x)
  local path = V.river_path
  if x <= path[1][1] then return path[1][2] end
  for i = 2, #path do
    if x <= path[i][1] then
      local a, b = path[i - 1], path[i]
      return math.lerp(a[2], b[2], (x - a[1]) / (b[1] - a[1]))
    end
  end
  return path[#path][2]
end

function on_start(self)
  self.running, self.spawned, self.boats = false, 0, {}
  self.finished, self.elapsed, self.remaining = 0, 0, 0
  self.count = self.count or 1000
  self.batch = self.batch or 50
  self.start_x = V.river_source.x + 25
  self.finish_x = V.river_mouth.x

  function self:start()
    self:stop()
    self.running, self.spawned, self.boats = true, 0, {}
    self.finished, self.elapsed, self.winner, self.winner_time = 0, 0, nil, nil
    self.leader, self.leader_id = nil, nil
    self.next_batch = 0
    log.info("race: start, " .. self.count .. " paper boats")
  end

  function self:stop()
    for _, b in ipairs(self.boats) do
      if b.e:valid() then b.e:destroy() end
    end
    self.boats = {}
    self.running = false
    self.leader = nil
  end
end

local function spawn_batch(self)
  local n = math.min(self.batch, self.count - self.spawned)
  for i = 1, n do
    local k = self.spawned + 1
    local x = self.start_x + random.range(0, 18)
    local zc = river_z(x)
    local z = zc + random.range(-3, 3)
    local y = (water.height(x, z) or (water.bed(x, z) or 140)) + 0.25
    local e, err = scene.spawn{
      id = "paper_boat_" .. k, tags = { "paper_boat" },
      transform = { position = vec3(x, y, z), rotation = vec3(0, -90 + random.range(-25, 25), 0) },
      mesh_renderer = { model = MODEL },
      rigid_body = { type = "dynamic", mass = 40, linear_damping = 0.4, angular_damping = 3.0,
                     lock_rotation = { "x", "z" } },
      buoyancy = { samples = 1, drag = 2.0, angular_drag = 2.0, volume = 0.16 },
      collider = { shape = "box", size = { 0.6, 0.4, 1.0 }, layer = "custom1", collides_with = { "static" } },
    }
    if e then
      self.spawned = k
      self.boats[#self.boats + 1] = { e = e, n = k, done = false, age = 0 }
    else
      log.error("race: spawn failed: " .. tostring(err))
      self.spawned = self.count
      break
    end
  end
end

function on_update(self, dt)
  if not self.running then return end
  self.elapsed = self.elapsed + dt
  if self.spawned < self.count then
    self.next_batch = self.next_batch - dt
    if self.next_batch <= 0 then
      self.next_batch = 1.0
      spawn_batch(self)
    end
  end
  local best, best_x, best_b = nil, -1e9, nil
  for _, b in ipairs(self.boats) do
    b.age = b.age + dt
    if b.e:valid() and b.age > 0.3 then   -- a new entity's world position is ready after a frame
      local p = b.e:world_position()
      if p.x > best_x and p.y > 20 then best, best_x, best_b = b.e, p.x, b end
      if not b.done and p.x >= self.finish_x then
        b.done = true
        self.finished = self.finished + 1
        if not self.winner then
          self.winner, self.winner_time = b.n, self.elapsed
          log.info(string.format("race: boat #%d wins in %.1f s", b.n, self.elapsed))
        end
      end
    end
  end
  if best ~= self.leader then
    self.leader = best
    self.leader_id = best_b and best_b.n
  end
  self.remaining = math.max(0, self.finish_x - best_x)
  -- over after the whole field has been let in and ~90 s have passed since the start
  if self.elapsed > self.count / self.batch + 90 then
    log.info(string.format("race: over, %d of %d finished", self.finished, self.spawned))
    self:stop()
  end
end
