-- Keeps the score and the clock, shows the HUD, and ends the game.
-- Properties: win_message_seconds.

function on_start(self)
  self.total = #scene.entities{ tag = "collectible" }
  self.collected = 0
  self.won = false
  self.final_time = 0
  log.info("bottles in the atrium:", self.total)
end

function on_message(self, name, payload)
  if name == "collected" and not self.won then
    self.collected = self.collected + 1
    log.info("collected", payload.id, self.collected, "/", self.total, "at", time.elapsed())
    if self.collected >= self.total then
      self.won = true
      self.final_time = time.elapsed()
      log.info("all collected, final time", self.final_time)
      if audio.available() then audio.play("assets/sounds/win.wav", { volume = 0.9 }) end
      -- The win scene shows the result: scene.load hands it a copy of this table (scene.data()).
      local result = { final_time = self.final_time, bottles = self.total }
      timer.after(self.win_message_seconds, function() scene.load("scenes/win.json", result) end)
    end
  end
end

local function clock(t)
  local tenths = math.floor(t * 10 + 0.5)  -- round first, so 59.97 s reads 1:00.0, not 0:60.0
  return string.format("%d:%04.1f", math.floor(tenths / 600), (tenths % 600) / 10)
end

function on_update(self, dt)
  if self.won then
    hud.text("You win!  All ", self.total, " bottles in ", clock(self.final_time))
  else
    hud.text("Bottles: ", self.collected, "/", self.total, "     Time: ", clock(time.elapsed()))
  end
end
