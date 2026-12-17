-- The whirlpool close-up (scenes/spillway.json): Escape or Backspace go back to the whole valley.
function on_update(self, dt)
  hud.text("Spillway close-up  -  Backspace: back to the reservoir")
  if input.key_pressed("backspace") then scene.load("scenes/main.json") end
end
