# scripting

Gameplay scripting in Lua 5.4, with sol2 bindings. The Lua and sol2 types stay in this folder.
`ScriptHost.h` is the only public header, and it has no Lua types.

| Path | What |
|---|---|
| `ScriptHost.h/.cpp` | One sandboxed Lua state per scene: lifecycle, error policy, `require`, hot reload. |
| `ScriptHostImpl.h` | Internal state that the binding files share (sol2 types). |
| `bindings/Bindings.h` | Internal: the `bind_*` functions, `LuaEntity`, and the conversions between Lua values and `PropertyValue`. |
| `bindings/<Area>.cpp` | One file for each API area: `Log`, `Math`, `Time`, `Input`, `Entity`, `Components` (components and tags), `Scene`, `Messages` (`entity:script()`, `scene.send`), `Timer`, `Random`, `Hud`, `Physics` (`physics.*`, entity physics methods), `Effects` (`effects.*`, entity effect methods, `scene.set_wind`), `Animation` (entity animation methods), `Terrain` (`terrain.*`), `Ocean` (`ocean.*`), `Water` (`water.*`, `ocean.set_sea_level`, `ocean.set_look`), `Wind` (`wind.*`). |

The `GameSession` (`engine/runtime/`) owns the host. A new host is created for each scene.

## Writing a script

Attach a script to an entity in the scene file:

```json
{ "id": "bottle", "mesh_renderer": { "model": "assets/WaterBottle/WaterBottle.glb" },
  "script": { "path": "scripts/rotate.lua", "properties": { "degrees_per_second": 45 } } }
```

```lua
-- scripts/rotate.lua
function on_start(self)
  self.axis = vec3(0, 1, 0)
end

function on_update(self, dt)
  self.entity:rotate(self.axis, self.degrees_per_second * dt)
end
```

### Lifecycle

Each callback is optional. Each entity with a script gets its own instance of the script:
its own globals and its own `self`.

| Callback | When |
|---|---|
| `on_start(self)` | Once, before the first step or update of the instance. It also runs for entities spawned during play, and again after a hot reload of the script. When several scripts start in the same frame (the scene load), every one of them is built first and then `on_start` runs for each in scene-file order, so `other:script()` already works in `on_start` (the other script's `on_start` may not have run yet). |
| `on_fixed_update(self, dt)` | For every fixed simulation step (60 Hz, `FixedTimestep`). A frame can have 0 to 8 steps. `dt` is the step length. Use it for simulation, and later for physics. |
| `on_update(self, dt)` | Once per frame. `dt` is the frame time in seconds, limited to 100 ms after a hitch. |
| `on_message(self, name, payload, sender)` | When another script calls `scene.send` or `scene.broadcast` for this entity (see "Messages"). |
| `on_destroy(self)` | When the entity is destroyed or the scene unloads (scene switch, reload, quit). |
| `on_collision(self, other, info)`, `on_collision_end(self, other)` | Physics: this entity started or stopped touching `other` (see "Physics"). |
| `on_trigger_enter(self, other)`, `on_trigger_exit(self, other)` | Physics: a trigger and a body or character started or stopped overlapping (see "Physics"). |
| `on_animation_event(self, event, clip)` | The entity's animator: `event` is `"loop"` (the current clip wrapped around) or `"end"` (a non-looping clip reached its end); `clip` is the clip's name (see "Animation"). |

The order of one frame: hot reload and scene switch, then `on_start` for new instances,
then the fixed steps (each: `on_fixed_update`, the physics step, the physics callbacks), then
the physics interpolation (bodies move to where they are drawn this frame), then the timers, then `on_update` (every instance, in scene-file order),
then the queued messages (`on_message`), then the end-of-frame destruction (`on_destroy`), then
the animation (and `on_animation_event`), then the world transforms, then rendering.

A script can also return a table of callbacks (`return { on_update = function(self, dt) ... end }`).
The engine then uses that table instead of the script's globals.

### `self`

- `self.entity`: the entity (see below). `self.id`: its id string.
- Each key in `properties` in the scene file: arrays become Lua sequences (`self.axis[1]`),
  objects become tables. Whole numbers become Lua integers (`"total": 10` gives `10`, which
  prints as `10` and not `10.0`); other numbers are floats. `vec3(self.axis)` turns a
  3-element array into a vector.
- Your own state: `self.score = 0`. It lasts until the script reloads.

`entity` and `id` are reserved names. Do not use them as property names.

## API reference

Everything a script can use is here. Names are `snake_case`. Methods on entities use `:`
(`e:position()`), functions in tables use `.` (`scene.find("x")`). `[x]` marks an optional
argument. "Error" means a Lua error that names the problem; see "Errors never stop the engine".

Units: metres, right-handed, +Y up, an entity faces its local -Z. Angles are degrees.
Rotation is `vec3(pitch, yaw, roll)`: yaw turns about +Y (positive turns left: -Z toward -X),
pitch about X (positive looks up). Time is in seconds.

### Modules at a glance

| Module | Functions |
|---|---|
| `entity` values | transform, hierarchy, components, tags, `script()` |
| `scene` | `name`, `find`, `find_by_name`, `entities`, `spawn`, `destroy`, `load`, `send`, `broadcast` |
| `vec3`, `math` | vectors and math helpers |
| `random` | `seed`, `range`, `int`, `chance`, `pick` |
| `input` | keyboard, mouse, gamepad |
| `time` | `delta`, `fixed_delta`, `elapsed`, `frame` |
| `timer` | `after`, `every` |
| `hud` | `text` |
| `log`, `print` | logging |
| `physics` | `raycast`, `sphere_cast`, `gravity`, `set_gravity`, `layers`; entity methods for velocity, forces and characters |
| `effects` | `spawn`; entity methods `play`, `stop`, `emit`, `set_effect_rate`, `set_effect_tint`, `set_effect_intensity`, `effect_playing`; `scene.set_wind` |
| `terrain` | `exists`, `height`, `normal`, `contains`, `size`, `center` |
| `ocean` | `exists`, `height`, `normal`, `velocity`, `sea_level`, `set_sea_level`, `wind`, `set_wind`, `set_waves`, `set_look` |
| `water` | `exists`, `height`, `depth`, `velocity`, `wet`, `wetness`, `bed`, `volume`, `stats`, `source`, `set_source`, `drain`, `set_drain`, `set_rain`, `rain`, `fill_to`, `filling`, `add`, `ripple`, `raycast`, `set_look`, `set_wind`, `wind` |
| `fluid` | `exists`, `count`, `capacity`, `dropped`, `volume`, `fill_level`, `bounds`, `spawn_block`, `impulse`, `clear`, `emitter_count`, `emitter_rate`, `full_rate`, `set_emitter_rate`, `emitter_enabled`, `set_emitter_enabled`, `set_drain_enabled` |
| `wind` | `speed`, `set_speed`, `direction`, `set_direction`, `gusts`, `set_gusts`, `turbulence`, `set_turbulence`, `set`, `velocity`, `at`, `gust` |
| `light_probes` | `exists`, `enabled`, `set_enabled`, `intensity`, `set_intensity`, `update_rate`, `set_update_rate`, `update` |
| `reflection_probe` | `count`, `update` |
| `exposure` | `auto`, `set_auto`, `offset`, `set_offset`, `adaptation` |
| `lightmaps` | `exists`, `enabled`, `set_enabled`, `intensity`, `set_intensity` |
| `destructible` | `available`, `fracture`, `is_fractured`, `is_pending`, `chunk_count`, `restore`; entity method `fracture` |
| `audio` | `available`, `has_device`, `play`, `stop_all`, `set_bus_volume`, `bus_volume`, `pause_all`, `resume_all`, `paused`; sound values `stop`, `is_playing`, `set_volume`, `set_pitch`, `set_position`; entity methods `play_sound`, `stop_sound`, `sound_playing`, `audio_source`, `set_audio_source`, `has_audio_source` |
| animation | entity methods `play_animation`, `cross_fade`, `stop_animation`, `set_animation_speed`, `set_anim_param`, `anim_trigger`, `set_anim_state`, `anim_state`, `anim_clip`, `anim_time`, ...; callback `on_animation_event` |
| `require` | modules from `scripts/` |

### Entities

An entity value comes from `self.entity`, `scene.find`, `scene.spawn`, `scene.entities`,
`e:parent()` and so on. It stays safe after the entity is destroyed: `e:valid()` tells, and any
other method (except `id()`) is then an error. `e1 == e2` compares entities, and `tostring(e)`
gives `entity("id")`.

#### Identity

| Method | Returns | Notes |
|---|---|---|
| `e:id()` | string | The scene file's `"id"`. Works on destroyed entities too. |
| `e:name()` | string or nil | The scene file's `"name"`. |
| `e:valid()` | boolean | False once the entity is destroyed (or marked for destruction this frame). |

```lua
log.info(self.entity:id(), self.entity:name(), self.entity:valid())
```

#### Transform

Local values are relative to the parent. World values are as of the start of the frame: the
transforms are recomputed once per frame, after `on_update`, so a `set_position` in this frame
shows in `world_position()` only in the next frame.

| Method | Returns | Notes |
|---|---|---|
| `e:position()` | vec3 | Local position. |
| `e:set_position(v)` | | `v`: vec3. |
| `e:rotation()` | vec3 | Local Euler degrees `(pitch, yaw, roll)`. |
| `e:set_rotation(v)` | | `v`: vec3 of degrees. Applied as yaw, then pitch, then roll. |
| `e:scale()` | vec3 | Local scale. |
| `e:set_scale(v)` | | `v`: vec3 or a number (uniform). |
| `e:translate(v)` | | Adds `v` to the position (in the parent's space). |
| `e:rotate(axis, degrees)` | | Rotates about a local axis (a non-zero vec3, for example `vec3.up`). |
| `e:world_position()` | vec3 | World position. |
| `e:forward()`, `e:right()`, `e:up()` | vec3 | Unit vectors in world space (`forward()` is world -Z of the entity). |
| `e:parent()` | entity or nil | |
| `e:set_parent(p)` | | `p`: entity or nil (top level). The local transform is kept. Error if it makes a cycle. |
| `e:destroy()` | | Destroys the entity and its children at the end of the frame. Harmless if already destroyed. |

```lua
self.entity:set_position(self.entity:position() + vec3.up * 2 * dt)
self.entity:rotate(vec3.up, 90 * dt)
```

#### Components

Which components an entity has (an entity always has a transform):

| Method | Returns |
|---|---|
| `e:has_mesh_renderer()`, `e:has_camera()`, `e:has_light()`, `e:has_script()`, `e:has_environment()`, `e:has_particles()`, `e:has_animator()` | boolean |
| `e:has_component(name)` | boolean. `name`: `"mesh_renderer"`, `"camera"`, `"light"`, `"script"`, `"environment"`, `"particles"`, `"animator"`, or a physics component (`"rigid_body"`, `"collider"`, `"character"`), or `"terrain"`, `"ocean"`, `"buoyancy"`, `"fluid"`, `"light_probes"`, `"reflection_probe"`, `"lightmaps"`, `"destructible"`. Error for another name. |

Mesh renderer (error if the entity has none; check with `has_mesh_renderer()`):

| Method | Notes |
|---|---|
| `e:visible()` / `e:set_visible(b)` | `mesh_renderer.visible`. A hidden entity is not drawn; its model stays loaded. |
| `e:casts_shadows()` / `e:set_casts_shadows(b)` | `mesh_renderer.casts_shadows`. |

Light (error if the entity has no light):

| Method | Notes |
|---|---|
| `e:light_color()` / `e:set_light_color(c)` | `c`: vec3 of linear r, g, b, each 0 or more. Error otherwise. |
| `e:light_intensity()` / `e:set_light_intensity(n)` | `n >= 0`. Lux for directional lights, candela for point and spot. |
| `e:light_range()` / `e:set_light_range(n)` | Metres, `n >= 0` (0 = infinite). |
| `e:light_enabled()` / `e:set_light_enabled(b)` | `light.enabled` (default true). A disabled light is not used. |
| `e:light_casts_shadows()` / `e:set_light_casts_shadows(b)` | `light.casts_shadows` (default true). Point and spot lights cast shadows too, within the renderer's budget of 8 lights at once. |

Changing the sun's intensity during play makes the scene brighter or darker against the
exposure that was set when the scene loaded (`docs/scene-format.md`, "Light units and exposure").

Camera (error if the entity has no camera):

| Method | Notes |
|---|---|
| `e:fov()` / `e:set_fov(degrees)` | Vertical field of view, in [1, 179]. Error otherwise. |
| `e:camera_active()` / `e:set_camera_active(b)` | `camera.active`. The active camera that is first in the scene file is the view. |

```lua
local lamp = scene.find("lamp")
if lamp:has_light() then lamp:set_light_color(vec3(1, 0.2, 0.2)) end
scene.find("camera"):set_fov(math.lerp(60, 90, speed_fraction))
self.entity:set_visible(false)
```

Not available from Lua: changing the model of a mesh renderer, adding or removing components
(`scene.spawn` creates entities with components from a table).

#### Tags

Tags are strings in the entity's `"tags"` list in the scene file (`docs/scene-format.md`).

| Method | Returns | Notes |
|---|---|---|
| `e:tags()` | list of strings | A new table each call. |
| `e:has_tag(tag)` | boolean | |
| `e:add_tag(tag)` | | Not empty; adding a tag twice does nothing. |
| `e:remove_tag(tag)` | | Harmless if the entity does not have it. |

#### Other scripts: `e:script()`

`e:script()` returns the `self` table of the entity's script, or `nil` if the entity has no script
or the script has not been built yet. You can read and write its fields (`e:script().score`) and
call functions stored in it. It works on the entity's own script too (`self.entity:script() == self`).

```lua
local player = scene.find("player"):script()
if player and player.health < 10 then ... end
```

### Scene: `scene.*`

| Function | Returns | Notes |
|---|---|---|
| `scene.name()` | string | The scene file's `"name"` (may be empty). |
| `scene.find(id)` | entity or nil | By `"id"`. |
| `scene.find_by_name(name)` | entity or nil | The first entity (in creation order) with that `"name"`. |
| `scene.entities([filter])` | list of entities | In scene-file order; entities marked for destruction are left out. `filter` is a table whose keys are all optional and must all match: `id_prefix` (the id starts with it), `name_prefix`, `tag`. An unknown key or a non-string value is an error. A new table is built on every call: call it once in `on_start` and keep the list (check `e:valid()` when you use it later). |
| `scene.spawn(desc)` | entity, or `nil, message` | Creates an entity from a table in the same form as an entity in a scene file (see `docs/scene-format.md`; `tags` and `light.enabled` work too). `vec3` values and entities are accepted where the file has `[x, y, z]` and ids. `"id"` is optional (one is generated). A `mesh_renderer.model` must already be used by an entity in the scene file: models load with the scene (in the background), not during play. Add a hidden entity (`"visible": false`) to the scene to preload a model you spawn later. The new entity's world transform is ready at the end of the frame, and its script starts at the beginning of the next update. |
| `scene.destroy(e)` | | The same as `e:destroy()`. |
| `scene.load(path, [data])` | | Loads the scene file `path` (relative to the simulation folder) in the background and switches to it at a frame boundary once its models and environment are ready. Until then the current scene keeps running and drawing (show a "Loading..." text with `scene.loading()`). If the file does not parse, the current scene keeps running. A new scene gets new script instances: all `self` state, timers and queued messages of the old one are gone; pass what the next scene needs in `data`. `data` is a table of plain values: `nil`, booleans, numbers, strings and tables of those (a list with keys 1..n, or string keys only). It is copied when `scene.load` is called (later changes to your table do not travel); functions, `vec3`, entities and tables that contain themselves are errors. A second `scene.load` before the first finished replaces it. |
| `scene.data()` | table | The `data` that the `scene.load` which started this scene passed; an empty table if none (the start scene, or `scene.load(path)` without data). The same table on every call. A hot reload of the scene file starts it again with the same data. Whole numbers come back as integers. |
| `scene.loading()` | boolean | True while a `scene.load` is loading in the background. |
| `scene.load_progress()` | number | Progress of the pending `scene.load`, 0 to 1 (1 when nothing loads). For loading screens. |
| `scene.send(target, name, [payload])` | boolean | See "Messages". |
| `scene.broadcast(name, [payload])` | | See "Messages". |
| `scene.set_wind(v)` | | `v`: vec3, the world-space wind velocity in m/s that particles follow (by each emitter's `wind` factor). Since Phase 9c it sets the scene's wind field's mean wind (direction, speed, updraft; `wind.*` has the rest); `scene.wind()` returns the mean wind as a vec3. The scene starts with its `wind` component or `environment.wind`. |
| `scene.wind()` | vec3 | The current wind. |

```lua
-- Carry the result to the next scene, and show it there.
scene.load("scenes/win.json", { final_time = time.elapsed(), bottles = 12 })
-- scripts/win.lua
function on_start(self) self.result = scene.data() end
function on_update(self, dt) hud.text("Time:", self.result.final_time) end

local coins = scene.entities{ tag = "coin" }
local bullet, err = scene.spawn{
  id = "bullet_" .. n, tags = { "bullet" },
  transform = { position = self.entity:world_position(), scale = 0.2 },
  mesh_renderer = { model = "assets/Ball/Ball.glb" },
  script = { path = "scripts/bullet.lua", properties = { speed = 20 } },
}
if not bullet then log.error("spawn failed:", err) end
```

### Messages

Scripts talk to each other with messages, or by reading each other's `self` (`e:script()`).

- `scene.send(target, name, [payload])`: `target` is an entity or an id string; `name` a string;
  `payload` any value. Returns `true` if the target exists, `false` if it does not (nothing
  happens then). The target script's `on_message(self, name, payload, sender)` runs.
- `scene.broadcast(name, [payload])`: the same for every script in the scene, the sender's included.
- `sender` is the entity whose script sent the message (or nil). It may have destroyed itself
  right after sending (a collected coin): then `sender:valid()` is false and only `sender:id()`
  works.

Messages are not delivered inside the call. They are queued and delivered after every
`on_update` of the frame, in the order they were sent. A message sent while delivering is
delivered in the same pass (at most 1000 per frame, so a message loop cannot hang the simulation;
the log warns and the rest waits for the next frame). A message for an entity that is gone, or
for a script without `on_message`, is dropped without an error. Table payloads are passed by
reference, not copied.

```lua
-- scripts/coin.lua
function on_update(self, dt)
  local d = self.entity:world_position():distance(scene.find("player"):world_position())
  if d < 1 then
    scene.send("game", "coin_collected", { value = self.value })
    self.entity:destroy()
  end
end

-- scripts/game.lua
function on_message(self, name, payload, sender)
  if name == "coin_collected" then self.score = self.score + payload.value end
end
```

### Timers: `timer.*`

| Function | Returns | Notes |
|---|---|---|
| `timer.after(seconds, fn)` | handle | Calls `fn()` once after `seconds` (0 or more). |
| `timer.every(seconds, fn)` | handle | Calls `fn()` every `seconds` (more than 0), at most once per frame. |
| `handle:cancel()` | | Stops the timer. Harmless if it already ended or was cancelled. |
| `handle:active()` | boolean | True until a one-shot timer ran or the timer was cancelled. |

Timers are owned by the script instance that made them (call them from `on_start`, `on_update`,
another callback, or the script's top level). They are cancelled when the entity is destroyed,
when the script reloads and when an error disables the instance. Calling `timer.*` outside a script
is an error. `fn` gets no arguments (keep `self` as an upvalue). Timers run at the start of the
frame's update, before `on_update`. Time is simulation time (`time.elapsed()`): it advances with the
frames. A timer made inside a timer callback with `seconds = 0` runs in the next frame. An error in
`fn` disables the instance, like an error in `on_update`.

```lua
function on_start(self)
  self.blink = timer.every(0.5, function() self.entity:set_visible(not self.entity:visible()) end)
  timer.after(10, function() self.blink:cancel(); scene.load("scenes/win.json") end)
end
```

### Math: `vec3`, `math`

`vec3` is a value type (a 3D vector). Operations make new values.

| Expression | Meaning |
|---|---|
| `vec3(x, y, z)`, `vec3(s)`, `vec3()` | Vector; `vec3(s)` has all components `s`; `vec3()` is zero. |
| `vec3({x, y, z})`, `vec3({x = 1, y = 2, z = 3})` | From a table (also from a scene property array: `vec3(self.axis)`). Error if a component is missing. |
| `vec3.zero`, `vec3.one`, `vec3.up`, `vec3.forward`, `vec3.right` | Constants (0,0,0), (1,1,1), (0,1,0), (0,0,-1), (1,0,0). Each read gives a new value; the constants cannot be changed. |
| `v.x`, `v.y`, `v.z` | Fields, read and write. |
| `a + b`, `a - b`, `-a`, `a * s`, `s * a`, `a / s`, `a * b` (component-wise), `a == b`, `tostring(a)` | Arithmetic; `s` is a number. |
| `v:length()`, `v:normalized()` | Length; unit vector (zero stays zero). |
| `v:dot(w)`, `v:cross(w)` | Dot and cross product. |
| `v:lerp(w, t)`, `vec3.lerp(a, b, t)` | Linear interpolation (`t` is not limited to 0..1). |
| `v:distance(w)`, `vec3.distance(a, b)` | Distance. |
| `vec3.direction(yaw, pitch)` | Unit vector that an entity with rotation `vec3(pitch, yaw, 0)` faces. `direction(0, 0)` is -Z; yaw 90 gives -X. |
| `vec3.yaw_pitch(dir)` | `yaw, pitch` in degrees of a direction (the reverse of `direction`). |

Additions to Lua's `math` (the rest of `math` is available as in Lua):

| Function | Returns |
|---|---|
| `math.clamp(x, lo, hi)` | `x` limited to `[lo, hi]`. Error if `lo > hi`. |
| `math.lerp(a, b, t)` | `a + (b - a) * t`. |
| `math.sign(x)` | -1, 0 or 1. |
| `math.round(x)` | The nearest whole number (halves round up), as an integer. |

```lua
local forward = vec3.direction(self.yaw, 0)             -- horizontal heading
local right   = vec3.direction(self.yaw - 90, 0)
self.entity:translate(forward * speed * dt)
```

### Random: `random.*`

One generator per scene. It starts with a random seed; `random.seed(n)` restarts it from `n`, so
a simulation plays the same each time (the same seed gives the same numbers on every platform). Use
these and not `math.random`.

| Function | Returns |
|---|---|
| `random.seed(n)` | Restarts the generator from the number `n`. Call it before anything else random (for example in the first script's `on_start`). |
| `random.range(a, b)` | A float in `[a, b)` (`a` and `b` in either order). |
| `random.int(a, b)` | A whole number in `[a, b]`, both ends included. Error if there is no whole number between them. |
| `random.chance(p)` | True with probability `p` (0 to 1). |
| `random.pick(list)` | A random element of a sequence, or nil if it is empty. |

```lua
random.seed(1234)
for _, bottle in ipairs(scene.entities{ tag = "collectible" }) do
  bottle:set_position(vec3(random.range(-20, 20), random.range(0.5, 2), random.range(-8, 8)))
end
```

### Input: `input.*`

The state of the current frame. Keys are physical positions on a US layout.

| Function | Meaning |
|---|---|
| `input.key_down(k)`, `key_pressed(k)`, `key_released(k)` | Held, went down this frame, went up this frame. |
| `input.mouse_down(b)`, `mouse_pressed(b)`, `mouse_released(b)` | `b`: `"left"`, `"middle"`, `"right"`, `"x1"`, `"x2"`. |
| `input.mouse_position()` | `x, y` in window points. |
| `input.view_size()` | `w, h`: the game view in the same points as `mouse_position` (for a camera ray from the cursor at any window size). |
| `input.mouse_delta()`, `input.mouse_wheel()` | `dx, dy` moved this frame (+x right, +y down) and the wheel movement. |
| `input.set_mouse_captured(on)` | Hides the cursor and keeps it in the window. Mouse motion then arrives only through `mouse_delta()` (mouse look). Returns true if it worked. `input.mouse_captured()` returns the current state. |
| `input.gamepad_connected([slot])` | `slot` 0-3, default 0. |
| `input.gamepad_down(b, [slot])`, `gamepad_pressed`, `gamepad_released` | `b`: `"south"` (also `"a"`), `"east"` (`"b"`), `"west"` (`"x"`), `"north"` (`"y"`), `"back"`, `"guide"`, `"start"`, `"left_stick"`, `"right_stick"`, `"left_shoulder"`, `"right_shoulder"`, `"dpad_up"`, `"dpad_down"`, `"dpad_left"`, `"dpad_right"`. |
| `input.gamepad_axis(a, [slot])` | `a`: `"left_x"`, `"left_y"`, `"right_x"`, `"right_y"` in [-1, 1] (+x right, +y down), `"left_trigger"`, `"right_trigger"` in [0, 1]. No dead zone: ignore small values yourself. |

Names ignore case, `_` and spaces. Key names: `"a"`-`"z"`, `"0"`-`"9"`, `"f1"`-`"f12"`,
`"space"`, `"enter"` (`"return"`), `"escape"` (`"esc"`), `"tab"`, `"backspace"`, `"left"`,
`"right"`, `"up"`, `"down"` (the arrow keys), `"left_shift"` (`"shift"`), `"left_ctrl"`
(`"ctrl"`), `"left_alt"` (`"alt"`), `"right_shift"`, and the other names in
`engine/platform/InputTypes.cpp`. An unknown name is a Lua error that names it.
A headless or unattended run (`--frames N`) has no input, so scripts must also work when nothing is pressed.

The development build quits on Escape (`ApplicationConfig::exit_on_escape`), and F1, F2 and U are
used by the engine (see "HUD and debug overlay"), so do not bind them.

```lua
-- First-person look and move (the camera entity has this script)
function on_start(self)
  self.yaw, self.pitch = 0, 0
  input.set_mouse_captured(true)
end
function on_update(self, dt)
  local dx, dy = input.mouse_delta()
  local rx, ry = input.gamepad_axis("right_x"), input.gamepad_axis("right_y")
  self.yaw   = self.yaw   - dx * 0.1 - rx * 120 * dt       -- mouse right turns right: yaw decreases
  self.pitch = math.clamp(self.pitch - dy * 0.1 - ry * 90 * dt, -89, 89)
  self.entity:set_rotation(vec3(self.pitch, self.yaw, 0))

  local move = 0
  local f = (input.key_down("w") and 1 or 0) - (input.key_down("s") and 1 or 0) - input.gamepad_axis("left_y")
  local r = (input.key_down("d") and 1 or 0) - (input.key_down("a") and 1 or 0) + input.gamepad_axis("left_x")
  local dir = vec3.direction(self.yaw, 0) * f + vec3.direction(self.yaw - 90, 0) * r
  if dir:length() > 1 then dir = dir:normalized() end
  self.entity:translate(dir * 4 * dt)
end
```

### Time: `time.*`

| Function | Returns |
|---|---|
| `time.delta()` | This frame's time in seconds (at most 0.1 after a hitch). The same value as `dt` in `on_update`. |
| `time.fixed_delta()` | The fixed step length (1/60 s). |
| `time.elapsed()` | Seconds since the scene started (the sum of the frame times). |
| `time.frame()` | Frames since the scene started (an integer). |

### Text on screen: `hud.text(...)`

`hud.text("Bottles: ", n, "/", total)` shows text for the current frame. Call it every frame in
`on_update`. The arguments are joined with a space between them, like `print`. Numbers print
without a decimal point when they are whole (`50`, not `50.0`) and with up to 14 digits otherwise.
Each call is a new line; the text is limited to 4 KB per frame. See "HUD and debug overlay".

Beware of Lua's own formatting when you build a string with `..`: `"Score: " .. 10 / 2` gives
`"Score: 5.0"`, because `/` always gives a float. Pass numbers as separate arguments
(`hud.text("Score: ", score / 2)`), use `//` for whole division, `math.floor(x)`, or
`string.format("%d", x)` / `string.format("%.1f", x)`.

### Physics: `physics.*` and entity methods

Entities get physics from the scene file: `collider`, `rigid_body` and `character`
(`docs/scene-format.md`, "Physics"). The simulation runs at a fixed 60 steps per second,
after each `on_fixed_update`; bodies the simulation moves are drawn between steps
(interpolated). Units: metres, seconds, kilograms; angles in degrees.

#### Queries and world

| Function | Returns | Notes |
|---|---|---|
| `physics.raycast(origin, dir, max_distance, [layers], [ignore])` | hit or nil | The closest body along the ray. `dir` need not be unit length (error if zero). `layers`: a list of layer names to hit, such as `{ "default", "static" }`; nil hits every layer. `ignore`: an entity whose body or character is skipped (the caster). Triggers are never hit. |
| `physics.sphere_cast(origin, radius, dir, max_distance, [layers], [ignore])` | hit or nil | Sweeps a sphere along the ray: the first thing it would touch. `distance` is how far the sphere's centre travelled. |
| `physics.gravity()` / `physics.set_gravity(v)` | vec3 | Default `vec3(0, -9.81, 0)`. Characters fall with it too. |
| `physics.layers()` | list of strings | The 8 layer names; index 1 is layer 0 (`"default"`). |

A hit is a table: `hit.entity` (the entity, or nil), `hit.point` (vec3, world), `hit.normal`
(vec3, the surface normal facing the ray), `hit.distance` (metres from `origin`).

```lua
-- Is the player looking at something within 3 m (not at itself)?
local eye = scene.find("eye")
local hit = physics.raycast(eye:world_position(), eye:forward(), 3, nil, scene.find("player"))
if hit and hit.entity and hit.entity:has_tag("door") then hud.text("Press E to open") end
```

#### Rigid bodies

Errors: calling these on an entity without a physics body says so; the force functions need
a dynamic body.

| Method | Notes |
|---|---|
| `e:has_rigid_body()`, `e:has_collider()`, `e:has_character()` | booleans (also `e:has_component("rigid_body")` and so on). |
| `e:velocity()` / `e:set_velocity(v)` | Linear velocity in m/s (vec3). Setting it: dynamic bodies and characters. |
| `e:angular_velocity()` / `e:set_angular_velocity(v)` | Spin about the world axes in degrees/s. Setting it: dynamic bodies. |
| `e:add_force(f, [point])` | Newtons, for the next fixed step only: call it in `on_fixed_update` every step it should push. With `point` (world space) it also spins the body. |
| `e:add_impulse(i, [point])` | kg m/s, changes the velocity at once (a kick, an explosion, a jump pad). |
| `e:add_torque(t)` | N m about the world axes, for the next fixed step only. |

Moving bodies through the transform: `e:set_position` / `e:set_rotation` on a dynamic body
teleports it at the next step (its velocity stays: set it too if needed); on a static body
it teleports it; a kinematic body moves to its transform over the next step and pushes
dynamic bodies on its way, so animate kinematic platforms and doors with `set_position`.
The transform of a dynamic body is written by the engine every frame: read it, do not
animate it.

```lua
-- scripts/ball.lua: kick the ball when the player touches it
function on_collision(self, other, info)
  if other:id() == "player" then self.entity:add_impulse(info.normal * -3 + vec3(0, 2, 0)) end
end
```

#### Characters

| Method | Notes |
|---|---|
| `e:set_walk_velocity(v)` (alias `e:move(v)`) | The horizontal velocity (m/s) to walk at from the next step on; `v.y` is ignored. It stays until changed, so set it every frame from the input (zero to stop). The character slides along walls, climbs steps up to its `step_height` and follows slopes up to `max_slope`. |
| `e:walk_velocity()` | vec3. |
| `e:is_grounded()` | true while it stands on walkable ground (after the last step). |
| `e:ground_normal()` | vec3, the normal of the ground under it, or `vec3(0, 0, 0)` in the air. |
| `e:jump(speed)` | Jumps at the next step with this upward speed (m/s; `4.5` is about 1 m high) if it stands on the ground. Returns whether it does. |
| `e:velocity()` / `e:set_velocity(v)` | The character's actual velocity; setting it gives a push (the walk velocity applies again from the next step). |

The character's position is its feet; put the camera on a child entity at eye height.
Turning (`set_rotation`) is up to the script; the capsule never tips over.

```lua
-- scripts/player.lua (on the entity with the "character"; its child "eye" has the camera)
function on_update(self, dt)
  local f = (input.key_down("w") and 1 or 0) - (input.key_down("s") and 1 or 0)
  local r = (input.key_down("d") and 1 or 0) - (input.key_down("a") and 1 or 0)
  local dir = vec3.direction(self.yaw, 0) * f + vec3.direction(self.yaw - 90, 0) * r
  if dir:length() > 1 then dir = dir:normalized() end
  self.entity:set_walk_velocity(dir * 4)
  if input.key_pressed("space") then self.entity:jump(4.5) end
end
```

#### Physics callbacks

| Callback | When |
|---|---|
| `on_collision(self, other, info)` | This entity's body or character started touching `other` (a solid body or character). `info.point` (vec3, world), `info.normal` (vec3, from self toward other), `info.speed` (how fast they approached, m/s: use it for impact sounds and damage). Once per pair of entities until they separate, not every step. |
| `on_collision_end(self, other)` | They stopped touching. |
| `on_trigger_enter(self, other)` | A trigger and a body or character started to overlap. Both scripts get it: the trigger's (`other` is what entered) and the other's (`other` is the trigger). A trigger detects dynamic and kinematic bodies and characters, not static bodies (the level) and not other triggers: use `physics.raycast` or `physics.sphere_cast` to find the level. |
| `on_trigger_exit(self, other)` | They stopped overlapping. Not called when one of them is destroyed. |

The callbacks run after the fixed step that produced them, before the frame's `on_update`.
`other` may be destroyed in the same frame by another callback: check `other:valid()` if you
destroy things in callbacks.

```lua
-- scripts/coin.lua (the coin has "collider": { "shape": "sphere", "radius": 0.5, "is_trigger": true })
function on_trigger_enter(self, other)
  if other:id() ~= "player" then return end
  scene.send("game", "coin_collected", { value = 1 })
  self.entity:destroy()
end
```

### Effects: `effects.*` and entity methods

Particle effects (fire, smoke, rain, sparks, magic). An effect is `"builtin:<name>"`
(`fire`, `smoke`, `rain`, `snow`, `sparks`, `dust_motes`, `magic_orb`, `magic_impact`) or a file
such as `"effects/hit.json"`; the files and the built-ins are described in `docs/effects.md`.

**Effects load with the scene.** An effect that a script spawns must be used by a `particles`
component of the scene file or be listed in the scene file's top-level `"preload_effects"`
(`"preload_effects": ["builtin:magic_impact", "effects/hit.json"]`). `effects.spawn` of an
effect that was not loaded is a Lua error that says so (nothing loads during play). A scene
entity from `scene.spawn` may have a `particles` table too, under the same rule.

| Function | Returns | Notes |
|---|---|---|
| `effects.spawn(effect, where, [opts])` | entity | Creates an entity with a `particles` component and starts the effect. `where`: a vec3 (world position, the entity is at the top level) or an entity (the effect is attached: a child that moves with it and is destroyed with it). `opts` keys, all optional: `rotation` (vec3 Euler degrees, local to the entity when attached), `scale` (number, uniform, default 1), `offset` (vec3, local offset from the position or entity origin), `tint` (vec3 or `{r, g, b, [a]}`, multiplies colors; `a` is opacity), `intensity` (number, glow and light, default 1), `rate_scale` (number, default 1), `loop` (boolean, forces looping on or off; default: the effect's own), `play` (boolean, default true; false spawns it stopped), `auto_destroy` (boolean, default true). An unknown key, a wrong type or an out-of-range value is an error. |
| `e:play()` | | Starts the effect from its beginning (bursts fire again), also when it is already playing. |
| `e:stop()` | | No new particles; the ones alive finish. |
| `e:emit(n)` | | `n` extra particles at once on every emitter (not on trails), a whole number from 0 to 100000. Works on stopped effects too. |
| `e:set_effect_rate(x)` | | `x >= 0`: multiplies every emitter's rate (rain and snow intensity). |
| `e:set_effect_tint(color, [opacity])` | | `color`: vec3 or `{r, g, b, [a]}` of linear values, each 0 or more; `opacity` (0 or more) replaces the alpha. |
| `e:set_effect_intensity(x)` | | `x >= 0`: glow (bloom) and light. |
| `e:effect_playing()` | boolean | |
| `e:has_particles()` | boolean | |

The `e:` methods work on any entity with a `particles` component (also one from the scene
file) and are errors on others. With `auto_destroy` (the default of `effects.spawn`) the entity
is destroyed when a one-shot effect is done (its last spawn plus its longest particle life);
a looping effect is never done, and when you `stop()` it the entity is destroyed once the
particles it made have died. Without `auto_destroy` the entity stays until you destroy it.
The effect is drawn at the entity's transform, so moving the entity moves it (trails need that).

```lua
-- Sparks where a bottle is collected; the effect removes itself.
effects.spawn("builtin:sparks", bottle:world_position(), { loop = false, scale = 0.8 })

-- A torch in the player's hand, dimmed in the rain.
local torch = effects.spawn("effects/torch.json", scene.find("player"), { offset = vec3(0.3, 1.2, -0.4) })
torch:set_effect_intensity(0.6)

-- A burst on demand from a stopped effect.
local puff = effects.spawn("builtin:smoke", self.entity:world_position(), { play = false })
puff:emit(30)
```

### Animation: entity methods

Animation of an entity with an `animator` component (scene file; the component, state machine
files, root motion, morph targets, IK and bone attachments are in `docs/animation.md`). Every
method is an error on an entity without an animator. The methods that play or query clips are
also errors when the animator has no animation data (its model has no skin, animated node or
morph target, or failed to load: see the log).

Clips are named as in the glTF file (`e:anim_clips()` lists them). A state machine's parameters
and states are named in its definition. Times are seconds of clip time.

| Method | Returns | Notes |
|---|---|---|
| `e:has_animator()` | boolean | Also `e:has_component("animator")`. |
| `e:play_animation(clip, [opts])` | | Plays a clip. `opts` keys, all optional: `fade` (seconds of cross-fade from what plays now, 0 to 60; default 0 = cut), `speed` (0 to 100, default 1), `loop` (default true), `restart` (default false: if `clip` is already the current clip, only its speed and looping change; true starts it again). Takes the animator out of its state machine until `e:set_anim_state`. An unknown clip is an error that lists the model's clips. |
| `e:cross_fade(clip, duration, [opts])` | | `e:play_animation(clip, { fade = duration, ... })`; `opts`: `speed`, `loop`, `restart`. |
| `e:stop_animation()` | | Nothing plays: the rest pose. |
| `e:set_animation_speed(x)` / `e:animation_speed()` | number | Multiplier on everything the animator plays, cross-fades included, 0 to 100 (0 freezes the pose). Starts as `animator.speed`. |
| `e:set_anim_param(name, value)` | | Sets a state machine parameter: a number for a float parameter, `true`/`false` for a bool or a trigger (`true` sets the trigger). Wrong type, unknown name or no state machine: error. |
| `e:anim_param(name)` | number or boolean | The parameter's value (a set trigger is `true` until a transition uses it). |
| `e:anim_trigger(name)` | | Sets a trigger. The transition that fires because of it resets it. |
| `e:reset_anim_trigger(name)` | | Clears a trigger that no transition used. |
| `e:set_anim_state(name, [fade])` | | Switches the state machine to a state (cross-fade seconds, default 0); also the way back into the state machine after `play_animation`. Setting the current state again does nothing. |
| `e:anim_state()` | string or nil | The current state; nil without a state machine or while a clip plays directly. |
| `e:anim_clip()` | string or nil | The current clip (in a blend state, the one with the larger weight); nil when nothing plays. |
| `e:anim_time()` | number | Seconds into the current clip. |
| `e:anim_normalized_time()` | number | 0 to 1 in the current cycle of the current clip or state (1 = a non-looping clip has ended). |
| `e:anim_duration([clip])` | number | A clip's length in seconds; the current clip's without an argument (0 when nothing plays). |
| `e:anim_clips()` | list of strings | The model's clips, in file order. A new table each call. |
| `e:set_root_motion(on, [bone])` | | Switches root motion (`docs/animation.md`, "Root motion"). `bone`: the root bone (default: the animator's `root_motion` bone, else the topmost bone a clip translates). An unknown bone, or clips where no bone moves: error. |
| `e:root_motion()` / `e:root_motion_bone()` | boolean / string or nil | Whether root motion is on; its bone. |
| `e:root_motion_delta()` | vec3 | World metres root motion moved the entity (or its character) last frame. |
| `e:root_motion_turn()` | number | Degrees root motion turned it last frame (about +Y). |
| `e:set_ik_target(chain, pos, [weight])` / `e:clear_ik_target(chain)` | | A non-ground chain of the animator's `ik` reaches for world position `pos` (weight 0 to 1, default 1). Unknown chain: error that lists the chains. |
| `e:set_foot_ik(on)` / `e:foot_ik()` | boolean | Ground chains (feet) on or off. |
| `e:foot_ik_offset(chain)` / `e:pelvis_ik_offset()` | number | Metres a foot was raised (+) or lowered (-), and the pelvis lowered, last frame. |
| `e:set_look_at(pos, [weight])` / `e:clear_look_at()` | | The `ik.look_at` bone turns toward world position `pos`; the weight eases in and out. |
| `e:set_morph_weight(i, value, [group])` | | Overrides morph target `i` (1-based) of a group (by name; default the model's first) until cleared; value in [-10, 10]. |
| `e:clear_morph_weight(i, [group])` / `e:clear_morph_weights()` | | The clips drive the weight(s) again. |
| `e:morph_weight(i, [group])` | number | This frame's weight. |
| `e:morph_groups()` | list of tables | `{ name =, targets = { names } }` per morph group (mesh with morph targets). |

The callback `on_animation_event(self, event, clip)` runs for the entity's own script after the
frame's animation step (after `on_update`): `"loop"` when the current clip or blend wrapped
around (once per frame), `"end"` once when a non-looping one reaches its end. Clips that are
fading out send no events.

```lua
-- A character that walks or runs with its speed, jumps on Space and swings on a click.
function on_update(self, dt)
  local e = self.entity
  e:set_anim_param("speed", self.speed)           -- a blend state mixes Walk and Run by speed
  if input.key_pressed("space") then e:anim_trigger("jump") end
  if input.mouse_pressed("left") and not self.swinging then
    e:play_animation("Attack", { fade = 0.1, loop = false })
    self.swinging = true
  end
end

function on_animation_event(self, event, clip)
  if event == "end" and clip == "Attack" then
    self.swinging = false
    self.entity:set_anim_state("idle", 0.2)        -- back to the state machine
  end
end
```

### Terrain: `terrain.*`

The scene's terrain (`docs/scene-format.md`, "terrain"). World coordinates in metres. The
heights are the ones physics uses: `terrain.height` is the ground a character stands on (the
ground is made of triangles between height samples, about a metre apart).

A scene can have up to 4 terrains (`engine/rendering/README.md`, "Several terrains"). Every query
looks at all of them; the optional last argument `id` (the terrain entity's id) asks one only (an
unknown id is an error). Where terrains overlap, the ground is the highest one without a hole at
that point. On a hole (`terrain.holes`, "Terrain holes") there is no ground on that terrain.

| Function | Returns | Notes |
|---|---|---|
| `terrain.exists([id])` | boolean | The scene has a terrain (and it built). |
| `terrain.count()` | integer | Terrains in the scene. |
| `terrain.ids()` | table of strings | Their entity ids, in file order. |
| `terrain.height(x, z [, id])` | number or nil | World height of the ground at (x, z); nil off every terrain's square, on a hole with no other terrain under it, or without a terrain. |
| `terrain.normal(x, z [, id])` | vec3 or nil | The smooth surface normal of that ground (unit length, pointing up; the one the terrain is shaded with); nil where `height` is nil. |
| `terrain.at(x, z)` | string or nil | Id of the terrain whose ground `terrain.height` gives. |
| `terrain.hole(x, z [, id])` | boolean | (x, z) is on a hole of a terrain and on no other terrain's ground. |
| `terrain.contains(x, z [, id])` | boolean | (x, z) is on a terrain's square. |
| `terrain.size([id])` | number | Side of the (first or named) square in metres; 0 without a terrain. |
| `terrain.center([id])` | vec3 or nil | The (first or named) square's centre at the terrain's base height (the entity's position). |
| `terrain.erode(x, z, radius [, options [, id]])` | integer | Erodes a disc of the ground while the simulation runs (below); returns the request's id, 0 when (x, z) is on no terrain. |
| `terrain.erosion_pending()` | integer | Erosion requests not finished yet (queued or running). |

**Run-time erosion** (`engine/rendering/README.md`, "Run-time erosion"). `terrain.erode` queues
the hydraulic (droplets) and thermal erosion of the disc of `radius` metres around (x, z) on the
terrain there (or the one named by `id`). It runs on the job system a batch at a time (8192
droplets or 8 thermal passes); each finished batch changes the heights `terrain.height` returns,
the physics ground (bodies on it wake up) and the drawn ground (heights and normals), all in the
same frame. The edge of the disc is blended (full erosion inside 70% of the radius).
The result is deterministic: the same requests in the same order give the same heights whatever
the frame rate and number of workers. Options (all optional): `droplets` (in all, default 2000),
`thermal` (thermal passes, default 0), `strength`, `steps`, `inertia`, `capacity`, `erode`,
`deposit`, `evaporate`, `brush` (the brush radius in cells), `talus` (degrees), `thermal_rate`,
`seed` (the knobs of `terrain.hydraulic` / `terrain.thermal` in `docs/scene-format.md`). Errors:
a radius under 2 or over 512 height samples, nothing to do (no droplets and no thermal passes),
more than 64 requests waiting. A scene switch drops pending requests.

```lua
-- A crater: carve the ground where something exploded (a few frames later, a gully).
terrain.erode(p.x, p.z, 12, { droplets = 6000, strength = 2, thermal = 8 })
```

The functions are cheap (a few loads and a little arithmetic per terrain) and allocate nothing
except the returned vec3, string or table. Non-finite arguments are an error.

```lua
-- Put this entity on the ground where the scene file placed it in x, z.
function on_start(self)
  local p = self.entity:position()
  local h = terrain.height(p.x, p.z)
  if h then self.entity:set_position(vec3(p.x, h, p.z)) end
end

-- A flying camera that never goes below 2 m above the ground.
local p = cam:position()
local ground = terrain.height(p.x, p.z)
if ground and p.y < ground + 2 then cam:set_position(vec3(p.x, ground + 2, p.z)) end

-- How steep is the ground here? (0 = flat, 90 = a wall)
local slope = math.deg(math.acos(terrain.normal(x, z).y))
```

### Ocean: `ocean.*`

The scene's ocean (`docs/scene-format.md`, "ocean"). World coordinates in metres. The heights
are the waves that floating bodies (`buoyancy`) follow: the long waves of the sea you see (the
GPU adds ripples and waves shorter than a few metres, which these leave out: typically within a
few centimetres, at most a quarter of a metre on a rough sea). They are the waves of the last
physics step (at most 1/60 s old), and the first query after a step computes them (about
0.4 ms); further queries cost well under a microsecond.

| Function | Returns | Notes |
|---|---|---|
| `ocean.exists()` | boolean | The scene has an ocean. |
| `ocean.height(x, z)` | number or nil | World height of the water surface at (x, z) now (the crests move sideways too: this is the surface point that is above (x, z) now); nil without an ocean. |
| `ocean.normal(x, z)` | vec3 or nil | Unit normal of the surface there. |
| `ocean.velocity(x, z)` | vec3 or nil | Velocity of the water at the surface there (m/s): the waves' orbital motion, which carries floating things. |
| `ocean.sea_level()` | number or nil | Height of the calm sea (the ocean entity's y). |
| `ocean.wind()` | speed, direction | m/s and degrees (yaw of where it blows toward); nil, nil without an ocean. |
| `ocean.set_wind(speed[, direction])` | | New wind, 0 to 40 m/s; the direction keeps its value when omitted. The waves change at once everywhere (rendering, floating bodies, these queries): change it gradually (a little every frame) for a rising storm. Error without an ocean. |
| `ocean.set_waves{ wave_scale =, choppiness =, fetch =, spread = }` | | Other wave settings (any subset; ranges as in the scene file), applied at once. |
| `ocean.set_sea_level(y)` | | A new calm level (a tide, a flood), at once for floating bodies, these queries and the renderer (which redraws the shore). The waves are kept. Error without an ocean. |
| `ocean.set_look{ clarity =, deep_color =, shallow_color =, foam_color =, foam_amount =, shore_foam =, subsurface =, refraction =, wakes =, shore_waves =, caustics =, light_shafts = }` | | Live look change (any subset; colors are a `vec3` or `{r, g, b}`, linear; ranges as in the scene file); the next frame draws it. Error without an ocean, or for an unknown key. |

```lua
-- A swimmer's head bobs on the waves.
local p = self.entity:world_position()
local water = ocean.height(p.x, p.z)
if water and p.y < water - 0.3 then hud.text("swimming") end

-- A storm rising over a minute: from 6 to 16 m/s.
function on_update(self, dt)
  self.t = math.min((self.t or 0) + dt / 60, 1)
  ocean.set_wind(math.lerp(6, 16, self.t))
end
```

### Water: `water.*`

The scene's terrain water (lakes, reservoirs, rivers: the `water` component). World x / z in
metres. The water is a simulation on the CPU over a rectangle of the terrain: it finds its own
level, runs downhill, pours out of open borders and drains, and is fed by sources and rain. The
queries read the water of the last fixed step (the water floating bodies feel: they are carried
by its current); what the setters change applies from the next fixed step. Without water in the
scene the queries return nil (`water.wet` false, `water.add` 0) and the setters return false.
Errors (a bad argument) are raised as Lua errors.

| Function | Returns | Notes |
|---|---|---|
| `water.exists()` | boolean | The scene has terrain water. |
| `water.height(x, z)` | number or nil | World height of the surface, whirlpool funnels included; nil where it is dry or outside the rectangle. |
| `water.depth(x, z)` | number | Metres of water (0 where dry). |
| `water.velocity(x, z)` | vec3 | (vx, 0, vz) in m/s, whirlpools included. |
| `water.wet(x, z)` | boolean | There is water there now. |
| `water.wetness(x, z)` | number | 0..1: 1 under water, fading (the component's `wet_decay`) after it leaves. |
| `water.bed(x, z)` | number or nil | The ground under the water (the terrain); nil outside the rectangle. |
| `water.volume()` | number | m³ of water in the rectangle. |
| `water.stats()` | table | `{ max_depth, max_speed, wet_cells, substeps, step_ms }` of the last step. |
| `water.source(id)` | table or nil | `{ rate, enabled, x, z, radius }` (m³/s, world x / z, m). |
| `water.set_source(id, { rate =, enabled = })` | boolean | Any subset; false when there is no such source. |
| `water.drain(id)` | table or nil | `{ rate, enabled, outflow, x, z, radius, reach, swirl }`: `outflow` is the m³/s it took in the last step (less than `rate` when the water runs out). |
| `water.set_drain(id, { rate =, enabled = })` | boolean | Opens, closes or throttles a drain (a spillway, a plughole). `true` / `false` alone opens / closes it, a number sets the rate and opens it. An open drain with `swirl` makes a whirlpool. |
| `water.set_rain(mm_h)`, `water.rain()` | boolean / number | Script rain in mm/h (0..1000), added to the component's `rain` and to the weather's rain (`rain_from_weather`). |
| `water.fill_to(level, rate, x, z)` | boolean | Refills the basin that holds (x, z) up to world height `level` at `rate` m³/s: the missing volume is poured where the surface is lowest, so the water settles at the level. True while it pours; rate 0 stops it. |
| `water.filling()` | boolean | A `fill_to` is still pouring. |
| `water.add(x, z, radius, m3)` | number | Pours (positive) or removes (negative) water over a disc; returns the m³ really moved. |
| `water.ripple(x, z, strength[, radius])` | boolean | A splash of `strength` metres (0..10) over `radius` metres (default 4, at least two cells): a ring that runs out in the simulation, and a push to the renderer's small waves for a second. False on dry ground. |
| `water.raycast(origin, dir[, max])` | vec3 or nil | Where the ray first enters the water from above (default reach 2000 m): for click-to-ripple. |
| `water.set_look{ clarity =, shallow_color =, deep_color =, foam_color =, foam_amount =, shore_foam =, flow_foam =, subsurface =, refraction =, wakes =, caustics =, wetness = }` | boolean | Live look change (any subset; colors a `vec3` or `{r, g, b}`, linear; ranges as in the scene file). |
| `water.set_wind(speed[, direction])`, `water.wind()` | boolean / speed, direction | The small wind waves drawn on the water (0..40 m/s, degrees); they do not move the water or floating bodies. Once a script sets it, the water stops following the scene's `wind`. |

Cost: the queries are a bilinear lookup in the grid (well under a microsecond); `water.raycast`
marches in half cells (a few hundred lookups for a ray across a lake); `fill_to` and `ripple`
visit the cells they change once.

```lua
-- Open the spillway; close it once the village is out of the water.
water.set_drain("spillway", { enabled = true })
function on_update(self, dt)
  if water.height(village.x, village.z) == nil then water.set_drain("spillway", false) end
end

-- The storm refills the reservoir at 20,000 m3/s (2.4 million m3 in two minutes).
water.fill_to(412, 20000, lake.x, lake.z)

-- Click to ripple.
local hit = water.raycast(camera_position, camera_forward)
if hit then water.ripple(hit.x, hit.z, 0.3) end
```

### Wind: `wind.*`

The scene's wind (`docs/scene-format.md`, "wind"): one wind field that grass and trees sway in,
particles drift with, and an ocean without a wind of its own raises its waves from. Changes apply
on the next frame everywhere. Directions are yaws in degrees of where the wind blows toward (0 =
toward -z, 90 = toward -x). Without a `wind` component the wind starts from `environment.wind`
(steady, no gusts) and these functions still work.

| Function | Returns | Notes |
|---|---|---|
| `wind.speed()` / `wind.set_speed(s)` | number | Mean speed, 0 to 60 m/s. |
| `wind.direction()` / `wind.set_direction(deg)` | number | Where the wind blows toward. |
| `wind.gusts()` | strength, size | Gust strength (0..1) and gust size (m). |
| `wind.set_gusts(strength[, size])` | | Strength 0 to 1, size 5 to 1000 m. |
| `wind.turbulence()` / `wind.set_turbulence(x)` | number | Swirls, 0 to 1. |
| `wind.set{ speed =, direction =, gusts =, gust_size =, turbulence =, updraft = }` | | Any subset at once; a bad value changes nothing (all or nothing). |
| `wind.velocity()` | vec3 | The mean wind as a velocity (m/s). |
| `wind.at(position)` | vec3 | The wind at a world position now, gusts and swirls included: what the grass, the trees and the particles there feel. |
| `wind.gust(position)` | number | The gust factor there (1 = the mean speed; up to 1 + 1.5 x gusts). |

Gusts travel downwind with the mean wind, so `wind.at` at a fixed place rises and falls as they
pass. Changing the speed does not make the gusts jump (they move by the speed of each frame).

```lua
-- Weather that turns from calm to a storm over a minute.
function on_update(self, dt)
  self.t = math.min((self.t or 0) + dt / 60, 1)
  wind.set{ speed = math.lerp(1, 14, self.t), gusts = math.lerp(0.2, 0.85, self.t) }
end

-- Sway a lantern on a rope with the wind at its position.
local w = wind.at(lantern:world_position())
lantern:set_rotation(vec3(w.z * 1.5, 0, -w.x * 1.5))
```

### Weather: `weather.*`

The scene's weather (`docs/scene-format.md`, "weather"): a state whose parameters drive the
clouds, the light, the fog, the wind, rain and snow, wet ground and lightning together. Changes
start blending on the next frame. Without a `weather` component the getters return neutral values
(`"clear"`, 0) and the setters raise an error.

| Function | Returns | Notes |
|---|---|---|
| `weather.state()` | string | The state last asked for: `"clear"`, `"cloudy"`, `"rain"`, `"fog"`, `"storm"`, `"snow"`. |
| `weather.set_state(name[, seconds])` | | Blend every parameter to that state's preset over `seconds` (default 10; 0 = at once). Drops earlier `weather.set` changes. |
| `weather.progress()` | number | 0..1 through the last `set_state` transition. |
| `weather.get(name)` / `weather.target(name)` | number | A parameter's value now / where it is heading. |
| `weather.set(name, value[, seconds])` | | Blend one parameter (default 5 s); it stays until the next `set_state`. |
| `weather.set{ name = value, ..., seconds = s }` | | Several at once; a bad entry changes nothing. |
| `weather.wetness()` / `weather.set_wetness(x)` | number | How wet the ground is, 0..1 (rain soaks it in ~25 s, it dries in ~2 min). |
| `weather.snow_cover()` / `weather.set_snow_cover(x)` | number | Settled snow, 0..1. |
| `weather.lightning()` | number | Lightning brightness this frame (0 = none, ~1 at a stroke). |
| `weather.flash()` | | A lightning burst now (two or three strokes). |
| `weather.drives_wind()` / `weather.set_drives_wind(on)` | bool | Whether the weather sets the wind's speed, gusts and turbulence. |
| `weather.states()` / `weather.parameters()` | table | The names. |

Parameters (ranges and presets in `docs/scene-format.md`, "weather"): `cloud_coverage`,
`cloud_density`, `cloud_darkness`, `sun`, `sky`, `exposure`, `fog`, `wind_speed`, `gusts`,
`turbulence`, `rain`, `snow`, `lightning`.

```lua
-- Keys 1..6 pick a state with a 6 s blend.
local states = { "clear", "cloudy", "rain", "fog", "storm", "snow" }
function on_update(self, dt)
  for i, s in ipairs(states) do
    if input.key_pressed(tostring(i)) then weather.set_state(s, 6) end
  end
  -- Thunder for a sound system: a flash just started.
  if weather.lightning() > 0.5 and not self.flashing then scene.broadcast("thunder") end
  self.flashing = weather.lightning() > 0.5
end
```

### Fluid: `fluid.*`

The scene's particle fluid (`docs/scene-format.md`, "fluid"). World coordinates in metres. What
scripts queue (blocks, impulses, emitter changes) applies at the next physics step. Counts come
back from the GPU a few frames late (2-3 frames at 60 Hz; before the first read-back, `count()`
is what was queued). Without a `fluid` component the queries return 0, nil or false and the
functions that change something raise an error.

| Function | Returns | Notes |
|---|---|---|
| `fluid.exists()` | boolean | The scene has a fluid. |
| `fluid.count()` | integer | Live particles. |
| `fluid.capacity()` | integer | The pool's size (`max_particles`). |
| `fluid.dropped()` | integer | Spawns refused because the pool was full, since the scene started. |
| `fluid.volume()` | number | m^3 of water (count x spacing^3). |
| `fluid.fill_level()` | number or nil | World height the water would reach spread flat over the domain's floor (a tank's water level). |
| `fluid.bounds()` | vec3, vec3 | The domain's world corners; nil, nil without a fluid. |
| `fluid.spawn_block(min, max[, velocity])` | integer | A box of water at rest spacing, clipped to the domain; returns the particles queued. Error when nothing fits, or after 64 spawns in one frame. |
| `fluid.impulse(center, radius, velocity)` | | Particles within `radius` of `center` gain `velocity` (m/s), fading to nothing at the edge (a splash, a paddle). At most 16 per frame. |
| `fluid.clear()` | | Removes every particle. |
| `fluid.emitter_count()` | integer | |
| `fluid.emitter_rate(id)` | number | Particles per second the emitter runs at now (0 when disabled). `id`: a 1-based index or the emitter's name. |
| `fluid.full_rate(id)` | number | The full stream's rate (a layer every spacing / speed seconds). |
| `fluid.set_emitter_rate(id, rate)` | | Particles per second, >= 0, or `"full"`. |
| `fluid.emitter_enabled(id)` / `fluid.set_emitter_enabled(id, on)` | boolean | Open or close the tap. |
| `fluid.set_drain_enabled(index, on)` | | Open or close a drain (1-based index). |

```lua
-- Fill the basin to 60 cm, then close the tap.
function on_update(self, dt)
  if fluid.fill_level() > 0.6 then fluid.set_emitter_enabled("tap", false) end
end

-- A ball hitting the water throws it up.
function on_collision(self, other, info)
  if info.speed > 2 then fluid.impulse(info.point, 0.4, vec3(0, info.speed * 0.5, 0)) end
end
```

### Light probes: `light_probes.*` and `reflection_probe.*`

The scene's bounced light (`docs/scene-format.md`, "light_probes") and local reflections
("reflection_probe"). Changes apply on the next frame. Without a `light_probes` component (or
without any probe) the getters return neutral values and the setters raise an error; on a GPU
without ray tracing the calls work but change nothing on screen.

| Function | Returns | Notes |
|---|---|---|
| `light_probes.exists()` | bool | The scene has a probe volume. |
| `light_probes.enabled()` / `light_probes.set_enabled(on)` | bool | Off: the volume is neither updated nor used (sky light only). |
| `light_probes.intensity()` / `light_probes.set_intensity(x)` | number | Multiplies the volume's light, 0 to 16 (on top of the component's `intensity`). |
| `light_probes.update_rate()` / `light_probes.set_update_rate(x)` | number | Multiplies the probes updated per frame, 0 to 4 (0 = frozen: no cost, the light stays as it is). |
| `light_probes.update()` | | Every probe relearns its light over the next sweep without keeping the old light (after a big change: lights switched off, a door opened, a wall gone). |
| `reflection_probe.count()` | number | Reflection probes in use (at most 8). |
| `reflection_probe.update([entity])` | | Retake every reflection probe, or the entity's (spread over a few frames each). Error if the entity has no `reflection_probe`. |

```lua
-- A switch that darkens the hall: the probes relearn at once instead of fading over a second.
function on_trigger_enter(self, other)
  scene.find("torch"):set_light_enabled(false)
  light_probes.update()
end
-- The cellar door opened: retake the cellar's reflections.
reflection_probe.update(scene.find("cellar_reflections"))
```

### Baked lightmaps: `lightmaps.*`

The scene's bake (`docs/scene-format.md`, "lightmaps"). Changes apply on the next frame.

| Function | Returns | Notes |
|---|---|---|
| `lightmaps.exists()` | bool | The scene runs with a bake (its `lightmaps` component found the files). |
| `lightmaps.enabled()` / `lightmaps.set_enabled(on)` | bool | Off: static surfaces are lit by the probes and the sky, as without a bake. |
| `lightmaps.intensity()` / `lightmaps.set_intensity(x)` | number | Multiplies the baked light, 0 to 16 (on top of the component's `intensity`). |

### Destruction: `destructible.*` and `e:fracture`

Entities with a `destructible` component (`docs/scene-format.md`, "destructible") break into
pieces on a hard contact (their `strength`) or when a script asks. World coordinates, metres;
impulses in N*s. When the scene has no destruction system these raise the Lua error
"the scene has no destruction system"; a destroyed entity is an error too.

| Function | Returns | Notes |
|---|---|---|
| `destructible.available()` | bool | True when the session has a destruction system (the scene has a `destructible` entity). Probe with it instead of `pcall`; the other functions raise when it is false. |
| `destructible.fracture(e, point, [impulse])` | bool | Breaks `e` now. `point` (vec3, world) is where the force applies; `impulse` (vec3, world, N*s, default `vec3(0, 0, 0)`) is the push the pieces get, spread by distance from the point. False if `e` is not destructible, is already broken or has an impact fracture pending. With `impact_fracture` in the scene file, true means the break was accepted: the effect plays now and `e` breaks around the point a few frames later (`is_pending`). Vectors must be finite. |
| `e:fracture([point], [impulse])` | bool | The same as a method; `point` defaults to the entity's world position. |
| `destructible.is_fractured(e)` | bool | `e` has broken (and was not restored). |
| `destructible.is_pending(e)` | bool | An impact fracture of `e` is waiting for its pieces (a few frames): `e` is still whole and `is_fractured` is false. Always false without `impact_fracture`. |
| `destructible.chunk_count(e)` | integer | Pieces alive from `e`'s break: 0 before it, and again once every piece has expired. |
| `destructible.restore(e)` | bool | Removes every piece of `e` now and puts its whole model back (a level reset), or cancels a pending impact fracture. False if `e` is not destructible or is whole. |

`e:has_component("destructible")` tells whether an entity can break.

```lua
-- Break every wall near a point.
for _, wall in ipairs(scene.entities{ tag = "wall" }) do
  if wall:world_position():distance(blast) < 6 then wall:fracture(blast, vec3(0, 200, 0)) end
end
```

### Audio: `audio.*`, sound values and entity methods

Music, ambience and 3D sound effects. Sound files are paths relative to the simulation folder:
`.wav`, `.ogg` (Vorbis), `.mp3` or `.flac`. Scene files place sounds with the `audio_source` and
`audio_listener` components (`docs/scene-format.md`). main.json sets the bus volumes
(`docs/making-a-simulation.md`, "Sound"). Headless runs, `--frames` runs (unless `--foreground`) and `--mute` open no output
device: everything below still works, but nothing is heard (`audio.has_device()` is false).
`audio.available()` is false only when the session has no audio engine at all; then the other
functions raise "audio is not available".

**Sounds load with the scene.** A clip used by an `audio_source` or listed in the scene file's
top-level `"preload_sounds"` is decoded before the scene starts. `audio.play` of any other file
loads it at that moment, on a worker thread, so the sound starts a few milliseconds late the
first time. List the one-shots your scripts play in `preload_sounds`.

| Function | Returns | Notes |
|---|---|---|
| `audio.available()` | bool | The session has an audio engine. Probe with it instead of `pcall`. |
| `audio.has_device()` | bool | Sound is heard: false in headless runs, `--frames` runs without `--foreground`, and with `--mute`. |
| `audio.play(clip, [opts])` | sound or nil | Plays `clip` once, or looping. `opts` keys, all optional: `position` (vec3, world: makes the sound spatial, attenuated and panned; without it the sound is not positioned, as for music and interface sounds), `volume` (linear gain, 0 to 4, default 1), `pitch` (0.05 to 8, default 1; speed and pitch together), `loop` (default false; a looping sound plays until `stop()`), `bus` (`"sfx"` (default), `"music"` or `"ambient"`), `stream` (decode while playing: long music; default false), `pan` (-1 left to 1 right, non-spatial sounds only), and the spatial settings of `audio_source`: `min_distance`, `max_distance`, `rolloff`, `attenuation`, `doppler`, `velocity` (vec3, m/s, for doppler). Returns nil when the sound did not start: a spatial one-shot too far away to be heard, or every voice busy (a warning says so). A missing file, an unknown key or an out-of-range value is an error. |
| `audio.stop_all()` | | Stops every sound of the scene, `audio_source` components included (5 ms fade). |
| `audio.set_bus_volume(bus, v)` | | `bus`: `"master"`, `"music"`, `"sfx"` or `"ambient"`; `v`: 0 to 4. Starts from main.json's `audio` values. |
| `audio.bus_volume(bus)` | number | |
| `audio.pause_all()`, `audio.resume_all()` | | Pauses what is playing now (a pause menu) and resumes it where it was. Sounds started while paused play normally. |
| `audio.paused()` | bool | |
| `s:stop()` | | `s` is what `audio.play` returned. Safe to call on a sound that has already ended; that is also true of the other `s:` methods. |
| `s:is_playing()` | bool | False once it has ended or been stopped. |
| `s:set_volume(v)`, `s:set_pitch(p)` | | Same ranges as the options; apply at once. |
| `s:set_position(p)` | | Moves a spatial sound (vec3, world). |
| `e:has_audio_source()` | bool | Same as `e:has_component("audio_source")`. |
| `e:play_sound()` | bool | (Re)starts the entity's `audio_source` from the beginning. False if its clip failed to load. |
| `e:stop_sound()` | | |
| `e:sound_playing()` | bool | |
| `e:audio_source()` | table | `{ clip, volume, pitch, loop, autoplay, spatial, stream, bus, min_distance, max_distance, rolloff, attenuation, doppler }` |
| `e:set_audio_source(t)` | | Changes the given fields, with the same names and ranges as the scene file. On an entity without the component it adds one, and `clip` is then required. `volume` and `pitch` apply at once. `clip`, `stream`, `bus`, `spatial` and `loop` restart a playing sound. The distance settings apply from the next start. |

The `e:` methods other than `set_audio_source` are errors on an entity without an
`audio_source`. They are not named `play` and `stop` because those belong to particle effects.
An `audio_source` follows its entity every frame, also when the entity is a child of a moving
one. A destroyed entity's sound stops.

```lua
-- A pickup: a short spatial sound where the item was, with a little pitch variation.
audio.play("assets/sounds/pickup.wav", { position = self.entity:world_position(), pitch = random.range(0.95, 1.08) })

-- Impact sounds from physics: louder and lower the harder the hit (info.speed is in m/s).
function on_collision(self, other, info)
  if info.speed < 1.5 then return end
  local strength = math.min(info.speed / 20, 1)
  audio.play("assets/sounds/impact.wav", { position = info.point, volume = 0.3 + 0.9 * strength, pitch = 1.15 - 0.3 * strength })
end

-- A pause menu: turn the music down and freeze the rest.
audio.set_bus_volume("music", 0.3)
audio.pause_all()

-- A looping engine hum whose pitch follows the speed.
self.hum = audio.play("assets/sounds/engine.ogg", { position = self.entity:world_position(), loop = true })
self.hum:set_pitch(0.8 + speed / 30)
self.hum:set_position(self.entity:world_position())
```

### Exposure: `exposure.*`

The image's brightness (`docs/scene-format.md`, "environment" and "auto_exposure"). Changes apply
on the next frame.

| Function | Returns | Notes |
|---|---|---|
| `exposure.auto()` / `exposure.set_auto(on)` | bool | The automatic exposure (eye adaptation): the scene's `auto_exposure` until a script switches it on or off. |
| `exposure.offset()` / `exposure.set_offset(ev)` | number | Stops added on top of the scene's exposure, -8 to 8 (fades, flashes); the automatic exposure adapts on top. Error outside the range. |
| `exposure.adaptation()` | number | Stops the automatic exposure adds right now (measured on the GPU, a few frames late; 0 when off). |

```lua
-- Fade to black over a second when the level is won.
local t = 0
function update(self, dt)
  t = math.min(t + dt, 1)
  exposure.set_offset(-8 * t)
end
```

### Log: `log.info(...)`, `log.warn(...)`, `log.error(...)`, `print(...)`

Arguments are joined like `hud.text` (the same number formatting). Lines go to the engine log,
prefixed with the script and entity: `[scripts/rotate.lua (bottle)] message`. `print` is
`log.info`.

### Modules: `require(name)`

`require("util.math")` loads `scripts/util/math.lua` once per scene and returns the value that
the module returns. Names may contain only letters, digits, `_`, `-` and `.` (which separates
folders). A file outside `scripts/` cannot be loaded. The module is shared by all scripts of the
scene (module-level tables are shared state). When a module file changes, every script instance
reloads.

## Script lifecycle in one place

1. The scene loads. Every entity with a `script` gets an instance: its own environment (its
   own globals) and its own `self`. Instances are built in scene-file order; the top level of the
   script runs; then `on_start(self)` runs for each.
2. Every frame: for each fixed step `on_fixed_update(self, dt)`, the physics step and the physics
   callbacks; then timers, then `on_update(self, dt)`, then messages, then destruction.
3. `on_destroy(self)` runs when the entity is destroyed (end of that frame) or the scene
   unloads. Timers of the instance are cancelled.
4. An error in a callback disables that instance (it stops receiving callbacks, timers and
   messages) until its script file changes.

## HUD and debug overlay

- `hud.text` is the simulation HUD: large text centred at the top of the window on a subtle panel,
  drawn every frame that a script calls it (the text is cleared at the start of each frame).
  There are no fonts, positions or styles yet; it is a stopgap until there is simulation UI.
- **F1** toggles the engine's debug overlay (frame statistics and a "Rendering" window). The start
  state is `render.show_debug_overlay` in `main.json` (default true); the environment variable
  `ENGINE_DEBUG_OVERLAY=0|1` overrides it. The HUD is drawn either way. A screenshot shows what
  is on screen, so a simulation that wants clean screenshots sets `"show_debug_overlay": false`.
- **F2** (debug builds) switches between the scene camera and the engine's debug orbit camera
  (which starts from the scene camera's view). The scene camera always drives the view otherwise;
  the engine never moves it, so scripts can use the mouse and keys freely. Without a camera in
  the scene, the orbit camera is used.
- **U** toggles the physics debug view: wireframes of the colliders within 25 m of the camera
  (static green, dynamic orange, sleeping blue, kinematic purple, triggers yellow, characters cyan).
  The engine builds the lines; drawing them in the overlay is still to come in the renderer.

## Sandbox

These are not available: `io`, `os.execute` and the rest of `os` except `os.clock`,
`os.time`, `os.date` and `os.difftime`, `loadfile`, `dofile`, `load`, `string.dump`
(bytecode), `debug`, `package` and `collectgarbage`. The engine replaces `require` with
the version above. Scripts cannot read or write files, start processes or reach outside the
simulation folder. Lua runs with the generational garbage collector, which has short pauses for
per-frame garbage. Each script instance has its own global environment; global variables are not
shared between scripts (use `e:script()`, messages or `require`d modules).

## Errors never stop the engine

A syntax error, a runtime error, a bad call into the engine API (wrong argument type or value,
destroyed entity, a component the entity does not have, unknown key name) or a missing file is
logged once with file:line, entity and callback. That one instance is then disabled. The other
scripts keep running:

    Script error: scripts/rotate.lua (entity "bottle") in on_update: scripts/rotate.lua:7: attempt to index a nil value (local 'axis'); this script instance is disabled until the script is reloaded

When an error is raised inside an engine function, the engine adds the first Lua frame of
the traceback: `... (at scripts/player.lua:12)`. Typical messages:

    entity:set_fov(degrees): expected a vertical field of view in [1, 179]
    entity:fov(): entity "plain" has no camera component
    entity:position() called on an entity that was destroyed
    unknown key name "spacebar" (see engine/scripting/README.md for the names)

An endless loop is stopped by an instruction budget: 200 million instructions per callback,
checked every 10,000 instructions (`ScriptContext::instruction_budget`). The instance is then
disabled in the same way. Functions that report failure as a value, not an error:
`scene.spawn` (`nil, message`), `scene.send` (`false`). Look for `Script error:` in the log when
a simulation does not behave.

## Hot reload

When a script file changes, every instance that uses it is rebuilt with the new code and
a new `self`, and `on_start` runs again. The state of the entity (transform and
components) is kept; the instance's timers are cancelled (the new `on_start` can make them
again). Instances that an error disabled run again, so fixing the file is enough. When a
`require`d module changes, every instance reloads. Scene files reload as described in
`docs/scene-format.md` (all instances start again from the scene file).

## Performance

Calling a callback does not allocate on the C++ side: references are created when the
instance is built. The script's own Lua code can allocate in the Lua heap (tables, string
concatenation, `vec3` values). Keep per-frame garbage small: store `vec3` values in
`self` in `on_start` and reuse them.

## Adding bindings (for engine-tooling)

1. Put each API area in its own `bindings/<Area>.cpp` with a `void bind_<area>(ScriptHost::Impl&)`.
   Declare the function in `bindings/Bindings.h`, call it in `ScriptHost::init`, and add the
   file to `engine/CMakeLists.txt`.
2. Start the file with a comment that lists the Lua functions and their arguments and
   results, and add them to the API section of this README.
3. Make a global table for the area (`host.lua.create_named_table("audio")`), or add methods
   to the `entity` usertype for each-entity features. Use `snake_case` names. Mirror the
   scene-file key names where a concept exists in both.
4. Report a bad call by throwing `sol::error("what is wrong; what was expected")`. Never call
   `luaL_error` or `lua_error` from C++ code that has destructors to run. sol2 turns the
   exception into a Lua error, and the host logs it with the script position.
5. Look up entities through `LuaEntity` and call `require_alive()` before you touch
   components. Destruction is deferred, so an entity stays valid until the end of the frame.
6. Do not load files or allocate per call in hot paths. Resolve names and tables at bind
   time, as `Input.cpp` does with its name maps. Pass engine services through
   `ScriptContext`, which uses pointers and `std::function` callbacks. Do not include
   platform or renderer headers in this folder.
7. Add a Catch2 test in `tests/scripting/` that runs Lua through `ScriptHost::run_string`
   or a script in a `TempGameFolder`.
