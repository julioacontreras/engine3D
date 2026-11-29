# scripting

Gameplay scripting in Lua 5.4, with sol2 bindings. The Lua and sol2 types stay in this folder.
`ScriptHost.h` is the only public header, and it has no Lua types.

| Path | What |
|---|---|
| `ScriptHost.h/.cpp` | One sandboxed Lua state per scene: lifecycle, error policy, `require`, hot reload. |
| `ScriptHostImpl.h` | Internal state that the binding files share (sol2 types). |
| `bindings/Bindings.h` | Internal: the `bind_*` functions, `LuaEntity`, and the conversions between Lua values and `PropertyValue`. |
| `bindings/<Area>.cpp` | One file for each API area: `Log`, `Math`, `Time`, `Input`, `Entity`, `Scene`, `Hud`. |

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
| `on_start(self)` | Once, before the first step or update of the instance. It also runs for entities spawned during play, and again after a hot reload of the script. |
| `on_fixed_update(self, dt)` | For every fixed simulation step (60 Hz, `FixedTimestep`). A frame can have 0 to 8 steps. `dt` is the step length. Use it for simulation, and later for physics. |
| `on_update(self, dt)` | Once per frame. `dt` is the frame time in seconds, limited to 100 ms after a hitch. |
| `on_destroy(self)` | When the entity is destroyed or the scene unloads (scene switch, reload, quit). |

The order of one frame: hot reload and scene switch, then `on_start` for new instances,
then the fixed steps, then `on_update`, then the end-of-frame destruction, then the world
transforms, then rendering.

A script can also return a table of callbacks (`return { on_update = function(self, dt) ... end }`).
The engine then uses that table instead of the script's globals.

### `self`

- `self.entity`: the entity (see below). `self.id`: its id string.
- Each key in `properties` in the scene file: arrays become Lua sequences (`self.axis[1]`),
  objects become tables.
- Your own state: `self.score = 0`. It lasts until the script reloads.

`entity` and `id` are reserved names. Do not use them as property names.

## API

### Entities: `scene.find(id)`, `self.entity`, ...

| Function | Meaning |
|---|---|
| `e:id()`, `e:name()`, `e:valid()` | Id, display name (or nil), and false once the entity is destroyed. |
| `e:position()`, `e:set_position(v)` | Local position (relative to the parent), as a `vec3`. |
| `e:rotation()`, `e:set_rotation(v)` | Local rotation as Euler degrees `vec3(pitch, yaw, roll)`, the same as in scene files. |
| `e:scale()`, `e:set_scale(v or s)` | Local scale. |
| `e:translate(v)` | Moves by `v` in the parent's space. |
| `e:rotate(axis, degrees)` | Rotates about a local axis. |
| `e:world_position()`, `e:forward()`, `e:right()`, `e:up()` | World values at the start of the frame (the transforms update once per frame, after `on_update`). `forward()` is world -Z. |
| `e:parent()`, `e:set_parent(p or nil)` | Hierarchy. The local transform is kept. A cycle is an error. |
| `e:destroy()` | Destroys the entity and its children at the end of the frame. |

Calling a method other than `valid()` or `id()` on a destroyed entity is a Lua error.
`e1 == e2` compares entities, and `tostring(e)` gives `entity("id")`.

### Scene: `scene.*`

| Function | Meaning |
|---|---|
| `scene.name()` | The scene's `"name"`. |
| `scene.find(id)` / `scene.find_by_name(name)` | An entity, or nil. |
| `scene.spawn(desc)` | Creates an entity from a table in the same form as an entity in a scene file (see `docs/scene-format.md`). `vec3` values and entities are accepted where the file has `[x, y, z]` and ids. `"id"` is optional. Returns the entity, or `nil, message` on error. A `mesh_renderer.model` must already be used by the scene file: models load only at scene load in Phase 4. A hidden entity (`"visible": false`) preloads a model. The world transform of the new entity is ready at the end of the frame. |
| `scene.destroy(e)` | The same as `e:destroy()`. |
| `scene.load(path)` | Switches to another scene file (relative to the game folder) after this frame. If the scene does not load, the current scene keeps running. |

### Math: `vec3`

`vec3(x, y, z)`, `vec3(s)`, `vec3()`; fields `x`, `y`, `z`; `+ - * /` (with numbers or,
for `*`, component-wise with another vec3), unary `-`, `==`, `tostring`; methods
`length()`, `normalized()`, `dot(w)`, `cross(w)`, `lerp(w, t)`, `distance(w)`.
Lua's `math` library is available as well.

### Input: `input.*`

The state of the current frame. Keys are physical positions on a US layout.

| Function | Meaning |
|---|---|
| `input.key_down(k)`, `key_pressed(k)`, `key_released(k)` | Held, went down this frame, went up this frame. |
| `input.mouse_down(b)`, `mouse_pressed(b)`, `mouse_released(b)` | `b`: `"left"`, `"middle"`, `"right"`, `"x1"`, `"x2"`. |
| `input.mouse_position()` | `x, y` in window points. |
| `input.mouse_delta()`, `input.mouse_wheel()` | `dx, dy` and the wheel movement this frame. |
| `input.set_mouse_captured(on)` | Hides the cursor and keeps it in the window. Mouse motion then arrives only through `mouse_delta()` (mouse look). Returns true if it worked. `input.mouse_captured()` returns the current state. |
| `input.gamepad_connected([slot])` | `slot` 0-3, default 0. |
| `input.gamepad_down(b, [slot])`, `gamepad_pressed`, `gamepad_released` | `b`: `"south"` (also `"a"`), `"east"` (`"b"`), `"west"` (`"x"`), `"north"` (`"y"`), `"back"`, `"guide"`, `"start"`, `"left_stick"`, `"right_stick"`, `"left_shoulder"`, `"right_shoulder"`, `"dpad_up"`, `"dpad_down"`, `"dpad_left"`, `"dpad_right"`. |
| `input.gamepad_axis(a, [slot])` | `a`: `"left_x"`, `"left_y"`, `"right_x"`, `"right_y"` in [-1, 1] (+Y is down), `"left_trigger"`, `"right_trigger"` in [0, 1]. No dead zone. |

Names ignore case, `_` and spaces. Key names: `"a"`-`"z"`, `"0"`-`"9"`, `"f1"`-`"f12"`,
`"space"`, `"enter"` (`"return"`), `"escape"` (`"esc"`), `"tab"`, `"backspace"`, `"left"`,
`"right"`, `"up"`, `"down"`, `"left_shift"` (`"shift"`), `"left_ctrl"` (`"ctrl"`),
`"left_alt"` (`"alt"`), `"right_shift"`, and the other names in
`engine/platform/InputTypes.cpp`. An unknown name is a Lua error that names it.

The development build quits on Escape (`ApplicationConfig::exit_on_escape`).

### Time: `time.*`

`time.delta()` (this frame), `time.fixed_delta()` (step length), `time.elapsed()` (seconds
since the scene started), `time.frame()` (frames since the scene started).

### Text on screen: `hud.text(...)`

`hud.text("Bottles: ", n, "/", total)` shows a line at the top centre of the window for
the current frame. Call it every frame in `on_update`. The arguments are joined like
`print`, and the text is limited to 4 KB per frame. This is a temporary solution until
there is in-game UI: the debug overlay draws it with its own font.

### Log: `log.info(...)`, `log.warn(...)`, `log.error(...)`, `print(...)`

Lines go to the engine log, prefixed with the script and entity:
`[scripts/rotate.lua (bottle)] message`.

### Modules: `require(name)`

`require("util.math")` loads `scripts/util/math.lua` once per scene and returns the value
that the module returns. Names may contain only letters, digits, `_`, `-` and `.` (which
separates folders). A file outside `scripts/` cannot be loaded. When a module file
changes, every script instance reloads.

## Sandbox

These are not available: `io`, `os.execute` and the rest of `os` except `os.clock`,
`os.time`, `os.date` and `os.difftime`, `loadfile`, `dofile`, `load`, `string.dump`
(bytecode), `debug`, `package` and `collectgarbage`. The engine replaces `require` with
the version above. Lua runs with the generational garbage collector, which has short
pauses for per-frame garbage.

## Errors never stop the engine

A syntax error, a runtime error, a bad call into the engine API (wrong argument type,
destroyed entity, unknown key name) or a missing file is logged once with file:line,
entity and callback. That one instance is then disabled. The other scripts keep running:

    Script error: scripts/rotate.lua (entity "bottle") in on_update: scripts/rotate.lua:7: attempt to index a nil value (local 'axis'); this script instance is disabled until the script is reloaded

When an error is raised inside an engine function, the engine adds the first Lua frame of
the traceback: `... (at scripts/player.lua:12)`. An endless loop is stopped by an
instruction budget: 200 million instructions per callback, checked every 10,000
instructions (`ScriptContext::instruction_budget`). The instance is then disabled in the
same way.

## Hot reload

When a script file changes, every instance that uses it is rebuilt with the new code and
a new `self`, and `on_start` runs again. The state of the entity (transform and
components) is kept. Instances that an error disabled run again, so fixing the file is
enough. Scene files reload as described in `docs/scene-format.md`.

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
