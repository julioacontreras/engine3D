# examples

Sample simulation folders that the engine opens, for example `engine examples/hello/`.
A simulation folder holds `main.json`, `scenes/`, `scripts/` and `assets/` and contains no C++
(see "Simulation Project Structure" in `docs/plan.md`). **To make a simulation of your own, start with
[docs/making-a-simulation.md](../docs/making-a-simulation.md)**: the folder layout, a complete minimal
example, recipes (first-person camera, collectibles, score), how to run and screenshot a simulation,
and common errors.

- `hello/`: `main.json`, `scenes/main.json` (environment, camera, the WaterBottle) and
  `scripts/rotate.lua`, which spins the bottle. The smallest complete simulation: scene, script, assets.
- `hello/assets/WaterBottle/`: CC0 textured glTF (Khronos sample asset, by Microsoft), kept
  in the repository.
- `sponza/`: the rendering reference scene (Phase 3): Sponza with a sky HDRI, sun shadows
  and KTX2 textures; since Phase 10a lit with bounced light (a `light_probes` volume and four
  `reflection_probe` boxes, also in `collector/` and `animation/`); since Phase 10b Sponza and the
  collector use baked lightmaps: run `engine examples/sponza --bake-lighting` (and the same for
  `examples/collector`) after fetching the assets (the bake is not stored: `baked/` is ignored). `main.json` and `scenes/main.json` are in the repository; the assets are
  downloaded (below).
- `collector/`: a first-person collector simulation (Phase 4, physics in Phase 7): walk through Sponza
  (a solid level mesh; Space jumps) and collect 12 floating water bottles (triggers) against the
  clock, then a win scene. Only JSON scenes and Lua scripts. **Needs
  `python3 -I tools/fetch_test_assets.py` first** (it copies Sponza, the sky and the bottle into
  the gitignored `collector/assets/`; run it after `--ktx` to get the KTX2 Sponza). Sound: a wind
  ambience and streamed music (`audio_source` entities in the scenes), a spatial chime at each
  bottle (`scripts/bottle.lua`) and a fanfare on the win (`scripts/game.lua`).
- `effects/`: the particle effects showcase (Phase 6c): Sponza with a campfire, torches, chimney
  smoke, forge sparks, a magic bolt with trail and impact bursts, and rain or snow and wind on
  keys (R, T, G, F). Effect files in `effects/`, scripts in `scripts/`. **Needs
  `python3 -I tools/fetch_test_assets.py` first** (copies Sponza and the sky into the gitignored
  `effects/assets/`).
- `animation/`: the animation showcase (Phase 8): a third-person fox in Sponza. WASD moves
  relative to the camera, Shift runs, Space jumps, the mouse orbits; the fox's speed drives a
  walk/run blend in a state machine (`animations/fox.json`), and the camera keeps out of walls.
  CesiumMan walks a circle nearby. `scenes/night.json` is the same at night: three lanterns
  (point lights, one swinging on a Lua pendulum, `scripts/lantern_swing.lua`) and a street lamp
  (spot light) cast shadows, the fox's and CesiumMan's included (run it with
  `--scene scenes/night.json`). **Needs `python3 -I tools/fetch_test_assets.py` first**
  (copies the Fox, CesiumMan, Sponza and the sky into the gitignored `animation/assets/`).
- `ocean/`: the ocean showcase (Phase 9b): the Fox on the beach of a procedural island
  (`terrain` with `island`) in an endless FFT sea at sunset, crates and barrels floating in the
  surf (`buoyancy`); deep water makes the fox swim; keys 1 / 2 / 3 set a calm, fresh or strong
  wind. `scenes/viewer.json` is a free camera (`scripts/viewer.lua`). **Needs
  `python3 -I tools/fetch_test_assets.py` first** (copies the Fox and generates the crate and
  barrel into the gitignored `ocean/assets/`).
- `vegetation/`: the vegetation showcase (Phase 9c): the Fox in a valley of the terrain example's
  landscape with GPU grass, broadleaf groves in the meadows, a pine forest on the slopes that
  turns into impostors toward the horizon, ferns and boulders, all swaying in a shared `wind`;
  volumetric clouds and a `weather` component: `scripts/weather.lua` cycles clear, cloudy, rain,
  storm (lightning) and fog every minute with 15 s blends (keys 1 clear, 2 cloudy, 3 rain, 4 fog,
  5 storm, 6 snow, 0 back to the cycle).
  `scenes/viewer.json` is a free camera. **Needs `python3 -I tools/fetch_test_assets.py` first**
  (copies the Fox, generates the pine and broadleaf trees with their textures, and downloads the
  CC0 Poly Haven boulder and fern into the gitignored `vegetation/assets/`).

- `fluid/`: the fluid showcase (Phase 9d): a courtyard with a sunken pool of GPU particle water
  (about 20k particles), a fountain, a wooden bucket of water hanging over the pool (T tips it), a
  dam break (B), balls to throw into the water (Space), a spout (P), a plughole (D) and a refill
  (R); arrows and W/S move the orbit camera. The script property `demo` runs all of it on a
  timeline (for unattended runs). **Needs `python3 -I tools/fetch_test_assets.py` first**
  (generates the courtyard, fountain, bucket and ball with their textures into the gitignored
  `fluid/assets/`).

- `destruction/`: the destruction showcase (Phase 11): a courtyard with brick walls and stone
  pillars that break into Voronoi pieces. A first-person view: WASD and the mouse move, a click
  (or Space) fires a cannonball (a wall breaks when the ball delivers its `strength`), E detonates
  everything that is still whole by script (the back wall has `strength: 0`: only scripts break
  it) and R restores the courtyard. The script property `demo` runs it on a timeline. Without the
  destruction system (a build before Phase 11 is merged) the scene still loads and the script
  logs a warning. Sound: cannonballs thud louder the harder they hit (`scripts/ball.lua`, from
  `on_collision`'s `info.speed`), every break plays a debris clatter at its position
  (`scripts/main.lua`), and wind plays in the background. **Needs `python3 -I tools/fetch_test_assets.py` first** (generates the ground,
  wall, pillar and cannonball with their textures into the gitignored `destruction/assets/`).

- `drone/`: a spherical sentinel drone, modelled entirely by code
  (`tools/make_drone.py`, pure Python: geometry, painted PBR textures, three node-animation clips
  `Idle`, `Deploy` and `Fire`), and an arena to fly it in (`scenes/arena.json`, the start scene):
  the mouse aims, WASD moves, Space and C go up and down, Shift boosts, a click fires plasma bolts
  (`scripts/pilot.lua`, `scripts/bolt.lua`) that break the destructible walls and pillars, R rebuilds
  them and Tab frees the mouse. The script property `demo` turns and fires on its own (for unattended
  runs). `scenes/main.json` is a studio showcase of the model. `assets/drone/drone.glb` is in the
  repository (regenerate it with `python3 examples/drone/tools/make_drone.py`). **Needs
  `python3 -I tools/fetch_test_assets.py` first** for the arena pieces, sounds and HDR (copied
  into the gitignored `drone/assets/arena/`, `assets/sounds/` and `assets/environment/`).

- `virtual_geometry/`: the virtual geometry showcase (2026-12-15): a valley of 640 dense rocks
  (0.33 M triangles each), 24 relief columns (1 M) and a 1.3 M-triangle hero rock, about 235 M
  triangles instanced, drawn by cluster with a per-pixel level of detail (see "Virtual geometry"
  in `engine/rendering/README.md`). A free camera (`scripts/fly.lua`: WASD and the mouse);
  `scenes/flythrough.json` flies a loop on its own (for measurements). Compare with the overlay's
  "Virtual geometry" checkbox (or `ENGINE_VIRTUAL_GEOMETRY=0`) and look at the clusters with
  debug view 19 (`ENGINE_DEBUG_VIEW=19`); the "Visibility buffer" and "Software raster"
  checkboxes (or `ENGINE_VGEO_VISIBILITY=0`, `ENGINE_VGEO_SOFTWARE=1`) switch the Phase B paths.
  **Needs `python3 -I tools/fetch_test_assets.py`
  first** (generates the models, no downloads, into the gitignored `virtual_geometry/assets/`);
  the first run builds the cluster cache in `baked/` (seconds per model).

- `scan_cove/`: real scans as virtual geometry (2026-12-15): a cove ringed by cliffs, with rock
  shelves, boulders in the shallows and a strip of coastline, built from four CC0 Poly Haven scans
  of the "Smugglers Cove" collection (0.5 to 1.5 M triangles each, about 49 M instanced), with the
  FFT ocean, volumetric clouds and fog. `scripts/fly.lua` as in `virtual_geometry/`;
  `scenes/flythrough.json` flies a loop around the cove. **Needs
  `python3 -I tools/fetch_test_assets.py` first** (downloads the scans, about 165 MB with 2k
  textures, SHA256-pinned, into the gitignored `scan_cove/assets/scans/`).

- `lake/`: "Embalse", the terrain-water showcase (2026-12-16): a mountain reservoir behind a concrete
  dam in a pine valley, on the shallow-water `water` component (a real mass-conserving simulation on the
  terrain, with a river, a drain and rain). Opening the bell-mouth spillway (key 3) drains the lake in
  about 75 s through a whirlpool and uncovers a drowned stone village with a church bell tower, an old
  road and a bridge, while the water rushes out below the dam; a storm (key 5) refills it. Keys: 1
  motorboat, 2 kayak (W/S/A/D), 4 a race of 1,000 paper boats down the river, 6 free camera, 7
  overview, T light (morning, midday, sunset), V camera, R restart, 8 whirlpool close-up
  (`scenes/spillway.json`); click the water for a ripple; a panel has the same buttons plus wind,
  clarity, spillway gate and rain sliders. The script property `demo` of the `director` entity runs
  the whole story unattended. The terrain heightmap, the old road and all props are generated by
  `lake/tools/make_valley.py` and `make_props.py` (pure Python); `tools/make_scene.py` writes the scenes
  from the valley's key coordinates. **Needs `python3 -I tools/fetch_test_assets.py` first** (runs the
  tools, generates the pine and sounds and copies the Poly Haven boulder into the gitignored
  `lake/assets/`).

## Test assets (not in the repository)

Test assets are for local testing only. They are not stored in the repository and not
distributed with the engine; their folders are gitignored (`sponza/assets/`,
`hello/assets/environment/`). Download them, with SHA256 checks, with:

    python3 -I tools/fetch_test_assets.py                 # about 60 MB
    python3 -I tools/fetch_test_assets.py --ktx PATH/ktx  # also build the KTX2 Sponza

`--ktx` encodes Sponza's textures to KTX2 / Basis Universal (UASTC) with the KTX-Software
`ktx` CLI and writes `sponza/assets/Sponza/Sponza_ktx2.gltf`, which `sponza/scenes/main.json`
uses. Without it, change the scene's `mesh_renderer.model` to `assets/Sponza/Sponza.gltf`
(PNG/JPEG textures). The
script's header lists each asset's source URL and license and how to get the `ktx` CLI.

The script also generates the example sounds (`tools/generate_sounds.py`: synthesized WAV files,
no downloads) into `collector/assets/sounds/` and `destruction/assets/sounds/`.

Without the downloads the examples still run: a missing environment map falls back to the
built-in sky (with a warning), and a missing model falls back to the test triangle.

## Format

Guide: [docs/making-a-simulation.md](../docs/making-a-simulation.md). Scenes:
[docs/scene-format.md](../docs/scene-format.md). Scripts (the Lua API reference):
[engine/scripting/README.md](../engine/scripting/README.md). `main.json`: `engine/core/GameConfig.h` (also described in the guide).
The Phase 2-3 keys `preview_model`, `environment`, `environment_rotation` and `camera` were
removed; scenes provide models, the environment and the camera.
