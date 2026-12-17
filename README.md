<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/media/logo/logo-dark.svg">
    <img src=".github/media/logo/logo-light.svg" alt="Lightning Simulator 3D Engine" width="520">
  </picture>
</p>

[![CI](https://github.com/julioacontreras/engine3D/actions/workflows/ci.yml/badge.svg)](https://github.com/julioacontreras/engine3D/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)
![Metal](https://img.shields.io/badge/Metal-macOS-lightgrey.svg)
![Vulkan](https://img.shields.io/badge/Vulkan-Windows%20%7C%20Linux-AC162C.svg)

Engine: an AI-native 3D world simulation engine
===============================================

**A high-performance, AI-native engine for simulating 3D worlds, written in C++20 and open source.**

The engine rests on three pillars:

1. **Real-time simulation of physical worlds.** Oceans, fluids, terrain, weather, vegetation and
   destruction run together in one scene, on top of Jolt Physics.
2. **A GPU-driven renderer.** Virtual geometry, DDGI global illumination, GPU culling, level of
   detail and a render graph keep large, dense worlds fast.
3. **Development driven by agents.** A simulation is declared in JSON scenes and Lua scripts, with
   no C++ and no build step, and it reloads while it runs. Runs can be headless and repeatable,
   so scripts, CI and AI agents can drive a simulation and check it frame by frame.

The third pillar is what sets the engine apart. Because a world is plain files and a run can be
repeated without a window, an agent can do more than write code: it can build a world, run it,
look at the result, change parameters and check the simulation again, in a loop. The editor
(`engine my-simulation --editor`) is the first step: it puts a chat with Claude Code next to the
running simulation, so you describe a change in plain words and the simulation updates as Claude
edits its files. The editor also makes the assets of a world, from a sketch to a finished element
(see below).

[![The editor with the scan_cove example at medium render quality](.github/media/editor-scan-cove.jpg)](.github/media/editor-scan-cove.jpg)

<sub>The editor with `examples/scan_cove` at the **medium** render quality: a cove built from real
photogrammetry scans (cliffs and rocks of about 49 M instanced triangles, drawn as virtual geometry),
an FFT ocean with foam around the rocks, and volumetric clouds. Rendered headless at 2560x1440 with
`ENGINE_RENDER_QUALITY=medium engine examples/scan_cove --scene scenes/flythrough.json --editor --headless --frames 600 --screenshot shot.png`.</sub>

**From a sketch to an asset.** In the editor's **Elements** tab, each row is something the world
needs: a 3D model, a scene, a piece of UI or a particle effect, described in a prompt. **Draw...**
opens the Sketch window: you draw the shape by hand, and an image model turns the sketch and the
prompt into a reference image. By default the model (FLUX.2 Klein 4B, through stable-diffusion.cpp)
runs on your computer: no account, no cost, and nothing leaves the machine. **Create** then asks
Claude Code to build the element from the prompt, the sketch and the reference image, together with
a small scene that shows it alone. You check it with **View** and ask for changes in the chat. A
rough idea becomes a part of the simulation without leaving the editor.

[![The Sketch window: a hand-drawn house next to the reference image generated from it](.github/media/editor-sketch-house.jpg)](.github/media/editor-sketch-house.jpg)

<sub>The Sketch window with **Compare** on: a hand-drawn house (left) and the reference image that
the built-in generator made from it and the prompt (right), in the Stylized 3D style, in about
four minutes on an M3 Pro (most of it loading the models). The simulation is a copy of
`examples/hello` with one Elements row. Rendered headless at 2560x1440 with
`ENGINE_EDITOR_SKETCH=1 ENGINE_EDITOR_SKETCH_GENERATE=1 ENGINE_HEADLESS_HZ=60 engine house --editor --headless --frames 36000 --screenshot shot.png`.</sub>

This README is for people who build the engine from source or work on it. To make a simulation,
start with [docs/making-a-simulation.md](docs/making-a-simulation.md). The full specification is in
[docs/plan.md](docs/plan.md).

## ✨ Features

Every row below is implemented and runs in the examples. The details of each system are in
[engine/rendering/README.md](engine/rendering/README.md) and the READMEs of the other modules.

### Rendering

| Feature | What it does |
|---|---|
| **Backends** | Metal on macOS. Vulkan on Windows and Linux, and on macOS through MoltenVK. Shaders are written in Slang and compiled ahead of time. In debug builds, shaders reload while the simulation runs. |
| **Render graph** | Builds the frame from passes and reuses transient GPU memory between them (aliasing). |
| **PBR materials** | glTF metallic-roughness: base color, metallic-roughness, **normal maps**, ambient occlusion maps and emissive, with alpha mask and double-sided materials. When a model has no tangents, MikkTSpace tangents are generated. |
| **Lighting** | Cook-Torrance (GGX) lighting with multiple-scattering energy compensation. One sun, up to 8 point and spot lights (`KHR_lights_punctual`), and image-based lighting from an HDRI. |
| **Shadows** | Four cascaded shadow maps for the sun (1024² to 4096² per cascade), shadows for point and spot lights, and contact shadows. |
| **Global illumination** | Light probes: a DDGI irradiance volume with ray-traced updates, and reflection probes. Baked lightmaps (`--bake-lighting`, with a denoiser). |
| **Atmosphere** | Procedural sky, volumetric fog and volumetric clouds. |
| **Post-processing** | Ambient occlusion (GTAO), screen-space reflections, bloom, tone mapping and automatic exposure. |
| **Anti-aliasing and upscaling** | Temporal anti-aliasing (TAA), temporal upscaling with MetalFX, and a spatial upscaler. |
| **Level of detail (LOD)** | Up to 3 simpler versions of each mesh, made with meshoptimizer when the asset loads. The level is chosen by its screen-space error, with hysteresis and a dithered cross-fade between levels. Shadows use their own LOD selection. |
| **Virtual geometry** | Dense static models drawn as clusters, with the level of detail chosen on the GPU per cluster. A visibility buffer and a software rasterizer are available. The example draws about 235 M instanced triangles. |
| **GPU-driven culling** | Frustum culling and Hi-Z occlusion culling on the GPU, and draw batching. |
| **Impostors** | Distant trees are drawn as camera-facing images, so forests reach the horizon. |
| **Textures** | PNG and JPEG, and KTX2 with Basis Universal, with mipmaps. |
| **GPU particles** | Effects defined in JSON files: emitters (meshes included), collision with physics shapes, and flipbook animations. |
| **Render quality presets** | `low`, `medium` and `high` in one setting (see below). |
| **Debugging** | Debug overlay with GPU timings, debug views (LOD, clusters and others) and a physics view. |

### Simulation

| Feature | What it does |
|---|---|
| **Terrain** | Procedural or heightmap terrain, up to 4097² heights, with GPU level of detail. Erosion (also while the simulation runs), holes and several terrains in one scene. Physics height fields are made from the same heights. |
| **Ocean** | An FFT ocean, buoyancy for floating bodies, and local detail near the camera. |
| **Vegetation** | GPU grass that bends where characters walk, trees with colliders, and wind shared by all vegetation. |
| **Weather** | Clear, cloudy, rain, snow, fog and storm (lightning and thunder), with blends between them and rain occlusion. |
| **Fluid** | GPU position-based fluid with about 20k particles in the example (up to 128k), a screen-space water surface, and two-way interaction with rigid bodies. |
| **Physics** | Jolt Physics: rigid bodies, colliders (convex hulls and triangle meshes), character controllers, triggers, and raycasts and shape casts. |
| **Destruction** | Voronoi fracture of walls and pillars, also while the simulation runs. |
| **Animation** | Skinning, clip blending, state machines, root motion, inverse kinematics (IK) and morph targets. |
| **Audio** | Music, ambience and 3D positional sound effects (miniaudio). |

### Authoring and automation

| Feature | What it does |
|---|---|
| **Simulation folders** | JSON scenes, sandboxed Lua 5.4 scripts and glTF 2.0 assets. No C++ and no build step. |
| **Hot reload** | Scenes, scripts, effects, animation state machines and assets reload while the simulation runs. |
| **Asynchronous loading** | Assets are decoded on worker threads and uploaded to the GPU over several frames. |
| **Editor** | A chat with Claude Code, and the tabs Simulation, Scene, Design, Code, Elements and Particles. See [docs/editor.md](docs/editor.md). |
| **Sketch to asset** | In the Elements tab: draw a sketch, turn it into a reference image with a local image model (or ComfyUI, or Stability AI), and let Claude Code build the 3D model, scene, UI or particle effect from it, with a preview scene. |
| **Headless runs** | `--headless --frames N` renders without a window. With `--fixed-dt`, each frame advances the simulation by a fixed time, so runs are repeatable. `--screenshot` saves the last frame. |

## 🚀 Quick start (macOS)

Requirements: Apple Clang (Xcode command line tools), CMake >= 3.25, Ninja and Conan 2.

```sh
brew install cmake ninja conan
conan profile detect                      # once

conan install . -s build_type=Release -s compiler.cppstd=20 --build=missing
cmake --preset release
cmake --build --preset release

./build/Release/engine/engine examples/hello              # open a simulation
./build/Release/engine/engine examples/terrain --editor   # open it in the editor
```

Most examples need test assets that are not in the repository. Download them first with
`python3 -I tools/fetch_test_assets.py` (see [examples/README.md](examples/README.md)).

## 🌍 Examples

| Example | What it simulates |
|---|---|
| [`hello`](examples/hello) | The smallest complete simulation: a scene, a script and a model. |
| [`terrain`](examples/terrain) | A procedural landscape with erosion, and a fox to walk across it. |
| [`ocean`](examples/ocean) | An island in an FFT sea, with floating crates and barrels and wind you can change. |
| [`vegetation`](examples/vegetation) | A valley with grass, forests, impostors, volumetric clouds and a weather cycle. |
| [`fluid`](examples/fluid) | GPU particle water: a pool, a fountain, a dam break and floating balls. |
| [`destruction`](examples/destruction) | Brick walls and pillars that break into Voronoi pieces under cannon fire. |
| [`virtual_geometry`](examples/virtual_geometry) | A valley of about 235 M instanced triangles, drawn as clusters. |
| [`scan_cove`](examples/scan_cove) | A coast built from real photogrammetry scans, with the ocean, clouds and fog. |
| [`lake`](examples/lake) | A mountain reservoir that drains through a whirlpool and reveals a drowned village, then refills in a storm. |
| [`sponza`](examples/sponza) | The rendering reference scene, with light probes and baked lightmaps. |
| [`animation`](examples/animation) | A fox with a state machine in Sponza, and a night version with shadowed lanterns. |
| [`effects`](examples/effects) | GPU particles: fire, smoke, sparks, a magic bolt, rain and snow. |
| [`collector`](examples/collector), [`drone`](examples/drone), [`ui`](examples/ui) | Interactive scenarios with physics, scripting, sound and UI. |

## 🎚 Render quality

One setting chooses how much image quality the GPU pays for: main.json
`"render": { "quality": "low" | "medium" | "high" }`, `ENGINE_RENDER_QUALITY`, or the overlay's
"Quality" box. **Medium** is the default and is sized for 60 fps.

| Setting | low | **medium** | high |
|---|---|---|---|
| Render scale (TAA) | 0.75 | 1 | 1 |
| Screen-space reflections, contact shadows | off | on | on |
| Shadow map per cascade | 1024² | 4096² | 4096² |
| Virtual geometry pixel error | 2 px | 0.75 px | 0.5 px |
| LOD bias / LOD cross-fade | +0.5 / off | -0.5 / on | -1 / on |
| Shadowed point and spot lights | 4 | 8 | 8 |

GPU time at the 95th percentile, Apple M4 Pro, 2560x1440: the heaviest example (`scan_cove`) takes
6.3 ms on low, 11.7 ms on medium and 13.6 ms on high. A 60 Hz frame is 16.6 ms. All the measurements
are in [engine/rendering/README.md](engine/rendering/README.md) ("Render quality").

## 📊 Status

Phases 1 to 12 are done: core, the Metal renderer, ECS and scenes, Lua scripting, physics,
effects, animation, terrain, ocean, vegetation, fluid, light probes, baked lightmaps, destruction,
audio and the editor. Also done: the Vulkan backend (`--backend vulkan`; ray tracing and FSR are not
done yet), and virtual geometry (Phase A: hardware rasterization; Phase B: a visibility buffer). The
status of each phase is in [docs/plan.md](docs/plan.md).

## 🛠 Building from source

Requirements: Apple Clang (Xcode command line tools), CMake >= 3.25, Ninja and Conan 2.

    brew install cmake ninja conan
    conan profile detect                      # once

    conan install . -s build_type=Debug -s compiler.cppstd=20 -s "joltphysics/*:build_type=Release" --build=missing
    cmake --preset debug
    cmake --build --preset debug
    ctest --preset debug
    ./build/Debug/engine/engine examples/hello

The debug build links an optimized Jolt Physics (`joltphysics/*:build_type=Release`), because an
unoptimized Jolt is too slow to walk through a level. CMake detects how Jolt was built and
warns if it is a Debug build. For a release build, use `Release` and the `release` preset. The `ci`
preset also turns on `ENGINE_WARNINGS_AS_ERRORS`. `compile_commands.json` is written to the build folder.

## ▶️ Run

    engine [simulation-folder] [--frames N] [--screenshot PATH.png] [--headless [--size WxH]]
           [--fixed-dt DT] [--background | --foreground] [--log-level LEVEL] [--no-frame-limit]
           [--scene PATH] [--mute] [--editor] [--bake-lighting [--quality Q]]
           [--backend metal|vulkan] [--help]

- `simulation-folder`: a folder with a `main.json`, `scenes/` (JSON), `scripts/` (Lua) and `assets/`
  (see "Simulation Project Structure" in `docs/plan.md`). `main.json` gives the name, the window,
  the render settings and the `start_scene` (`engine/core/GameConfig.h`). The scene format is in
  [docs/scene-format.md](docs/scene-format.md) and the Lua API is in
  [engine/scripting/README.md](engine/scripting/README.md). Scenes and scripts reload while the
  simulation runs. Without a folder, or without a `main.json`, the engine runs with defaults (1280x720).
- `--editor`: opens the editor, with a chat with Claude Code next to the running simulation
  (see [docs/editor.md](docs/editor.md)).
- `--frames N`: runs N frames, then exits with code 0 (for automated runs). The window opens
  quietly: behind other windows, without activating the app or taking focus, and input is
  ignored. `--foreground` gives a normal window, for frame-pacing measurements.
- `--screenshot PATH.png`: with `--frames`, saves the last frame as a PNG.
- `--headless`: with `--frames`, no window at all. The GPU renders into an offscreen image
  (`--size WxH`, default 2560x1440; the overlay is laid out for a 1280-point-wide window). Frames run
  as fast as the GPU allows (3 in flight), and the simulation time advances by a fixed `--fixed-dt`
  (default 1/60 s) per frame, so runs are repeatable. Agents and scripts use this to check a simulation:
  `engine my-simulation --headless --frames 120 --screenshot /tmp/shot.png`. To measure frame pacing,
  you still need a real window.
- `--fixed-dt DT`: the simulation time per frame (`1/60`, `0.02`, `16.6ms`). It also works with a window.
- `--background`: the quiet window, without `--frames`.
- `--no-frame-limit`: for measurements: no frame limiter and no vsync.
- `--log-level`: trace, debug, info (default), warn, error, critical or off. At the debug level,
  the engine also logs each frame that takes more than twice the frame period.
- To quit, close the window or press Escape.

Without a renderer, a precise sleep paces the main loop to the display refresh rate. The engine
logs the average, best and worst frame time once per second, and a summary at exit. Exit codes:
0 success, 1 startup failure (for example a missing simulation folder), 2 bad command line.

### Development overrides

Environment variables for measuring and debugging. A simulation runs without any of them. The
rendering variables are listed in [engine/rendering/README.md](engine/rendering/README.md).

- `ENGINE_HEADLESS_HZ=60`: with `--headless`, paces the frames like a display at that refresh rate
  (the GPU waits between frames, as in a window), to measure GPU time at that rate. Without it,
  headless frames run as fast as the GPU allows. The simulation time does not change (still
  `--fixed-dt` per frame).
- `ENGINE_DEBUG_OVERLAY=0|1`: overrides `render.show_debug_overlay` of `main.json`.
- `ENGINE_PHYSICS_VIEW=1`: starts with the physics debug view on.
- `ENGINE_EDITOR_SKETCH=N`: with `--editor`, opens the Sketch window on row N of the Elements tab.
  With `ENGINE_EDITOR_SKETCH_GENERATE=1`, it also starts a generation and shows the result next to
  the sketch.
- `ENGINE_RENDER_QUALITY`, `ENGINE_AA`, `ENGINE_RENDER_SCALE`, `ENGINE_VSYNC`, `ENGINE_DEBUG_VIEW`, ...:
  override the render settings (see the rendering README).

## 🗂 Repository layout

| Folder | What it holds |
|---|---|
| `engine/core` | Application loop, time, events, logging, command line, reading `main.json` |
| `engine/platform` | SDL3 window, OS events, input state, filesystem, file watcher (the only code that sees SDL) |
| `engine/ecs` | Components (EnTT) and the transform hierarchy system |
| `engine/scene` | Scene (registry, ids, hierarchy), loading and saving scene JSON |
| `engine/assets` | Asset registry and handles (models shared between entities), glTF and texture loading, LOD generation |
| `engine/scripting` | Lua 5.4 host and bindings (sol2), sandboxed, one Lua state per scene |
| `engine/physics` | Jolt Physics behind `PhysicsWorld`, scene physics, collision meshes |
| `engine/animation` | Skins, clips, blending, state machines |
| `engine/simulation` | CPU-side simulation: terrain, ocean, wind, clouds, fluid, fracture |
| `engine/audio` | Music, ambience and 3D sound (miniaudio) |
| `engine/runtime` | `GameSession`: the current scene, scripts, scene switching, hot reload, `RenderWorld` |
| `engine/rendering` | RHI, Metal and Vulkan backends, renderer; `RenderWorld.h` is the interface from scenes to the renderer |
| `engine/editor`, `engine/ui` | The editor and the UI |
| `engine/main.cpp` | The `engine` executable |
| `tests/` | Catch2 unit tests (run through CTest) |
| `examples/` | Sample simulations |
| `docs/`, `tools/`, `third_party/` | Documentation, asset and build tools, vendored dependencies |

## 🛡 License

MIT, see [LICENSE](LICENSE). Dependencies are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
