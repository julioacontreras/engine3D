<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/media/logo/logo-dark.svg">
    <img src=".github/media/logo/logo-light.svg" alt="Lightning Simulator 3D Engine" width="520">
  </picture>
</p>

# Engine

An open-source 3D simulation engine in C++20. Metal is the first rendering backend (macOS), Vulkan follows
for Windows and Linux. Simulations are folders of JSON scenes and Lua scripts that the engine opens:
`engine my-simulation/`. The full specification is in [docs/plan.md](docs/plan.md).

Status: Phases 1 to 12 are done (core, Metal renderer, ECS and scenes, Lua scripting, physics,
effects, animation, terrain, ocean, vegetation, fluid, light probes, baked lightmaps,
destruction, audio and the editor: `engine my-simulation --editor` opens a chat with Claude Code next
to the live simulation, see [docs/editor.md](docs/editor.md)), and the Vulkan backend (`--backend vulkan`; Windows and
Linux, and macOS through MoltenVK; ray tracing and FSR not yet), and virtual geometry (dense static
models drawn by cluster with a GPU-chosen level of detail, see
[engine/rendering/README.md](engine/rendering/README.md); Phase A: hardware rasterization). The per-phase status is in
[docs/plan.md](docs/plan.md).

## Build on macOS

Requirements: Apple Clang (Xcode command line tools), CMake >= 3.25, Ninja, Conan 2.

    brew install cmake ninja conan
    conan profile detect                      # once

    conan install . -s build_type=Debug -s compiler.cppstd=20 -s "joltphysics/*:build_type=Release" --build=missing
    cmake --preset debug
    cmake --build --preset debug
    ctest --preset debug
    ./build/Debug/engine/engine examples/hello

The debug build links an optimized Jolt Physics (`joltphysics/*:build_type=Release`): an
unoptimized Jolt is too slow to walk through a level. CMake detects how Jolt was built and
warns if it is a Debug build. For release use `Release` and the `release` preset. The `ci` preset also enables
`ENGINE_WARNINGS_AS_ERRORS`. `compile_commands.json` is written to the build folder.

## Run

    engine [simulation-folder] [--frames N] [--screenshot PATH.png] [--headless [--size WxH]]
           [--fixed-dt DT] [--background | --foreground] [--log-level LEVEL] [--no-frame-limit] [--help]

- `simulation-folder`: a folder with a `main.json`, `scenes/` (JSON), `scripts/` (Lua) and `assets/`
  (see "Simulation Project Structure" in `docs/plan.md`). `main.json` gives the name, the window,
  render settings and the `start_scene` (`engine/core/GameConfig.h`). The scene format is in
  [docs/scene-format.md](docs/scene-format.md) and the Lua API is in
  [engine/scripting/README.md](engine/scripting/README.md). To make a simulation, start with
  [docs/making-a-simulation.md](docs/making-a-simulation.md). Scenes and scripts reload while the
  simulation runs. Without a folder, or without a `main.json`, the engine runs with defaults (1280x720).
- `--frames N`: run N frames, then exit with code 0 (for automated runs). The window opens
  quietly: behind other windows, without activating the app or taking focus, and input is
  ignored (`--foreground` gives a normal window, for frame-pacing measurements).
- `--screenshot PATH.png`: with `--frames`, save the last frame as a PNG.
- `--headless`: with `--frames`, no window at all: the GPU renders into an offscreen image
  (`--size WxH`, default 2560x1440; the overlay is laid out for a 1280-point-wide window), frames run as fast as the GPU allows (3 in
  flight), and simulation time advances a fixed `--fixed-dt` (default 1/60 s) per frame, so runs are
  repeatable. This is the way for agents and scripts to check a simulation:
  `engine my-simulation --headless --frames 120 --screenshot /tmp/shot.png`. Frame pacing still
  needs a real window to measure.
- `--fixed-dt DT`: simulation time per frame (`1/60`, `0.02`, `16.6ms`); also usable with a window.
- `--background`: the quiet window without `--frames`.
- `--no-frame-limit`: for measurements: no frame limiter and no vsync.
- `--log-level`: trace, debug, info (default), warn, error, critical or off. At debug level
  the engine also logs single frames that take more than twice the frame period.
- Close the window or press Escape to quit.

Without a renderer, the main loop is paced to the display refresh rate by a precise sleep. It
logs average, best and worst frame time once per second, plus a summary at exit. Exit codes:
0 success, 1 startup failure (for example a missing simulation folder), 2 bad command line.

## Development overrides

Environment variables for measuring and debugging; none is needed to play a simulation. The
rendering ones are listed in [engine/rendering/README.md](engine/rendering/README.md).

- `ENGINE_HEADLESS_HZ=60`: with `--headless`, paces the frames like a display of that refresh rate
  (the GPU idles between frames, as in a window), to measure GPU time at that cadence. Without
  it headless frames run as fast as the GPU allows. Simulation time is unaffected (still `--fixed-dt` per frame).
- `ENGINE_DEBUG_OVERLAY=0|1`: overrides `render.show_debug_overlay` of `main.json`.
- `ENGINE_PHYSICS_VIEW=1`: starts with the physics debug view on.
- `ENGINE_AA`, `ENGINE_RENDER_SCALE`, `ENGINE_VSYNC`, `ENGINE_DEBUG_VIEW`, ...: override the render settings
  (see the rendering README).

## Layout

    engine/core       application loop, time, events, logging, command line, main.json reading
    engine/platform   SDL3 window, OS events, input state, filesystem, file watcher (the only code that sees SDL)
    engine/ecs        components (EnTT) and the transform hierarchy system
    engine/scene      Scene (registry, ids, hierarchy), scene JSON loading and saving
    engine/assets     asset registry and handles (models shared between entities)
    engine/scripting  Lua 5.4 host and bindings (sol2), sandboxed, one state per scene
    engine/physics    Jolt Physics behind PhysicsWorld, scene physics, collision meshes
    engine/animation  skins, clips, blending, state machines
    engine/simulation CPU-side simulation: terrain, ocean, wind, clouds, fluid, fracture
    engine/runtime    GameSession: current scene, scripts, scene switching, hot reload, RenderWorld
    engine/rendering  RHI, Metal backend, renderer; RenderWorld.h is the scene-to-renderer interface
    engine/main.cpp   the `engine` executable
    tests/                         Catch2 unit tests (run through CTest)
    examples/                      sample simulations
    docs/ tools/ third_party/

## License

MIT, see [LICENSE](LICENSE). Dependencies: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
