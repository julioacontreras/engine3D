# physics

Rigid bodies, collision, queries and characters (Phase 7), on Jolt Physics. Jolt types stay
in this folder: only `JoltCommon.h` (internal) and the `.cpp` files that include it see them.

| File | What |
|---|---|
| `PhysicsTypes.h` | Value types: `BodyId`, `CharacterId`, `ShapeDesc`, `BodyDesc`, `CharacterDesc`, `RayHit`, `QueryFilter`, `PhysicsEvent`; shape cooking (`cook_triangle_mesh`, `cook_convex_hull`, thread-safe). |
| `PhysicsWorld.h/.cpp` | The abstraction: one Jolt `PhysicsSystem` behind a pimpl. Bodies, characters (`CharacterVirtual`), layers, raycasts and shape casts, events, debug lines. Jolt's jobs run on the engine `JobSystem`. |
| `ScenePhysics.h/.cpp` | The ECS bridge for one scene: bodies from `RigidBody` / `Collider` / `CharacterController`, transform sync, fixed step, interpolation, events with entities. |
| `CollisionMeshCache.h/.cpp` | Model colliders (`"mesh": true`) cooked on workers while a scene loads, shared across scenes. |
| `DebugLines.h` | Plain line list for the renderer's physics view (no Jolt types). |
| `JoltCommon.h/.cpp` | Internal: Jolt setup, glm conversions, shape building. |

## Design

- **Abstraction.** `PhysicsWorld` speaks engine types (glm, `BodyId` = Jolt's 32-bit body id
  value, opaque) and owns everything Jolt. `ScenePhysics` knows the ECS; `PhysicsWorld` does
  not. Scripts reach physics through `ScenePhysics` (`ScriptContext::physics`).
- **Fixed step.** `GameSession::fixed_update` runs `on_fixed_update`, then
  `ScenePhysics::fixed_step` (1/60 s), then the physics callbacks. Characters move first
  (`ExtendedUpdate`: walk, stairs, stick to floor, gravity, jump), then Jolt's step.
- **Interpolation.** After each step the poses of dynamic bodies and characters are kept
  (previous, current). `GameSession::update(dt, alpha)` writes `mix(previous, current, alpha)`
  (slerp for rotations) into their transforms before `on_update`, with `alpha` =
  `FixedTimestep::alpha()`. What is drawn is up to one step behind the simulation; motion is
  smooth at 120 Hz with 60 Hz physics. The value written is remembered: a different
  transform at the next step means a script moved the entity, and the body is teleported.
- **Threading.** Jolt jobs become High-priority engine jobs (`EngineJobs`, a
  `JobSystemWithBarrier`); the main thread runs barrier jobs itself while it waits, so a step
  never waits behind a background load. At most 4 workers + the main thread: a step is many
  small jobs, and more threads only add wake-ups. Without a job system (tests), Jolt's
  single-threaded job system is used. Results do not depend on the thread count (tested).
- **Events.** Jolt reports contacts from worker threads per sub-shape pair; they are recorded
  under a mutex into preallocated buffers, sorted after the step (deterministic order), and
  merged per body pair (a ball rolling over mesh triangles begins one collision). Trigger
  events come from sensors; characters are seen by triggers through their inner kinematic
  body, whose contacts with solid bodies are rejected (the character itself collides).
  Triggers detect dynamic and kinematic bodies and characters, never static bodies: the
  pair is filtered out by object layer (a trigger bit next to the static bit), so a moving
  trigger that overlaps a static triangle mesh costs nothing (before: 3-4 ms per step for
  the collector's twelve bottles against Sponza).
- **Layers.** 8 layers. Jolt's 16-bit object layer holds the mask (8 bits), the layer (3 bits)
  and a static bit; two broad-phase layers (static, moving).
- **Memory.** Allocation happens when the world is built (bodies, a 16 MB temp allocator,
  event buffers). Steps, queries, interpolation and event delivery do not allocate in steady
  state; Lua callbacks allocate their argument tables in the Lua heap.
- **Determinism.** Bodies are created in scene-file order; the same scene and inputs give the
  same steps bit for bit on one platform and build (Jolt's cross-platform determinism mode
  is off in the Conan package).

## Build notes

- Jolt (Conan `joltphysics/5.6.0`) is built without RTTI and exceptions. `JoltCommon.cpp` and
  `PhysicsWorld.cpp` derive from Jolt classes and are compiled with `-fno-rtti`.
- Jolt's class layouts depend on `NDEBUG` (`JPH_DEBUG`, `JPH_ENABLE_ASSERTS`). CMake reads the
  build type of the Jolt package and compiles those two files to match. Debug engine builds
  should use an optimized Jolt (`-s "joltphysics/*:build_type=Release"`, see the top-level
  README): an unoptimized Jolt takes hundreds of milliseconds per frame for a character in
  Sponza.

## Not done yet

Constraints (joints), compound shapes from several colliders, changing components at
runtime, per-triangle materials of level meshes, rebuilding model colliders on an asset hot
reload (they are rebuilt at the next scene load), and drawing the debug lines (renderer).
