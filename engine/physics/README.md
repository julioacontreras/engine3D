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
| `JoltCommon.h/.cpp` | Internal: Jolt setup, glm conversions, shape building, `cook_heightfield` (terrain). |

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
  the collector's twelve bottles against Sponza). Triggers also never detect other
  triggers, so overlapping pickup zones produce no pairs or events; a simulation that needs
  zone-vs-zone overlap can use a non-trigger kinematic body.
- **Layers.** 8 layers. Jolt's 16-bit object layer holds the mask (8 bits), the layer (3 bits)
  and a static bit; two broad-phase layers (static, moving).
- **Memory.** Allocation happens when the world is built (bodies, a 16 MB temp allocator,
  event buffers). Steps, queries, interpolation and event delivery do not allocate in steady
  state; Lua callbacks allocate their argument tables in the Lua heap.
- **Jolt jobs.** Each Jolt job runs as one High-priority engine job. A worker releases its job
  after running it, possibly after the step that waited for it has returned; `EngineJobs`
  waits for those releases before it is destroyed (before this, destroying a world right
  after a multithreaded step could crash a worker in `Job::Release`).
- **Determinism.** Bodies are created in scene-file order; the same scene and inputs give the
  same steps bit for bit on one platform and build (Jolt's cross-platform determinism mode
  is off in the Conan package).

## Terrain height field (Phase 9a)

`cook_heightfield(heights, samples, spacing, max_error)` (PhysicsTypes.h, thread-safe) builds a
Jolt `HeightFieldShape` from the terrain's CPU heights (`simulation/TerrainHeightfield.h`): 4 x 4
sample blocks, bits per sample chosen for 1 cm of error. The session cooks it on a worker while the
scene loads (`runtime/SceneTerrain.h`; 0.35 s for 4097^2 samples) and `ScenePhysics::add_terrain`
adds one static body on layer "static" at the terrain's origin, owned by the terrain entity (raycasts
report it). Jolt splits each cell along the diagonal (i, j)-(i+1, j+1), as the CPU heightfield's
`height_at` and the renderer's finest level do, so Lua's `terrain.height`, physics and the drawn
ground agree (test: `tests/runtime/TerrainSessionTests.cpp`, rays within 3 cm of `terrain.height`,
a character standing on it). The body never follows its entity's transform (`PhysicsBody::fixed`).

Holes: `cook_heightfield(..., holes)` takes an optional samples^2 byte mask; a nonzero sample
gets Jolt's `cNoCollisionValue`, which removes every triangle touching it (bodies, characters and
rays pass through), the same triangles the renderer discards. Several terrains: each terrain entity
gets its own height field body (`engine/rendering/README.md`, "Terrain holes", "Several terrains").
Pooled tree colliders (`runtime/VegetationColliderPool.h`, "Tree colliders") use only the public
API: bodies created out of the world, then `set_body_in_world`, `set_body_shape`, `set_transform`.

## Water: buoyancy and swimming (Phase 9b)

`ScenePhysics::set_water(query)` gives the scene a water surface: `query(x, z)` returns the world
height of the water there and the water's velocity (`WaterSample`). The session sets it to the
ocean's CPU waves (`simulation/OceanWaves.h`, evaluated at the start of each fixed step) when the
scene has an `ocean`; physics knows nothing about oceans. Each fixed step, before the world steps
(`apply_water`):

- **Buoyancy** (dynamic bodies with a `Buoyancy` component). The shape's local bounds
  (`PhysicsWorld::shape_info`: Jolt's `GetLocalBounds`, around the centre of mass) are split into
  `samples`^3 cells, each carrying `volume / samples^3` of the body's volume (the shape's
  `GetVolume`, or the component's `volume`). A cell's submerged share is
  `clamp((water - (y - h)) / 2h)` with `h` its world-space half height (rotated cells span more
  vertically). Each cell pushes up with `water_density x g x volume x share` at the middle of its
  submerged part and drags with `water_density x volume x share x drag x (point velocity - water
  velocity)`; a torque `-angular_drag x share x mass x |extent|^2 / 12 x angular velocity` damps
  spin. A level box's buoyancy is then exactly linear in its draft, so it settles where its weight
  balances (tests: a 1 m box of 500 kg in fresh water floats with its centre at the waterline, a
  2 x 0.5 x 2 m plank of 500 kg 12.5 cm deep and rights itself from a tilt, a 1500 kg box sinks;
  a cube of density 0.25 really floats tilted: cubes between about 0.21 and 0.79 are unstable flat).
  Bodies are carried by the water's velocity (the waves' orbital motion).
- **Swimming** (characters). A character's feet deeper than 65% of its height below the surface
  rise toward that depth (vertical speed eased toward `min(3 x depth, 1.5)` m/s plus the water's,
  and the step's gravity cancelled), so it floats with its head out and can swim to shore; in
  shallower water it walks on the ground. It never stands on the water (no collider). Walking speed
  is unchanged in water (a simulation can slow it from its script: `ocean.height` tells whether it swims).
  The motion is the same at 60 and 120 frames per second (it happens in the fixed steps).

With a particle fluid (Phase 9d, `engine/rendering/README.md` "Fluid") the water query is the
fluid's surface where it has water (`SceneFluid::water`, read back from the GPU a few frames late),
else the ocean's. `set_implicit_buoyancy(true)` (the session sets it with a fluid) makes dynamic
bodies without a `Buoyancy` component whose density (mass over the shape's volume) is under
`kImplicitBuoyancyDensity` (900 kg/m^3) float with the component's defaults in fresh water,
`drag` 5 and 3 samples per axis; `floats(entity)` tells which bodies do. The fluid's pushes on a
floating body keep their sideways part and downward blows but lose the upward part while the body
is in the water (the pressure on its hull would count the lift twice).

Cost: a few hundred nanoseconds per sample cell (one CPU wave query each); the waves are
evaluated once per step when anything floats (about 0.4 ms, `OceanWaves`).

## Pooled bodies and shape swaps (Phase 11)

Destruction keeps one dynamic body per debris piece, created at scene start out of the world
(`ScenePhysics::add_pooled_body`) and put in or taken out with `set_body_enabled` (no
allocation). A piece's scale is baked into its shape: `scale_cooked_shape(shape, scale, error)`
wraps a cooked shape in a Jolt ScaledShape (any thread; one small allocation, so only when the
scale changed). `PhysicsWorld::set_body_shape` / `ScenePhysics::set_body_shape(e, shape, mass)`
replaces a body's shape and, for a dynamic body, sets `mass` with the new shape's inertia (as
`EOverrideMassProperties::CalculateInertia` at creation). On a body out of the world it allocates
nothing; on a body in the world Jolt also records it for a contact-cache refresh (an internal list
that may grow once). runtime/SceneDestruction.h uses both: rescaled hulls when the owner's scale
changed, and the run-time hulls of an impact fracture (cut and scaled on a worker).

## Physics view (U)

`PhysicsWorld::collect_debug_lines` / `ScenePhysics::collect_debug_lines` fill a
`DebugLineList` (DebugLines.h: the legend, the colors, the parameters) once per frame while
the view is on; GameSession passes the active camera (`DebugViewParams`).

- **Priority.** Triggers, characters, dynamic and kinematic bodies, recent collision contacts
  (point + normal, fading over `contact_steps`), each character's ground normal and contacts,
  and the scene queries of the last `query_frames` frames (Lua `physics.raycast` and
  `physics.sphere_cast`, recorded by ScenePhysics in a 128-entry ring) are always drawn
  whole. Spheres, capsules and boxes are drawn as outlines (a sphere: its equator and its
  silhouette from the eye), other shapes as triangle edges. A first-person camera inside its
  own character sees only the character's footprint (the capsule would cut the view). The
  static lines come first in the list and the priority lines last, so they are drawn on top.
- **Static bodies** get what is left of the line cap. Boxes, spheres, capsules and hulls
  within `static_radius` are drawn whole. Triangle meshes (a level) only by their triangles
  near the eye: front faces in a cone around the view direction, nearest first, at most
  `static_triangle_budget` (default 6000), green when walkable, grey when steeper, fading with
  distance. Tiny triangles away from the eye (radius < 0.5% of their distance: foliage,
  ornaments) are left out.
- **Cost.** The level's triangles around the eye are gathered into a cache (up to 131072
  triangles, two 5.8 MB buffers, allocated the first time the view is drawn) once, then
  again a slice per frame (3072 triangles) after the eye has moved an eighth of the radius;
  if a region is denser than the cache, the radius shrinks (`stats.static_radius`). They are
  ordered by distance in shells (a counting sort), so the selection reads them nearest first
  and stops at the budget. The selection runs again only when the eye has moved 0.2 m or
  turned 3 degrees, spread over frames (8000 triangles per frame; the lines are written on
  the next frame); between selections the kept lines are copied. Measured in the Debug build
  for the collector (Sponza, 12 bottles, on a loaded machine, load average about 16):
  standing 0.35 ms per frame on average (p95 0.42 ms); running through the level at 7 m/s
  0.53 ms on average, p95 1.0 ms, max 1.7 ms. Turning the view on gathers at once: about
  20 ms on that frame.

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
reload (they are rebuilt at the next scene load). The physics view's legend
(`DebugLineList::legend`) and stats are not shown on screen yet (renderer). Static meshes
with more than 256 bodies near the eye: the rest are left out of the view.
