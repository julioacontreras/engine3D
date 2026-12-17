# rendering

Rendering code. Status: Phase 2 (RHI, Metal backend, overlay, screenshots) and Phase 3
(materials, PBR lighting, image-based lighting, HDR + tone mapping, cascaded shadow maps,
KTX2 textures, GPU pass timing; 3b: depth prepass, motion vectors, GTAO, TAA, MetalFX
temporal upscaling, bloom, shader hot reloading), Phase 5 rendering step (asynchronous scene
upload: staging ring, background queue, IBL precomputation in bands), Phase 6a (render graph,
physics debug lines, atmosphere and procedural sky, volumetric fog, screen-space
reflections), Phase 6b (GPU-driven instanced draws with two-phase occlusion culling, LODs,
cascade cache, contact shadows), Phase 6c (GPU particles and visual effects, see "Particles"),
Phase 8 GPU skinning (see "Skinning"), Phase 9a terrain (see "Terrain"), Phase 9b ocean (see
"Ocean"), Phase 9c-1 vegetation, impostors and wind (see "Vegetation" and "Impostors"), Phase 9c-2
volumetric clouds and weather (see "Volumetric clouds" and "Weather"), Phase 9d GPU particle fluid
with a screen-space surface (see "Fluid"), Phase 10a light probes: a DDGI irradiance volume and
local reflection probes updated with hardware ray tracing (see "Light probes", "Ray tracing
scene" and "Ray tracing" under "RHI design"), Phase 10b baked lightmaps (see "Baked lightmaps"),
and the Vulkan backend (parallel track; MoltenVK on macOS, see "Vulkan backend").
Build wiring is in
`engine/CMakeLists.txt`.

## Layout

| Path | What |
|---|---|
| `rhi/Types.h` | Handles, formats, resource/pipeline/pass descriptors, resource states. Portable. |
| `rhi/Device.h` | `rhi::Device` (resources, swapchain, frames, load-time work) and `rhi::CommandList`. Portable. |
| `rhi/HandlePool.h` | Slot pool behind the handles, for backends only. |
| `metal/MetalDevice.mm` | Metal backend (Objective-C++, ARC). The only place Metal types appear. |
| (moved in Phase 5) | The CPU decoders now live in `engine/assets/` and run on the job system's workers: `GltfLoader.h` (fastgltf: meshes with tangents, PBR materials, KTX2 textures, punctual lights -> `ModelData`), `TextureLoader.h` (PNG/JPEG via stb, KTX2/Basis via libktx -> `TextureData`), `Image.h` (stb decode, mips, PNG writing for screenshots; the only stb implementation TU), `EnvironmentImage.h`. |
| `RenderWorld.h` | The scene-to-renderer interface: `SceneRenderAssets` (models + environment, once per scene load) and `RenderWorld` (mesh instances with world and previous world matrices, camera, lights, script text; every frame). Plain data, no ECS types. |
| `Renderer.h/.cpp` | The frame: shadow, forward (HDR) and output passes; models, instances, draw lists, materials, lights, camera, overlay, screenshots. |
| `DrawCulling.h` | Bounding boxes, frustum planes (reverse Z, optional far plane), culling, per-instance GPU data, draw sort key (header-only, unit tested). |
| `TerrainRenderer.h/.cpp` | Terrain (Phase 9a): GPU heights and normal map at scene upload (banded), CDLOD node selection, GPU node culling, the terrain's draws in the depth prepass, forward pass and shadow cascades, the generated material layers. See "Terrain". |
| `VegetationRenderer.h/.cpp` | Vegetation (Phase 9c): the scattered model layers (instance buffer, GPU culling into per-level lists, LODs, the cross-fade to impostors, shadows), grass generated on visible tiles around the camera, and the impostor bake. See "Vegetation" and "Impostors". |
| `CloudRenderer.h/.cpp` | Volumetric clouds (Phase 9c): noise textures generated at init, the cloud shadow map, the reduced-resolution march and its temporal accumulation, the data for the sky's IBL capture. See "Volumetric clouds". |
| `FluidRenderer.h/.cpp` | Particle fluid (Phase 9d): the pool and grid buffers made at the scene commit, the position-based fluid solver's compute passes, the statistics readback (counts, the momentum given to bodies, the water columns floating bodies read), and the screen-space surface (particle depth, thickness, smoothing, scene copy, the surface and spray). See "Fluid". |
| `ProbeDesc.h` | Light probes (Phase 10a): what a scene asks for (`LightProbeVolumeDesc`, `ReflectionProbeDesc`) and the run-time control Lua changes (`ProbeControl`); plain data shared with the scene format, the session and Lua. |
| `ProbeGrid.h/.cpp` | Light probe math (pure, unit tested; mirrored in `shaders/include/probe_common.slang`): grid placement and indexing, the atlas layout, octahedral texels and their borders, ray directions, the update schedule, reflection probe influence, box projection and blend order. |
| `ProbeLighting.h/.cpp` | Light probes (Phase 10a): the irradiance volume (atlas, ray buffer, round-robin updates, relocation and classification), the reflection probes (cube array, captures spread over frames, prefiltering), the quarter-resolution gather, the debug spheres, the uniforms every lit pass binds. See "Light probes". |
| `RayTracedScene.h/.cpp` | The scene as rays see it (Phase 10a): per-model bottom-level structures, the combined vertex and index buffers, geometry, instance and material records, the 128x128 albedo layer per material, the top-level structure rebuilt every frame from the static instances. See "Ray tracing scene". |
| `RendererProbes.cpp` | The renderer's side of the light probes: the committed models as the ray tracing scene sees them, this frame's probe inputs. |
| `Impostor.h/.cpp` | Octahedral impostor view mapping (pure math, unit tested; mirrored in `shaders/include/impostor_common.slang`). |
| `OceanRenderer.h/.cpp` | Ocean (Phase 9b): GPU wave simulation (FFT or Gerstner, foam, mips), camera-centred CDLOD selection and culling, the refraction source copy, the surface draw and the underwater tint. See "Ocean". |
| `WaterRenderer.h/.cpp` | Terrain water (2026-12-16): uploads the shallow-water grids (`RenderWorld::water`) when they change, the surface texture and its levels, carried foam, short-fetch FFT detail waves, wakes and caustics; camera-centred CDLOD over the grid, the refraction source, the surface draw, the underwater view and the terrain's wetness buffer. See "Terrain water". |
| `Skinning.h` | GPU skinning helpers: a model's skinned vertex range and palette size, the per-frame "may this instance be skinned" check, buffer sizes (header-only, unit tested). The pass itself is in `RendererDraws.cpp`. |
| `ShaderTypes.h` | C++ mirrors of the shader uniform structs. |
| `RenderGraph.h/.cpp` | Render graph: passes with texture accesses, culling, transient lifetimes and aliasing, barriers (Phase 6). |
| `RendererPasses.cpp` | The frame's graph declaration and pass bodies. |
| `DebugLineRenderer.h/.cpp` | Physics view (U) lines. |
| `Atmosphere.h/.cpp`, `RendererAtmosphere.cpp` | Procedural sky: LUTs, sky-view pass, IBL from the sky, CPU reference model. |
| `VolumetricFog.h/.cpp` | Froxel volumetric fog. |
| `ScreenSpaceReflections.h/.cpp` | Hi-Z screen-space reflections. |
| `Environment.h/.cpp` | Equirectangular HDR -> IBL maps on the GPU, in bands over several frames (`IblShared`: pipelines and BRDF LUT, created once). The CPU side (decode, rotation, sun extraction: `EnvironmentData`) is `engine/assets/EnvironmentImage.h`. |
| `UploadQueue.h` | Asynchronous uploads: staging ring in Upload memory, copy tasks (buffers, texture mips in bands of rows, RGB float -> RGBA16F), per-frame budgets, the background command list (header-only). |
| `StagingRing.h` | Offset allocator of the staging ring, freed per submission ticket (header-only, unit tested). |
| `ShadowCascades.h/.cpp` | Stable cascade splits and light matrices (pure math, unit tested). |
| `Camera.h/.cpp` | Reverse-Z projection (infinite or finite far plane) and orbit camera (glm). |
| `UniformRing.h/.cpp` | Per-frame linear allocator for uniform data. |
| `TemporalJitter.h/.cpp` | Halton (2, 3) sub-pixel jitter and jittered projections (pure math, unit tested). |
| `ShaderHotReload.h/.cpp` | Debug-build shader watcher: recompiles on a worker thread, swaps pipelines between frames. |
| `DebugOverlay.h/.cpp` | Dear ImGui overlay: frame stats, per-pass GPU times, memory, "Rendering" settings window, and the simulation HUD (`hud.text`). |
| `shaders/*.slang` | `pbr`, `shadow`, `sky`, `ssao_depth`, `ssao_gtao`, `ssao_blur`, `taa`, `bloom`, `tonemap`, `ibl_equirect`, `ibl_convolve`, `ibl_brdf_lut`, `imgui`, `triangle`. |
| `shaders/include/common.slang` | Shared BRDF, sampling, direction mappings, motion vectors and the frame uniform layout (`#include`d). |
| `shaders/include/pbr_lighting.slang` | The forward lighting shared by `pbr.slang` and `terrain.slang`: frame and lighting bindings (b0, t5..t12, s1..s3), SSAO upsample, cascaded sun shadows, BRDF of the sun and punctual lights, SSR inputs. Moved out of `pbr.slang` unchanged (the generated MSL is identical except `#line` directives). |
| `shaders/terrain*.slang`, `shaders/include/terrain_*.slang` | Terrain: draws (`terrain`, `terrain_shadow`), node culling, height and normal generation, material layer generation; the GPU mirror of the CPU height function (`terrain_noise`) and the shared CDLOD vertex code (`terrain_common`). |
| `shaders/ocean*.slang`, `shaders/include/ocean_*.slang` | Ocean: simulation (`ocean_simulate`: FFT rows, FFT columns + assembly + foam, Gerstner), surface and underwater draws (`ocean`), refraction source (`ocean_copy`), foam texture (`ocean_textures`); the GPU mirror of the CPU spectrum (`ocean_spectrum`) and the shared CDLOD vertex code (`ocean_common`). |
| `shaders/water.slang`, `water_simulate.slang`, `include/water_lighting.slang` | Terrain water: surface and underwater draws (`water`), grid upload / surface / surface levels / carried foam kernels (`water_simulate`); the water lighting shared with the ocean (`water_lighting`: optics, reflection, refraction and absorption below the surface, subsurface, foam light, caustics focus, underwater terms). |
| `shaders/vegetation*.slang`, `grass*.slang`, `impostor*.slang`, `include/vegetation_common.slang`, `include/impostor_*.slang`, `include/wind.slang`, `include/terrain_weights.slang` | Vegetation (Phase 9c): model layers (`vegetation`, `vegetation_shadow`), culling (`vegetation_cull`, `grass_cull`), grass (`grass`), impostors (`impostor`, `impostor_bake`); the wind field (mirror of `simulation/Wind.cpp`) and the terrain's layer weights shared by the terrain and the grass. |
| `shaders/clouds_*.slang`, `include/clouds_common.slang`, `include/cloud_shadow.slang` | Clouds (Phase 9c): noise generation (`clouds_noise`), shadow map, march, temporal pass; the layer's data, geometry, density and lighting shared with the IBL capture; the cloud shadow lookup of the lit shaders. |
| `shaders/fluid_*.slang`, `include/fluid_common.slang`, `include/fluid_draw.slang` | Fluid (Phase 9d): solver (`fluid_simulate`), sphere/capsule splats (`fluid_splat`), depth smoothing (`fluid_smooth`), scene copies (`fluid_copy`), surface and spray (`fluid_composite`); the shared layout, kernels and collision shapes. |
| `shaders/include/ssao_common.slang` | SSAO parameter block and view-space reconstruction. |
| `shaders/probe_*.slang`, `include/probe_common.slang`, `include/probe_reflections.slang` | Light probes (Phase 10a): ray tracing of probe rays and reflection captures (`probe_trace`: inline ray queries, alpha-tested candidates, hit shading), blending, relocation, classification and the atlas clear (`probe_blend`), the per-material albedo layers (`probe_materials`), the quarter-resolution gather (`probe_gather`), the debug spheres (`probe_debug`); the shared layout, octahedral mapping, DDGI sampling with Chebyshev visibility, and the reflection probe blend of the lit passes. |

## The frame

```
 shadows x4 -> depth prepass -> SSAO (compute, 1/2 res) -> forward (HDR + motion)
 D16 2048^2    D32F, jittered   linear depth, GTAO, blur    depth Equal, no writes
                                                              |
             +------------------------------------------------+
             v
 resolve: TAA (internal res)  |  MetalFX temporal upscaler (-> output res)  |  none
             |
             v
 bloom (downsample/upsample chain, 1/2 of resolved) -> output: sharpen, bloom mix,
                                                       AgX tone map, overlay -> present
```

| Target | Format | Size | Usage | Notes |
|---|---|---|---|---|
| Shadow map | D16Unorm, 2D array of 4 | 4096² (quality) | depth + sampled | one view per layer as attachment |
| Scene depth | D32Float | internal | depth + sampled, stored | reverse Z, written by the prepass only |
| Scene color | RGBA16Float | internal | color + sampled | linear, scene-referred radiance, jittered |
| Motion vectors | RG16Float | internal | color + sampled | UV units, current -> previous (x right, y down) |
| SSAO linear depth | R32Float | internal / 2 | storage + sampled | positive view distance; sky = 65000 |
| SSAO raw / blurred | R16Float | internal / 2 | storage + sampled | visibility in [0, 1] |
| TAA history x2 | RGBA16Float | internal | color + sampled | ping-pong; TAA mode only |
| Upscaled color | RGBA16Float | output | storage + color + sampled | MetalFX output; upscaler mode only |
| Exposure | R16Float 1x1 | 1x1 | color + sampled | tone mapper's exposure, written on the GPU for MetalFX |
| Bloom chain | RGBA16Float, up to 6 mips | resolved / 2 | color + sampled | one view per mip (RG11B10Float until Phase 9b) |
| Output | BGRA8Srgb | swapchain | color | hardware sRGB encode |

Anti-aliasing modes (`RenderSettings::anti_aliasing`, overlay "Anti-aliasing"; `Auto` picks the
temporal upscaler when the device has one, else TAA):

| Mode | Internal resolution | Resolve | Jitter cycle |
|---|---|---|---|
| Temporal upscaler (default on Apple) | `render_scale` x output (0.67 -> 1715x965 for 2560x1440) | MetalFX temporal scaler | 8 x ratio² (18 at 1.5x), max 64 |
| TAA | native | `taa.slang` | 8 |
| Off | native | none | none |

Uniforms come from the per-frame `UniformRing`; per-material data lives in one GPU buffer
created at load time. GPU timing slots: 0..3 shadow cascades, 4 depth prepass, 5 SSAO (last
of its three dispatches), 6 forward, 7 resolve, 8 bloom (last upsample), 9 output.

## The frame (Phase 6a)

```
 shadows x4 -> depth prepass -> [sky-view LUT] -> [fog inject -> fog integrate] -> SSAO x3
                                  atmosphere        froxels 16 px x 64 slices      1/2 res
   -> forward (HDR, motion [, SSR normal, SSR weight + roughness]; applies fog per pixel)
   -> [SSR: Hi-Z mips -> trace (1/2 res) -> temporal -> composite (additive)]
   -> TAA | MetalFX -> bloom -> tone map + physics lines + overlay
```

Bracketed passes exist when their feature is on; the render graph (below) is rebuilt when a
feature is toggled. GPU timing groups: shadows, depth, SSAO, forward, TAA/upscale, bloom,
output, volumetrics (sky-view LUT + fog), SSR (all four passes). With an ocean (Phase 9b):
"Ocean simulation" before the shadows (group "ocean sim") and "Ocean refraction source" + "Ocean"
between the forward pass and SSR (group "ocean"); see "Ocean". With clouds (Phase 9c): "Cloud
shadow map" after the shadows, "Clouds (march)" and "Clouds (temporal)" after the fog (group
"clouds"); see "Volumetric clouds". With vegetation (Phase 9c):
"Vegetation culling" before the shadows (group "vegetation cull"); its draws are in the shadow
cascades, the depth prepass (phase 1) and the forward pass, charged to those groups; see
"Vegetation". With light probes (Phase 10a): "Light probes" before the shadows (the top-level
structure, the probe rays and blend, a step of a reflection capture; groups "probe rays", "probe
blend", "probe capture"), "Light probe gather" after the SSAO linear depth (group "probe
gather"; the linear depth pass then runs even with SSAO off), "Light probe spheres" after SSR
(debug); see "Light probes". With a fluid (Phase 9d): "Fluid simulation" before the shadows (group "fluid sim"),
and "Fluid depth", "Fluid thickness", "Fluid smoothing (x / y)", "Fluid scene copy" and "Fluid"
after the ocean, before SSR (group "fluid"); see "Fluid".

## Physics debug lines (U)

`RenderWorld::debug_lines` (a span into the session's `DebugLineList`, rebuilt every frame
without allocating) is drawn by `DebugLineRenderer` in the output pass, after tone mapping and
before the overlay: one instance per line (from, to, 0xAABBGGRR color as RGBA8 vertex data),
expanded in `debug_lines.slang` to a screen-space quad 1.5 points wide with a one-pixel
anti-aliased edge, clipped at the near plane, with the unjittered view-projection (the
resolved image is unjittered). Colors are display sRGB: the shader decodes them so the sRGB
target stores exactly the given value. Default: on top of everything; the overlay's
"Physics lines depth-tested" samples the scene depth and draws hidden parts at 30% opacity.
The 5.6 MB-per-frame line buffer (Upload memory, 200000 lines, the producer's cap; 16.0 MB
with 3 frames in flight) is created at renderer init, not when the view is first turned on
(creating it in the loop cost a ~30 ms frame on the first U press); lines past the cap are
dropped and counted. Physics lines and particle emitter gizmos are copied into it from two
spans, without concatenating them in a vector first. A small label
"Physics view (U): N lines" sits at the bottom left, with the producer's statistics of its
last build (`DebugLineStats`: bodies, static lines and triangles within the radius used,
contacts, queries, build time) and the color legend (`DebugLineList::legend`) below it. `ENGINE_PHYSICS_VIEW=1` starts with the
view on. In the collector, Sponza's triangle mesh within 25 m of the camera alone fills the
producer's 200000-line cap, so the list is truncated (the ceiling and arches come first in
Jolt's order; the floor and the bottles' triggers can be missing): for the physics side to
prioritize (nearest first, or fewer mesh triangles).

## Atmosphere and procedural sky

`Atmosphere.h/.cpp`, `RendererAtmosphere.cpp`, `shaders/include/atmosphere.slang`,
`atmosphere_*.slang`, `sky_atmosphere.slang`, `ibl_sky_capture.slang`. Hillaire 2020 with
Earth's parameters (Rayleigh, Mie g 0.8, ozone, ground albedo 0.3), distances in km:

| LUT | Size | When |
|---|---|---|
| Transmittance (Bruneton mapping) | 256 x 64 RGBA16F | once at init (with the next: 1.1 ms GPU) |
| Multiple scattering (64 directions, geometric series) | 32 x 32 | once at init |
| Sky-view (azimuth from the sun, nonlinear zenith around the horizon) | 192 x 108 | every frame, graph compute pass |

The background (`sky_atmosphere.slang`) reads the sky-view LUT and adds a limb-darkened sun
disk (0.27 degrees, clamped to 30000 to stay in RGBA16F) through the transmittance LUT,
optionally blended with the scene's image (`hdri_blend`, scaled to the sky's mean
luminance). Units: the sun has `kSunIlluminance` = pi at the top of the atmosphere, so a white
surface under a high sun has a radiance of about 1; the scene light's lux only scale it
relative to the calibration ("Lights and exposure"). The sun's color at the camera is
`atmosphere::transmittance()` on the CPU each frame (it reddens and dims toward the horizon
and is zero below it). Calibration at commit: the environment sun is the transmitted sun for
the scene's starting direction; the sky's mean luminance comes from the CPU single-scattering
model x 1.3. The CPU model is unit tested (`tests/rendering/AtmosphereTests.cpp`: LUT mapping
round trip, transmittance values and reddening, a blue sky brighter toward the sun, night).

**Image-based lighting from the sky.** `ibl_sky_capture.slang` integrates the atmosphere
directly (32 steps; 16 below the horizon, where the sunlit ground adds its bounce) into a
128-texel environment cube; then mips, irradiance and prefiltering run through the same banded
`Environment` code as an image, with 128 samples (the sky is smooth). Two slots are allocated
once; a rebuild goes to the free slot within the frame's GPU headroom (0.3-2.5 ms per frame,
about 10M samples in all, so 1-7 frames) and is swapped in when the background queue has
finished it. The free slot is reused only after the frames that read it as the active IBL have
completed. A rebuild starts when the sun moved by more than 0.5 degrees, its illuminance
changed by more than 2%, the blend changed, or the camera altitude by 50 m. A scene upload
builds the first IBL for the scene's starting sun (`RenderEnvironment::sun_direction`) and the
commit waits for it, so a scene never starts with the wrong sky light. Nothing is allocated
per frame; no pipeline is created (the capture pipeline is in `IblShared`).

**Aerial perspective** is folded into the froxel volume: in sky mode the fog inject adds the
atmosphere's Rayleigh and Mie scattering at ground density, lit by the shadowed sun and the
sky, so the air is shadowed like the fog (only while the fog volume is on). Beyond the
volume's range only the background has it; scenes much larger than 150 m would need
Hillaire's separate aerial-perspective volume (not implemented).

Look: a clear sky is much darker than the partly cloudy HDRI (sun : sky illuminance about
14 : 1 against 4 : 1), so shaded areas and metals reflecting the sky are dark at the
calibrated exposure; scenes with `"sky": "atmosphere"` want `"exposure": 1` or so.

## Volumetric fog

`VolumetricFog.h/.cpp`, `fog_inject.slang`, `fog_integrate.slang`,
`shaders/include/fog_apply.slang`. A view-aligned froxel grid, 16 x 16 internal pixels by 64
slices spaced exponentially in view depth from 0.25 m to the fog range (160 x 90 x 64 at
1440p, RGBA16F, 7.4 MB per volume):

1. **Inject** (one thread per froxel): height-fog density and albedo; in-scattered light from
   the sun through the cascaded shadow map (one bilinear comparison tap, cascade by view
   depth: the light shafts) with a Henyey-Greenstein phase of the scene's anisotropy, the sky
   (irradiance cube, mean of up and down), the punctual lights (unshadowed), and in sky mode
   the air. The sample sits at a different depth in its froxel every frame (Halton base 3,
   16 phases) and is blended with last frame's volume at the reprojected position (10% new),
   which turns the jitter into a smooth integral and removes shadow-map aliasing. The two
   scattering volumes are persistent and ping-pong (imported into the graph); this frame's is
   next frame's history, nothing is copied.
2. **Integrate** (one thread per column): front-to-back energy-conserving integration
   (Hillaire 2015), in-scatter and transmittance per slice (a transient 3D texture).
3. **Apply**: the forward pass and both sky shaders sample the integrated volume trilinearly
   at the pixel and its view depth: color * T + S. The SSR composite multiplies its term by T.

On when the scene's `fog.density` > 0 and the overlay's "Volumetric fog" is on (sliders:
density, anisotropy, range). `ENGINE_FOG=0|1` and `ENGINE_FOG_DENSITY=x` override it.

## Screen-space reflections

`ScreenSpaceReflections.h/.cpp`, `ssr_*.slang`. Needs last frame's resolved image, so it runs
only with TAA or the temporal upscaler.

- The forward pass writes two more targets (pipeline variants with four color targets, also
  for the sky): an octahedral world normal (RG16F) and the specular weight (E x energy
  compensation x specular occlusion) with the perceptual roughness (RGBA8).
- **Hi-Z**: closest-depth (reverse Z: max) pyramid at half the internal resolution, one
  compute pass per mip (graph views; an odd last row or column folds into the last cell).
- **Trace** (half resolution, at most 64 iterations): one ray per pixel, the mirror direction
  or a GGX half vector from the brighter 70% of the lobe (interleaved gradient noise per
  frame), marched in screen space (x, y in Hi-Z pixels, device depth, which is affine in screen
  space): up a level after passing in front of a cell, down a level where the ray may be
  behind its closest surface, a hit at level 0 within the thickness (0.25 m + 2% of the
  distance). The color is last frame's resolved image at the hit, reprojected with the motion
  vectors. Confidence fades within 6% of the screen edges (at the hit and at the reprojected
  point), over the last 30% of the ray (as long as the scene), near the roughness cutoff, and
  for rays that turn back toward the camera.
- **Temporal**: last frame's result reprojected with the surface motion, clamped to the 3 x 3
  neighbourhood (box widened by 10%), 15% new.
- **Composite** (internal resolution, additive blend): depth-aware upsample of the four
  nearest texels; adds weight x (reflection x intensity - environment x confidence), so the
  prefiltered environment is replaced where the reflection is known. Debug view 9 shows it.

Defaults: max roughness 0.8 (Sponza's floor is rough: its reflections are blurry and mostly
remove sky light that leaked into the IBL under the arcades; the metal embroidery, vases and
the bottle get sharp ones), intensity 1, thickness 0.25 m. Overlay: toggle and sliders.
`ENGINE_SSR=0|1`, `ENGINE_SSR_MAX_ROUGHNESS=x`.

## Present rate (2026-12-01)

`PresentPacer.h` (pure, unit tested in `tests/rendering/PresentPacerTests.cpp`) picks how many
display refreshes each frame is shown for; `Renderer::update_present_rate()` feeds it once per
frame and applies the result with `Device::set_present_min_duration((interval - 0.5) / refresh)`
(Metal: `presentDrawable:afterMinimumDuration:`; half a period of slack so the drawable goes up
at exactly the `interval`-th vertical blank). Why: with vsync a GPU that needs a little more
than one period shows frames for 1 and 2 refreshes in an irregular mix (8.3 / 16.7 ms at
120 Hz); a steady 60 Hz looks smoother.

- **Input**: `Device::last_gpu_frame_busy_ms()`, the smaller of a frame's GPU duration and the
  time between the previous frame's end and its end. When the GPU is behind, consecutive
  command buffers overlap and the plain duration overstates the cost (headless effects scene:
  duration 10.3 ms, cost per frame 7.35 ms).
- **Drop** (interval + 1) when 6 of the last 60 frames cost more than interval x period.
- **Raise** directly when a full window fits 0.75 x the faster budget (2 frames allowed over),
  at least 2 s after the last change. GPU clocks drop when the GPU has slack: in a quiet-window
  run at 60 Hz the passes took ~40% longer than at full rate (SSAO 1.94 vs 1.31 ms, forward
  2.71 vs 1.97), so the cost measured at a lower rate overstates the cost at the full rate.
  Hence also:
- **Probe**: after 5 s at the lower rate, try the faster one; the first 30 frames are ignored
  (clocks ramp up), then a window of 60 frames is judged like a drop. A failed probe returns
  to the lower rate and doubles the delay (5, 10, 20, 40, 60 s max); the delay resets only
  after 30 s at the faster rate, so a scene on the edge settles at the lower rate with rare
  probes instead of flipping. A failing probe shows up to ~0.75 s of irregular frames.
- **Grace**: 1.5 s ignored after start and after each scene swap (`hold()`).
- **Floor**: auto never presents below 55 Hz (60 Hz displays: never reduces; 120 Hz: 60;
  240 Hz: 120, 80, 60 in steps).
- Transitions are logged ("Present rate: 120 -> 60 Hz ...", "trying 120 Hz", "does not
  hold", "holds"); the stats overlay shows the current rate, the settings window has a
  "Present rate" combo.

Settings: `RendererDesc::present_rate` (`PresentRateMode::Auto` default, `Display` = every
refresh, the old behaviour, `Fixed` = the display rate divided down to at most
`present_fixed_hz`, default 60), `ENGINE_PRESENT_RATE=auto|display|<Hz>`. Inactive headless
and without vsync. `Renderer::present_period_seconds()` gives the expected present period
(interval / refresh) for simulation time. Vulkan: CPU-side pacing before `vkQueuePresentKHR`
(`VK_EXT_present_timing` is not used yet).

Not verified on screen: frames of a quiet background window are never presented, and test
runs are headless now, so the actual on-screen cadence (steady 16.7 ms at 60 Hz, how a probe
looks) needs a play session in a visible window.

## Reference measurements (2026-12-01: present rate, TAA upsampling, contact shadows)

examples/effects (Sponza + particles), Release, 2560x1440 output, **headless** (nothing paces
frames, so the frame interval is the GPU's throughput), 1200-1500 frames, medians of the
per-second averages after the first 2 s, 2 runs each (spread within 0.05 ms unless noted;
machine load average 1.4-8). "Cost" = frame interval; per-pass numbers are the engine's pass
timers, which overlap when the GPU is behind (shadows, the first pass of a frame, absorbs
the previous frame's tail: 3.6 ms with SSR on, 0.6 ms with SSR off).

| Configuration | Cost per frame | shadows | SSAO | forward | TAA | SSR | contact | particles |
|---|---|---|---|---|---|---|---|---|
| Before (build of 42490f4), native TAA | 9.85-10.04 | 3.60 | 1.30 | 1.96 | 1.21 | 2.10 | 1.33 | 0.52 |
| After, native TAA (image identical: mean diff 0.001) | 9.53-9.66 | 3.62 | 1.31 | 1.97 | 1.23 | 2.11 | 0.93 | 0.52 |
| After, TAA upsampling 0.85 | 7.81 | 3.42 | 0.92 | 1.49 | 1.31 | 1.57 | 0.69 | 0.43 |
| After, TAA upsampling 0.80 | 7.30-7.36 | 3.34 | 0.81 | 1.35 | 1.31 | 1.41 | 0.62 | 0.44 |
| After, TAA upsampling 0.75 | 6.82 | 3.28 | 0.71 | 1.22 | 1.31 | 1.25 | 0.56 | 0.37 |
| MetalFX 0.75 (for comparison) | 9.56 | 1.28 | 0.69 | 1.15 | 4.33 (upscale) | 1.09 | 0.75 | 0.29 |

Marginal costs at native resolution (headless, feature off vs on, before this change): SSR
1.9 ms (of which ~0.95 ms tracing, the rest the forward pass's two extra targets, Hi-Z,
temporal and composite), SSAO 1.4 ms, contact shadows 1.24 ms (now ~0.9).

- **Contact shadows**: the ray now steps in homogeneous clip space and linearizes the depth
  buffer with two projection rows instead of three 4x4 transforms per step (same result up
  to float rounding; final image identical). -0.4 ms.
- **TAA upsampling** quality (static camera, 120 frames, against native): mean difference
  0.64 / 0.76 / 0.88 levels at 0.85 / 0.80 / 0.75, p99 9 / 11 / 12. Zoomed crops (chains,
  ivy, banners, floor, distant arches) at 2x: 0.85 and 0.80 not distinguishable from native
  when still or in the slow orbit of `ENGINE_CAMERA_MOTION=1`; 0.75 shows slightly blockier
  ivy in motion. Fast motion was not compared.
- **Default kept at native (taa_render_scale 1)**: the plan's target is 60 fps at 1440p
  internal resolution, which native TAA meets (9.6 ms), and with the auto present rate the
  heavy scene now runs at a steady 60 Hz instead of an irregular 120 Hz. A simulation that wants
  120 Hz on this scene sets the TAA render scale to 0.8 (7.3 ms, 12% under the 8.33 ms
  period). 0.85 (7.8 ms) leaves too little room for the window server's compositing and
  frame-to-frame variation.
- Present rate in a quiet window (before test runs became headless only; frames not shown
  on screen): with auto, native drops to 60 Hz 0.7 s after start, and probes at 5 / 10 / 20 /
  40 s fail as expected. With scale 0.8 the probes also failed. That was with the plain GPU
  duration as input, which overlap inflates to 10-14 ms; the input is now the busy time
  (headless: 7.36 ms at 0.8, matching the 7.30 ms interval). Whether 0.8 holds 120 Hz with
  that input needs a visible window.

## Pacing at startup

Reported: in the first frames after the window appears, frame 5-7 waits 20-30 ms in
`nextDrawable` (the first 3-5 frames run at 1-9 ms intervals while 3 drawables are free).
Tracy captures of the first 5 s of the collector (battery, Low Power Mode, 60 Hz, load 7-12):
the long early frame waits in `begin_frame` for the GPU (the first real frames take 20+ ms of
GPU time), and a second one around frame 15 has 8.7 ms in "Events and input" plus the
drawable wait. Tried, three runs each, max of the first 40 intervals: 2 frames in flight
27.2 / 25.0 / 21.7 ms against 3 in flight 22.3 / 29.3 / 22.9 ms; 8 warm-up frames before the
window is shown 22.9 / 32.1 / 23.9 ms against 1: 23.3 / 25.9 / 24.2 ms. Neither changes it
beyond noise, so both stay at their previous values (3 in flight, 1 warm-up frame) behind
`ENGINE_FRAMES_IN_FLIGHT` and `ENGINE_WARMUP_FRAMES` for further study. Most likely cause:
the GPU clock governor starts low after the loading phase (Low Power Mode), so the first
frames' GPU time is long whatever the CPU does; the "Events and input" spike is outside the
renderer.

Revisited (2026-11-30, AC power, 120 Hz display, examples/effects = Sponza + particles, quiet
background window, Release): per-pass GPU times of the first real frames show first-use
costs the single warm-up frame did not absorb: depth prepass 4-20 ms (0.1 ms steady), forward
4.9-6.2 ms (1.9), SSAO and contact shadows 4.7 ms (1.2), particle simulation 2.4 ms (0.03);
the first frame's GPU time was 14-36 ms, the second 15-23 ms. Worst of the first 12 frame
intervals, five alternating runs each: 1 warm-up frame 37.4 / 10.9 / 9.0 / 12.1 / 23.3 ms
(and 19-40 ms in four of six Tracy runs), 3 warm-up frames 9.2 / 10.1 / 9.6 / 11.3 / 10.2 ms
(9.3 / 15.6 / 13.0 ms in three later Debug Tracy runs). The default is now 3 warm-up frames
(about 6 ms more GPU time at load, while the window is still hidden).

Checked again (2026-12-10, M4 Pro, headless 2560x1440 at 60 Hz pacing, 3 frames in flight, frame
log): the first real frames' GPU times equal the steady state, so the warm-up absorbs the
first-use costs. effects (Sponza + particles): first frame 5.8 ms GPU, then 5.6 ms (shadows 0.6,
depth 0.1, SSAO 0.8, forward 1.3, the steady values); fluid: 5.5 ms, then 5.4 ms. A run with a
5.8 ms shadow pass in its second frame did not repeat (another process was using the GPU). Vulkan
(MoltenVK) is noisier but shows no first-frame step either. What remains in a window is the
swapchain queue filling: three drawables are free at start, so the first frames run 1-9 ms apart
and the fourth waits for a refresh. That needs a window to measure; nothing was changed. To check
on a display (Release; the frame log has `interval_ms` per frame):
`ENGINE_FRAME_LOG=/tmp/startup.csv ./build/Release/engine/engine examples/effects --frames 240 --foreground`
and the worst `interval_ms` of the first 12 frames (five runs; 9-12 ms at 120 Hz was the previous
result).

## Render graph (Phase 6)

`RenderGraph.h/.cpp`; the frame's declaration and pass bodies are in `RendererPasses.cpp`.
The frame is declared as passes with the textures each reads and writes and the
`ResourceState` it needs them in. `build_frame_graph()` declares and compiles it at load, on a
resize, and when an overlay setting adds or removes passes (anti-aliasing mode, SSAO, bloom,
aliasing, depth-tested physics lines, and the Phase 6 features); never per frame. Compiling:

1. **Culls** passes nothing uses (kept: side effects, writes to imported textures, writes a
   kept pass reads).
2. **Lifetimes** of transient textures: first and last kept pass that touches the texture or
   one of its views.
3. **Placement** (aliasing on): transients go into one heap, largest first, each at the lowest
   offset that does not overlap a texture alive at the same time. Off (or a backend without
   placed resources): one allocation each.
4. **Barriers**: before each pass every texture moves from where it was left to the declared
   state; transients start `Undefined`, imported textures at their declared initial state and
   end at their final state. A storage write after a storage write gets a barrier too.

`execute(cmd, first, last)` then only walks arrays: barriers, then each pass's callback (a
`std::function` made at declaration time), which records its own render or compute pass with
`texture(id)`. The frame runs passes up to the output pass, acquires the swapchain image,
binds it and runs the rest. Imported textures: the shadow map (contents rebuilt each frame,
so its initial state is `Undefined`), the TAA histories (bound per frame: this frame's output
and last frame's, ping-pong), the upscaler's output and exposure texture, the swapchain image
(final state left to the renderer, which presents it or copies it for a screenshot).

Transient: scene depth, HDR color, motion vectors, the three SSAO targets, the bloom chain
(and its per-mip views). Sponza at 2560x1440, TAA: 63.2 MB of transients in a 63.2 MB heap
instead of 70.3 MB (the bloom chain reuses the SSAO targets' memory; depth, color and motion
are alive across most of the frame). The planning half takes a memory-requirements function,
so `tests/rendering/RenderGraphTests.cpp` checks barriers, culling, aliasing (textures alive at
the same time never overlap; each aliased texture starts from `Undefined`) and views without
a device. `--log-level debug` prints the compiled graph (passes, accesses, barriers, offsets).

Metal: the heap is a placement `MTLHeap` with `hazardTrackingMode = Tracked`, so Metal orders
accesses to its resources itself (at heap granularity) and barriers stay no-ops. Vulkan: one
`VkDeviceMemory`, `vkBindImageMemory` at each offset; a barrier from `Undefined` waits for all
earlier work on that memory (`ALL_COMMANDS` / `MEMORY_WRITE`), which covers the aliasing
hazard; the other transitions map to layouts as listed under "Resource states".
`ENGINE_RG_ALIAS=0` (or the overlay's "Alias transient targets") turns aliasing off.

Port check (Release, Sponza, 90 frames, overlay off): anti-aliasing off gives a bit-identical
image to the hand-written frame; TAA differs in at most a few pixels by 3 levels (the first
frame binds the empty history instead of the scene color; the shader ignores it); MetalFX
0.08 levels mean (MetalFX itself is not bit-reproducible run to run). Cost: see
"Reference measurements (Phase 6a)".

## RHI design

The RHI is a thin, explicit layer shaped so that both Metal and Vulkan map onto it without
emulation. It contains only what the current phases need.

**Objects and lifetime.** One `rhi::Device` (abstract class, chosen by `rhi::create_device()`).
Resources are small value handles (`index + generation`) into backend pools: `BufferHandle`,
`TextureHandle`, `SamplerHandle`, `ShaderLibraryHandle`, `GraphicsPipelineHandle`,
`ComputePipelineHandle`. Stale handles are rejected by the generation check. `destroy()`
may be called at any time; the backend keeps the object alive while frames in flight use
it (Metal: command buffers retain resources; Vulkan must queue deletions per frame slot).

**Creation is load time only.** `create_*` and `load_shader_library` may allocate and block
(initial data is uploaded synchronously through a staging buffer). Nothing in the frame loop
creates a resource, a shader or a pipeline.

**Memory types.** `GpuOnly` (device local, private storage on Metal), `Upload` (persistently
mapped, CPU writes, GPU reads; write-combined on Metal), `Readback` (persistently mapped, GPU
writes). Per-frame CPU-written data lives in `Upload` buffers partitioned per frame in flight
(`UniformRing`, the overlay's vertex/index regions). `Device::allocated_memory_bytes()`
reports the GPU memory in use (Metal `currentAllocatedSize`; Vulkan: `VK_EXT_memory_budget`).

**Frames in flight.** `begin_frame()` waits until the GPU finished the frame that last used the
slot (3 frames in flight by default), then returns that frame's `CommandList`.
`acquire_swapchain_texture()` is called as late as possible; `end_frame()` submits and presents.
Metal: a `MTLSharedEvent` signalled with the frame number. Vulkan: one `VkFence` + command pool
per slot, binary semaphores for acquire/present.

**Load-time GPU work.** `begin_immediate()` returns a second command list outside the frame;
`submit_immediate()` submits it and waits. Used only at renderer init (BRDF LUT) and by the
blocking `load_scene_assets()` (start-up warm-up frame). Vulkan: a dedicated command pool and a fence.

**Background GPU work.** `begin_background()` / `submit_background()` record and submit a
command list to a second queue without waiting; the submit returns a ticket,
`background_complete(ticket)` polls and `wait_background(ticket)` blocks. Scene uploads and
the IBL precomputation run there (see "Asynchronous scene upload"). Frames use what it wrote
only after the CPU has seen its ticket complete. `CommandList::copy_buffer()` and
`copy_buffer_to_texture()` (a band of rows of one mip and layer) copy from staging memory.
Metal: a second `MTLCommandQueue`, a 16-entry ring of command buffers whose status is polled,
consecutive copies share one blit encoder. Vulkan: see the mapping below.

**Pacing.** The swapchain presents with vsync (`CAMetalLayer.displaySyncEnabled`, 3 drawables;
Vulkan: FIFO). The application's sleep-based frame limiter is turned off when the renderer
paces frames. At init the renderer records and submits one full frame (shadows, forward,
tone mapping into a stand-in target) so first use of targets, textures and pipelines does
not land in the first frames of the loop (first-frame GPU time 31.6 ms -> 8.8 ms on Sponza).

**Textures.** `TextureType` is `Texture2D`, `Texture2DArray` (cascaded shadows) or
`TextureCube` (6 layers, faces +X -X +Y -Y +Z -Z; Vulkan creates it `CUBE_COMPATIBLE`).
`create_texture_view()` returns a `TextureHandle` for a mip/layer range reinterpreted as
another type: one cube mip as a 2D array for compute writes, one array layer as a 2D depth
attachment. Metal: `newTextureViewWithPixelFormat:textureType:levels:slices:`. Vulkan: a
`VkImageView`; barriers on a view cover only its subresource range. Destroy views first.
Formats include `RGBA16Float`, `RG16Float`, `RG11B10Float` (bloom; Vulkan
`B10G11R11_UFLOAT_PACK32`), `R16Float`, `D16Unorm`, and the sampled-only
block formats `BC7*` and `ASTC4x4*`; `Device::supports_format()` says what the GPU can
sample (Metal: `MTLGPUFamilyApple2` for ASTC, `supportsBCTextureCompression` for BC;
Vulkan: `textureCompressionASTC_LDR` / `textureCompressionBC`). Initial data rows are rows of
blocks for compressed formats (`texture_level_bytes()`).

**Pipelines.** `GraphicsPipelineDesc` is fully baked: shaders (library + entry point), vertex
layout, topology, raster, depth and blend state, and attachment formats. No render pass objects:
Vulkan uses dynamic rendering (1.3), Metal has none. Changing any state means another pipeline,
created at load time. Two exceptions are dynamic state on both APIs: viewport/scissor, and
depth bias values (`depth_bias = true` in the pipeline, values from
`CommandList::set_depth_bias()`; Vulkan `VK_DYNAMIC_STATE_DEPTH_BIAS`). A pipeline without a
fragment library is depth-only (shadow maps).

**Compute.** `ComputePipelineDesc{compute, thread_group_size}`; `thread_group_size` must equal
the shader's `[numthreads]` (Vulkan reads it from SPIR-V; Metal needs it at every dispatch).
Recording: `begin_compute_pass(label)`, `set_compute_pipeline`, the usual `set_uniform_buffer` /
`set_texture` / `set_sampler`, `set_storage_texture(slot, texture_or_view)`, `dispatch(groups)`,
`end_compute_pass()`. Metal: one `MTLComputeCommandEncoder` (serial dispatch) per pass.
Vulkan: no pass object; push descriptors on the compute bind point. Barriers are only legal
between passes, so dependent dispatches (write, then read) go in separate compute passes
with a `ShaderWrite -> ShaderRead` barrier between them; independent dispatches can share a
pass. `generate_mips(texture)` (outside passes, `CopyDst` state) fills a mip chain with a
box filter: Metal `generateMipmapsForTexture`, Vulkan a `vkCmdBlitImage` chain.

**Binding model.** Slot-based, per resource kind, visible to all stages of the current pipeline:
`set_uniform_buffer(slot, buffer, offset)`, `set_texture(slot, tex)`, `set_sampler(slot, s)`,
`set_storage_texture(slot, tex)`. Slang declares each binding for both targets explicitly:

| Kind | Slang | Metal | Vulkan (set 0) |
|---|---|---|---|
| uniform buffer N | `register(bN)`, `[[vk::binding(N)]]` | `[[buffer(N)]]` | binding N |
| texture N | `register(tN)`, `[[vk::binding(16 + N)]]` | `[[texture(N)]]` | binding 16 + N |
| sampler N | `register(sN)`, `[[vk::binding(32 + N)]]` | `[[sampler(N)]]` | binding 32 + N |
| storage texture N | `register(uN)`, `[[vk::binding(48 + N)]]` | `[[texture(N)]]` | binding 48 + N |
| vertex buffer N | stage input | `[[buffer(30 - N)]]` | vertex binding N |

Storage textures share MSL's texture index space, and Slang ignores `u` registers for Metal:
it gives each RW texture the lowest free `[[texture(n)]]`. Rule: a shader's sampled textures
use `t0..t(k-1)` without gaps and its storage textures `u(k), u(k+1), ...` in declaration
order. Slang also lays out globals across *all* entry points of a file, so entry points with
different bindings go in different files (hence the three `ibl_*.slang` files). Check the
generated `<build>/engine/shaders/*.metal` when adding bindings.

The Vulkan backend implements this with one descriptor set layout per pipeline and push
descriptors (`VK_KHR_push_descriptor`, core in 1.4), which needs no descriptor pool management
in the frame loop. Bindless (argument buffers / descriptor indexing) is a Phase 6 addition for
GPU-driven rendering, not a replacement of this model.

**Resource states.** Textures move between `ResourceState`s with explicit
`CommandList::barrier(texture, before, after)` calls, outside passes. Vulkan turns these
into image layout transitions (`vkCmdPipelineBarrier2`); Metal tracks hazards automatically and
ignores them. Renderer code must still issue them: attachments in `RenderTarget`/`DepthWrite`
when a pass begins, `ShaderWrite` for storage textures, `ShaderRead` before sampling, the
swapchain texture in `Present` when the frame ends, `CopySrc`/`CopyDst` for copies and mip
generation. A render graph can generate these calls later.

**Render passes.** `begin_render_pass(desc)` with load/store ops and clear values; draw state is
reset at the start of each pass, and the viewport/scissor default to the full target.
`TextureUsage::Transient` marks attachments that never leave tile memory (Metal memoryless,
Vulkan lazily allocated).

**GPU pass timing.** `RenderPassDesc::timing_slot` / `begin_compute_pass(label, slot)` time a
pass; `Device::read_pass_timings()` returns the last completed frame's times per slot. Passes
overlap on a tile-based GPU (the next pass's vertex work starts during the previous pass's
fragment work), so times are *exclusive*: each pass is charged from the end of the previously
finishing timed pass to its own end, and they add up to the frame. Metal: one
`MTLCounterSampleBuffer` per frame in flight (timestamp set, stage-boundary sampling: start
of vertex, end of fragment), resolved on the CPU after the frame completed. (A GPU resolve
blit at the end of the frame read stale end-of-fragment samples for the last pass: the blit
is not ordered after counter writes.) Vulkan: a timestamp query pool per frame slot,
`vkCmdWriteTimestamp2` around `vkCmdBeginRendering`/`vkCmdEndRendering`, read after the
frame fence, `timestampPeriod` for ns. The overlay shows the groups; the log prints
per-second averages at debug level (`--log-level debug`).

**Ray tracing (Phase 10a).** Inline ray queries in compute shaders (Slang `RayQuery`: Metal
`intersection_query`, Vulkan `VK_KHR_ray_query`); no ray tracing pipelines or shader binding
tables, so the RHI only adds acceleration structures. `Device::supports_ray_tracing()` (Metal
`supportsRaytracing`: every Apple silicon GPU, hardware-accelerated from M3);
`create_bottom_level(BottomLevelDesc)` sizes and allocates a structure (and its build scratch)
for triangle geometries (positions as three floats at the start of each vertex, 32-bit indices,
an opaque flag per geometry; buffers with `BufferUsage::AccelerationStructureInput`);
`create_top_level(TopLevelDesc)` for up to `max_instances` instances of a fixed list of
bottom-level structures, with its own instance memory (one region per frame in flight) and
scratch, so `CommandList::build_top_level(tlas, span<RayTracingInstance>)` every frame allocates
nothing; `build_bottom_level(blas)` records a build (outside passes; the scratch is released once
recorded); `set_acceleration_structure(slot, tlas)` binds it in a compute pass at a storage-buffer
slot (Slang `RaytracingAccelerationStructure` at `register(tN, space1)`: Metal
`setAccelerationStructure:atBufferIndex:` plus `useResources:` of its bottom-level structures,
Vulkan a push descriptor of type `ACCELERATION_STRUCTURE_KHR` at binding 64 + N).
`RayTracingInstance` is a row-major 3x4 transform (Vulkan's `VkTransformMatrixKHR`; Metal's
column-major packed matrix is converted by the backend), a 24-bit user id
(`CommittedInstanceID`), an 8-bit mask and the bottom-level index. Metal uses
`MTLAccelerationStructureUserIDInstanceDescriptor` and disables triangle culling per instance;
alpha-tested geometry is non-opaque with `allowDuplicateIntersectionFunctionInvocation = NO`.
Front faces are not used (the shaders compare the triangle's normal with the ray), so the
winding conventions of the two APIs do not matter. Vulkan mapping: `VK_KHR_acceleration_structure`
(`vkGetAccelerationStructureBuildSizesKHR`, a buffer per structure, device addresses for the
build inputs) and a barrier `ACCELERATION_STRUCTURE_WRITE -> READ` after each build.
`TextureType::TextureCubeArray` (reflection probes) maps to `MTLTextureTypeCubeArray` and
`VK_IMAGE_VIEW_TYPE_CUBE_ARRAY`. `copy_buffer` also copies GPU to GPU (`BufferUsage::CopySrc`).
`kMaxTimedPasses` is 46 (44 until the terrain water's two slots, 2026-12-16).

**Coordinate conventions.** Right-handed world, +Y up. Clip space +Y up, depth 0..1
(`GLM_FORCE_DEPTH_ZERO_TO_ONE`). The Vulkan backend flips Y with a negative viewport height
(core since 1.1) so the same matrices and the counter-clockwise front face work on both APIs.
Viewport and scissor rectangles are in pixels, origin top-left. Texture UV (0,0) is the top-left
of the first row in memory, matching glTF and stb_image, so images are never flipped. Reverse Z
with an infinite far plane: depth clears to 0, tests use `GreaterEqual`. Shadow maps use reverse
Z too (orthographic: depth 1 nearest the light), and their comparison sampler uses
`GreaterEqual` (lit where receiver >= occluder).

**Color.** The swapchain is `BGRA8Srgb` (CAMetalLayer colorspace sRGB); shaders output linear
color and the hardware encodes. Color textures (base color, emissive) are sRGB formats, so
sampling returns linear values; data textures (normal, metallic-roughness, occlusion) are
UNORM. CPU mips are generated in linear space. Scene color is linear HDR (`RGBA16Float`).

**Matrices.** glm matrices are column-major; Slang uses `mul(M, v)` with its default layout, and
the generated MSL and SPIR-V read them column-major. Uniform structs use only `float4x4`,
`float4` and `uint4` so the C++ (glm), Metal and std140 layouts agree (see `ShaderTypes.h`).

## Vulkan backend (parallel track, 2026-12-09)

`engine/rendering/vulkan/` implements `rhi::Device` and `rhi::CommandList` on Vulkan 1.3. No
Vulkan type leaves that folder: the window side is `platform/Window::create_vulkan_surface()`
(SDL), which the swapchain calls through `SwapchainDesc::create_surface`.

**Selecting it.** Metal is the default on Apple, Vulkan everywhere else. `--backend vulkan`
(or `metal`) on the command line, or `ENGINE_BACKEND=vulkan|metal`, picks one
(`rhi::resolve_backend`); on macOS Vulkan runs on MoltenVK. The window is created for the chosen
backend (`WindowDesc::vulkan`: `SDL_WINDOW_VULKAN` instead of `SDL_WINDOW_METAL`).
`ENGINE_GPU_VALIDATION=1` (or `DeviceDesc::validation`) turns on the Khronos validation layers
and the debug messenger. Validation messages are logged as errors and warnings, at most three
times per message id, and the run ends with a count ("Vulkan validation: no errors or
warnings").

**Build.** CMake option `ENGINE_ENABLE_VULKAN`, ON wherever `find_package(Vulkan)` succeeds.
Headers and loader come from the system, not from Conan:
- macOS: Homebrew `vulkan-headers`, `vulkan-loader`, `molten-vk`, and
  `vulkan-validationlayers` for validation;
- Linux: `libvulkan-dev`;
- Windows: the LunarG SDK.

These are the packages that also install the driver side (the MoltenVK ICD, Mesa drivers, the
validation layer manifests). The loader must find them at run time, so a Conan loader would
need the same system setup anyway. CI installs the same packages with apt. Memory goes through
the Vulkan Memory Allocator (VMA 3.3.0, MIT), vendored as one header in `third_party/vma`.
On macOS the loader's directory is added to the executable's rpath, because Homebrew's layer
manifest names the validation library without a path.

**Shaders.** Every Slang shader is also compiled to SPIR-V (`<name>.spv` next to the
`.metallib`). Slang renames a lone entry point to `main` in SPIR-V unless
`-fvk-use-entrypoint-name` is passed, so the build and hot reload both pass it. Hot reload
recompiles to SPIR-V on Vulkan through the same `ShaderHotReload` path. A small SPIR-V reflector
(`SpirvReflection.cpp`, no Vulkan headers) reads each entry point's bindings and workgroup size.

**Bindings.** There is one push-descriptor set layout per pipeline (`VK_KHR_push_descriptor`),
holding only the bindings its stages use. This matters because desktop drivers allow 32 push
descriptors, while the RHI binding map spans 0..83. Unbound bindings that a shader declares get
dummy resources: a 1x1 texture of the right view type, a sampler, a 256-byte buffer. No
descriptor pools are used in the frame loop.

**Synchronization and layouts.**
- `barrier()` uses the tracked layout as the old layout, and trusts `before` only when it is
  `Undefined`. A discard waits for all earlier work on the memory, which covers aliased
  placed textures.
- Each image's layout is tracked per mip and layer on the CPU.
- Render passes transition their attachments themselves.
- A texture created without data, outside a heap and not Transient starts in its read layout.
  The renderer samples some textures before anything writes them (the TAA history on its
  first frame, the 1x1x1 fog volume when fog is off), which Metal allows.
- Depth that is sampled or attached read-only uses `DEPTH_STENCIL_READ_ONLY_OPTIMAL`.
- Buffers use `VkBufferMemoryBarrier2` from `buffer_barrier()`.
- Y is flipped with a negative viewport height, so matrices and the front face are the same as
  on Metal.

**Queues and frames.**
- The background queue is a second queue of the graphics family. If there is none, it is a
  queue of another graphics + compute family, with every resource created `CONCURRENT`
  between the two families (MoltenVK exposes four families of one queue each). As a last
  resort, background work goes to the main queue.
- Background tickets signal a timeline semaphore.
- Frames use a fence, a command pool and a timestamp query pool per frame in flight.
  Destruction is deferred until the frame and the background ticket that last used a resource
  have finished.
- Pass timings use the same exclusive accounting as Metal.
- Headless runs use an offscreen swapchain: one `COLOR_ATTACHMENT | TRANSFER_SRC` image per
  frame in flight, read back for screenshots.
- `set_present_min_duration` is CPU pacing before `vkQueuePresentKHR`.

**Ray tracing.** `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` + buffer device address
when the device has them: BLAS/TLAS builds with their barriers, and the TLAS as an
`ACCELERATION_STRUCTURE_KHR` push descriptor. Shader modules that need `RayQueryKHR` are
skipped when ray tracing is unsupported. MoltenVK has neither extension, so there
`supports_ray_tracing()` is false and the renderer's fallbacks run: light probes and
reflection probes are off, and the scene is lit by the sky and its baked lightmaps.

**The ray tracing path is not working yet.** No GPU with these extensions was available.
Mesa's llvmpipe (lavapipe, Ubuntu 24.04) does expose ray queries, and there the probe warm-up
(`ProbeLighting::warm_up`, a one-triangle non-opaque BLAS) crashes inside llvmpipe's JIT code,
and so do the probe and lightmap GPU tests. The cause was not found: gdb cannot read registers
in the container, and validation reports nothing before the crash. It is either this backend's
structures or llvmpipe's ray queries. Ray tracing is therefore off on CPU implementations
(`VK_PHYSICAL_DEVICE_TYPE_CPU`) unless `ENGINE_VULKAN_RAY_TRACING=1`;
`ENGINE_VULKAN_RAY_TRACING=0` turns it off anywhere.

**CPU implementations.** llvmpipe runs shaders as native code, where an out-of-bounds access
is a segfault instead of a GPU's harmless read. So `robustBufferAccess` and `robustImageAccess`
stay on there (GPUs run without them, as Metal does).

**Linux (lavapipe, Ubuntu 24.04 container running the CI job, GCC 13, `ci` preset).**
- The build is clean.
- ctest passes (the three ray tracing tests are skipped; the docs/ test needs the gitignored
  `docs/`).
- `examples/hello` renders headless with clean validation, at about 54 ms per frame on the
  CPU.
- lavapipe reports process memory as heap usage, so the overlay's "GPU memory" is large there.

**Editor and ImGui.** `--backend vulkan --editor` runs: headless editor screenshots match
Metal at 70 dB. The debug overlay and the editor UI draw ImGui through the RHI with an engine
shader (`DebugOverlay`), so neither `imgui_impl_metal` nor `imgui_impl_vulkan` is used. The
`imgui_backends` library still compiles `imgui_impl_metal.mm` on Apple, but nothing calls it.

**Results on MoltenVK (Apple M4 Pro, Debug build, 2026-12-09).** Every example renders headless
(`--backend vulkan --headless --frames 120 --screenshot ...`, 2560x1440) with no validation
errors or warnings, also with synchronization validation
(`VK_KHRONOS_VALIDATION_VALIDATE_SYNC=true`), which found the two hazards fixed while
bringing the backend up:
- read-only depth attachments now use `storeOp NONE`;
- buffer copies run in barrier-bracketed batches.

The GPU unit tests (`engine_tests "[gpu]"` with `ENGINE_BACKEND=vulkan`) pass, and the three
ray tracing tests are skipped. Shader hot reload swaps SPIR-V pipelines in a running Vulkan
frame loop.

Compared with Metal outside the overlay:
- hello, effects, fluid, ocean, terrain, vegetation and destruction: 42-70 dB PSNR (TAA noise
  and particle timing).
- sponza, collector and animation: 15-19 dB, entirely from their light probes, which need ray
  tracing. With `ENGINE_LIGHT_PROBES=0` on Metal they match at 39-43 dB. With the baked
  lightmaps present, sponza and collector reach 30 and 26 dB; dynamic objects such as the
  bottles keep only sky light.

Throughput, unpaced, 1500 frames, last second (fps, Metal / Vulkan):

| Example | Metal | Vulkan |
|---|---|---|
| hello | 421 | 403 |
| sponza | 160 | 171 |
| collector | 167 | 175 |
| effects | 173 | 168 |
| fluid | 172 | 165 |
| ocean | 189 | 185 |
| terrain | 209 | 213 |
| vegetation | 140 | 136 |
| animation | 168 | 185 |
| destruction | 298 | 289 |

The scenes with probes are cheaper on Vulkan because the probes are off there. The GPU-time
averages differ in meaning between the backends:
- Metal reports each command buffer's start to end, which includes overlap with the previous
  frame.
- Vulkan reports top-of-pipe to bottom-of-pipe timestamps.

So compare frames per second, not "GPU time".

**Not done.**
- FidelityFX FSR: `temporal_upscaler()` is `None`, and `AntiAliasing::TemporalUpscaler` falls
  back to TAA.
- `VK_EXT_present_timing`: pacing is CPU-side.
- Merging indirect draws into `vkCmdDrawIndexedIndirectCount`.
- A pipeline cache saved to disk.
- The windowed path (surface, swapchain, acquire/present, resize, `swapchain_visible`) is
  written but untested, because test runs never open a window.
- Ray tracing: never ran on a GPU, and crashes on llvmpipe (above).
- Linux CI runs only `examples/hello` headless on lavapipe (the other examples need the
  downloaded assets).

## Materials

glTF metallic-roughness: base color (sRGB) x factor, metallic-roughness (G roughness,
B metallic) x factors, tangent-space normal map x scale, occlusion (R) x strength (indirect
light only, plus Lagarde specular occlusion), emissive (sRGB) x factor x
`KHR_materials_emissive_strength`. Missing maps bind 1x1 defaults: white sRGB (base color,
emissive), white linear (metallic-roughness, occlusion), flat normal (128, 128, 255), so the
factors alone apply. Per-material uniforms (`MaterialData`) sit at 256-byte slots of one GPU
buffer. Draws are sorted by pipeline (opaque, opaque double-sided, masked, masked
double-sided), then material.

Alpha modes: `OPAQUE`, `MASK` (alpha test with the material's cutoff, also in the shadow
pass). `BLEND` is not implemented yet: such materials are alpha-tested at 0.5 (logged).
Sorted transparency (and transmission/volume extensions, rendered as opaque) are later work.
Double-sided materials disable culling and flip the tangent frame on back faces.

**Tangents.** From the file when present. Otherwise MikkTSpace (the reference
`mikktspace.c`) on the unwelded triangles, then the vertices are welded again, so results
match what glTF exporters bake. The bitangent sign is negated for glTF's UV convention (v grows
down the image), so `bitangent = cross(N, T) * w` always points along the normal map's green
axis. Unit test: regenerated tangents match WaterBottle's baked ones (direction > 95 %, sign
> 99 % of corners). Only TEXCOORD_0 is supported; `KHR_texture_transform` and per-texture
samplers are not (every material texture repeats).

## Lighting

Cook-Torrance: GGX distribution, height-correlated Smith visibility, Schlick Fresnel,
Lambert diffuse, and multiple-scattering energy compensation (Fdez-Agüera 2019; uses the
BRDF LUT). Perceptual roughness is clamped to 0.045. Lights, all in one linear HDR target:

- **Sun**: one directional light with cascaded shadows. Taken from the environment map (see
  below), or from the first glTF `KHR_lights_punctual` directional light, or a default key light.
- **Punctual**: up to 8 point/spot lights from `KHR_lights_punctual` (candela), with the
  extension's range window and cone falloff. Looped per pixel; clustered forward shading
  (plan §3.3) replaces the fixed list when scenes have many lights.
- **IBL**: split-sum. Diffuse from the irradiance cube, specular from the prefiltered cube at
  mip `roughness * (mips - 1)` times `(F0 * A + B)` from the LUT. With light probes (Phase 10a)
  the diffuse irradiance comes from the probe volume where it covers the point and the specular
  from the local reflection probes, then the sky (`indirectLight()` in `pbr_lighting.slang`; see
  "Light probes").

Units: the environment map's radiance defines the scale (Poly Haven HDRIs are relative). The
sun extracted from it is in the same units, so sun and sky stay balanced. glTF punctual
intensities are used as given; scenes mixing them with an HDRI may need exposure tuning.

## Image-based lighting (load time, GPU compute)

When a scene's environment changes, `Environment::begin()` creates the textures and enqueues
the source image; `record()` then adds dispatches to the background queue a fixed amount per
frame (one cube face and a band of rows per dispatch, selected by `IblParams::region`). The
amount follows the GPU headroom: smoothed frame interval - GPU frame time - 1 ms, clamped to
0.3-2.5 ms, at 0.2 ns per sample (texels x samples per texel; measured 0.1-0.2 ns when the
GPU runs it alone). The whole precomputation is ~140M samples for a 1k map and ~600M for
Sponza's 2k map (22-30 ms of GPU time when run alone), so it spreads over ~15-60 frames.
GPU times of background submissions are not used to adapt this: work that overlaps frames
reads 2-5x longer, and a first version that calibrated from them throttled itself to 400
frames. The old environment keeps lighting the scene until the new one has finished. The
pipelines, sampler and the BRDF LUT (independent of the image) are created once at renderer
init (`IblShared`), so loading an environment creates no pipeline.

1. Equirectangular `.hdr` (stb_image) -> RGBA16F texture (half conversion, clamped to
   65000, done while copying into the staging ring) -> environment cube (`ibl_equirect.slang`),
   face size = image width / 4 (512 for a 2k map), then `generate_mips`.
2. Irradiance cube 32² (cosine convolution, 512 samples) and prefiltered specular cube
   (min(face, 512)², 6 mips, GGX, 1024 samples), both with filtered importance sampling: each
   sample reads the environment mip whose texel solid angle matches the sample's pdf, which
   avoids fireflies and noise (`ibl_convolve.slang`).
3. BRDF LUT 256² RGBA16F (`ibl_brdf_lut.slang`; RG16F is not a Metal tier-2 read-write
   format), once at renderer init.

The equirect source and the storage views are released when the GPU has finished; the
three cubes stay (32 MB for a 2k map), plus the shared LUT. Parameters live in the staging ring. The background is the environment cube's mip 0, drawn by
`sky.slang` after opaque geometry where depth is still 0.

**Sun extraction.** A clear-sky HDRI holds most of its energy in a few sun pixels. Left in
the IBL, that light would reach shadowed areas (IBL has no shadows) and the sun would cause
fireflies in prefiltering. `extract_sun()` finds the peak (if > 50x the mean), clamps the
pixels within 6° of it to the mean luminance of the 6-12° ring, and turns the removed energy
into a directional light (direction = energy-weighted centroid, RGB illuminance = removed
radiance x solid angle). `rotate_environment()` rotates the map about +Y first
(`environment_rotation` in main.json) so a scene can place the sun. Equirect convention
(shared by C++ and `common.slang`): u = 0.5 looks toward -Z, u = 0.75 toward +X, v = 0 is +Y.
Prefer HDRIs with real ground: "pure sky" variants have a black lower hemisphere, which leaves
downward-facing surfaces without sky or bounce light (in Sponza the arch undersides went flat
and dark; with the ground-included map they pick up warm ground bounce).

## Shadows

Four cascades of a 4096² `D16Unorm` array (`shadow_resolution`, set by the render quality: 1024²
low, 4096² medium and high; 2048² before 2026-12-15; recreated when it changes) (16-bit is enough for linear orthographic depth:
~0.6 mm over 40 m, at half of D32's bandwidth). Splits: practical scheme (lambda 0.75) up to
a fixed distance (the scene's bounding-box diagonal, so splits never move). Stability: each
cascade covers the bounding sphere of its frustum slice (size independent of camera rotation),
in a light basis that depends only on the light direction, with the center snapped to whole
texels; the depth range covers the scene's bounds so off-screen casters still cast. Unit test:
small camera moves shift a world point by whole shadow texels in every cascade.

Biasing: slope-scaled raster bias (dynamic: -1 constant, -2 slope; negative for reverse Z)
plus a normal offset of 1.5 texels (scaled per cascade and by angle) at lookup. Filtering:
5x5 PCF with 9 bilinear comparison taps (Castaño's optimized PCF weights); the last 10 % of
each cascade blends into the next to hide seams. Surfaces facing away from the sun skip the
lookup. Casters are culled per cascade (light-space overlap) and the main view is
frustum-culled per primitive. All of these are adjustable in the overlay's "Rendering" window,
which also has a cascade visualization toggle.

### Local light shadows (2026-12-10)

Point and spot lights with `casts_shadows` (scene key and `e:set_light_casts_shadows(b)`) get
shadow maps in one 2D-array `D16Unorm` texture of 24 square layers of 1024²: a spot light takes
one layer (perspective view down its cone), a point light six (cube faces widened by a guard
band so the filter never reads past a face). Planner: `LocalShadows.h` (pure C++, unit tested
in `tests/rendering/LocalShadowsTests.cpp`); renderer side: `RendererLocalShadows.cpp`; lookup:
`shaders/include/local_shadows.slang` (same 5x5 PCF with 9 taps as the cascades, normal offset
scaled by view depth).

- Budget: each frame the visible casting lights are ranked by importance (range over distance
  to the camera, a bonus for lights that already have a shadow so similar lights do not swap);
  the best ones that fit get a shadow, at most 8 lights. Gaining or losing a shadow crossfades.
- Caching: a view re-renders only when its key changes (light placement plus the key of each
  caster inside it; skinned and moving casters change every frame), at most 12 views per frame,
  most important first. Static lights over static geometry render once.
- Culling: each rendered view gets its own GPU-culled draw set (`gpu_cull.slang`, frustum
  planes plus the light's range sphere); every scene model casts, skinned meshes included.
  Terrain and grass receive local shadows (they do not cast them).
- Overlay ("Rendering"): on/off, lights budget, views per frame, cache on/off, and the counts
  in use. `ENGINE_LOCAL_SHADOWS=0` starts with them off.

### Other shadow casters (2026-12-10)

- Grass: blades cast into the cascades that start within `grass.shadow_distance` (scene key,
  default 20 m, 0 = none), from the grass bands that start inside it, with a vertex-only
  pipeline and raster depth bias but no slope bias (edge-on blades would vanish). Overlay
  slider "Grass shadow distance scale" scales it (0..3). Only grass tiles visible to the camera cast.
- Fluid: the particles are drawn into the cascades whose depth range overlaps the domain as
  discs (1.25 particle radii) pushed back one radius along the light, with Bayer-dithered
  coverage (opacity 0.5), so after PCF the water gives a light, translucent shadow; spray does
  not cast. Overlay checkbox, `ENGINE_FLUID_SHADOWS=0`.
- Terrain beyond the cascades: a compute pass (`generateSunShadow` in `terrain_normals.slang`)
  marches the heightfield toward the sun (up to 128 steps, growing step) into a 1024² `R32Float`
  visibility mask with a soft penumbra, re-run only when the sun moves more than 0.25 degrees.
  Terrain shading fades from the cascade result to `min(cascade, mask)` over the last quarter
  of the last cascade, so far ridges shadow each other at a low sun. Only the terrain's own
  shading reads it (not objects or vegetation). Overlay checkbox,
  `ENGINE_TERRAIN_FAR_SHADOWS=0`.

Measurements (M4 Pro, Metal, 1440p, Release, `--headless`, 1500 frames, median GPU busy):

| Feature | Example | Off | On |
|---|---|---|---|
| Local shadows (3 point lanterns, 1 spot) | animation `scenes/night.json` | 5.08 ms | 5.97 ms (local shadow pass 0.20, forward +0.60) |
| Grass shadows | vegetation | 7.15 ms | 7.34 ms (shadows 0.60 -> 0.73) |
| Fluid shadows | fluid | 5.75 ms | 6.22 ms (shadows 0.13 -> 0.38) |
| Terrain mask | terrain | 4.81-4.85 ms | 4.82-4.85 ms (forward +0.05; the march is rare) |

The other examples are within noise of the values before these changes (hello 2.39/2.47,
sponza 6.30/6.31, collector 6.12/6.13, effects 5.75/5.84, animation 5.99/5.99, ocean 5.29/5.33).

## Tone mapping and exposure

`tonemap.slang`: AgX (Troy Sobotka's, with Benjamin Wrensch's polynomial fit of the base
contrast curve) plus its optional "punchy" look (on by default). Chosen over ACES-fitted
because AgX desaturates very bright, saturated light toward white instead of skewing hues
(ACES turns bright blues purple and bright oranges yellow), which matters with a strong sun
and HDR skies. Exposure = automatic base from the environment (a white Lambertian surface lit
by sun + sky maps to 1) + an EV offset (`environment.exposure` in the scene, overlay slider) + the
automatic exposure's adaptation ("Automatic exposure"). The
"NaN check" overlay toggle paints NaN/Inf pixels magenta.

## Automatic exposure (Phase 10b)

`AutoExposure.h/.cpp`, `shaders/auto_exposure.slang`, `ExposureDesc.h` (plain data: the scene's
`environment.auto_exposure`, Lua's `exposure.*`). Probes (10a) made interiors as dark as they
are; a fixed exposure then fits either the courtyard or the galleries. The image's exposure is
now `calibration + environment.exposure + weather + script offset + adaptation`: the calibration
("Lights and exposure") and the scene's `exposure` (now its compensation) are unchanged, the
adaptation is measured on the GPU.

- **Metering** (one compute dispatch, the frame graph's last pass, after the tone mapper): a
  128-cell-wide grid over the resolved HDR image (TAA or upscaler output; the HDR target with
  anti-aliasing off), 4 bilinear taps per cell, luminance x the fixed exposure, into 128 log2
  bins from 2^-14 to 2^6 (6.4 bins per stop) with a Gaussian center weight (sigma 0.4 frame
  heights, corners 0.1): group-shared atomics, one global add per bin.
- **Adaptation** (the last thread group, by a global counter: no second pass): the weighted
  average log2 luminance between the 40th and 95th percentiles (deep shadows and the sky or
  lamps do not pull it), goal = clamp(log2(target) - average, min_ev, max_ev), and
  `current += (goal - current) x (1 - e^(-dt x speed))` with `speed_up` (opening, 1.5/s) or
  `speed_down` (closing, 3/s); frame times clamped to 0.25 s. It jumps to the goal on the first
  measured frame of a scene and when switched on. It writes a state buffer (GPU only) and a copy
  per frame in flight in a readback buffer; the CPU reads the copy of the frame `begin_frame`
  just waited for (overlay, Lua `exposure.adaptation()`, the debug log line "Exposure: ..."), so
  nothing waits.
- **Use**: the next frame's TAA (its exposure-weighted working space), the tone mapper (and the
  sharpening before it) and the upscaler's exposure texture multiply their fixed exposure by
  2^state (a flag in their parameters; off: unchanged). One frame of latency.
- **Defaults** (chosen on the examples): `min_ev` 0 (never darker than the calibration),
  `max_ev` 3, `target` 0.08. Metered at their start views: sunlit outdoor scenes 0.13 (effects),
  0.14 (terrain), 0.15 (vegetation), 0.34 (fluid), 0.60 (ocean), the hello bottle 0.39: all above
  the target, so they get no adaptation; Sponza 0.026, the animation example 0.021 and the
  collector 0.018 at `exposure` 1.5: +1.6, +1.9 and +2.1 EV. The hand-tuned +1 EV of 10a in
  those three is reverted (2.5 -> 1.5). Mean level of the start view (of 255) before -> after:
  collector (west gallery) 16.5 -> 36.0, animation 20.9 -> 38.0, Sponza 23.1 -> 33.8; outdoor
  examples and hello unchanged (mean difference 0.00-0.26).
- **Placement and cost** (Sponza, 1440p native TAA, M3 Pro): 0.067 ms. Measured on the way: the
  same dispatch between the bloom and the tone mapper cost ~0.2 ms (a compute encoder between
  render passes drains the pipeline); metering last frame's resolve at the start of the frame
  made each frame wait for the previous one's TAA (no overlap between frames, +2.5 ms of busy
  time); a 256-cell grid cost 0.12 ms at the end, a 64-cell one 0.035 ms.
- **Debug**: overlay "Rendering" window, "Camera": "Automatic exposure" (the adaptation and the
  metered average, a few frames late), min / max / target / speeds; `ENGINE_AUTO_EXPOSURE=0|1`.
- **Vulkan**: storage buffers and `buffer_barrier` (read by TAA and the tone mapper, written by the
  metering pass); the last-group pattern needs device-scope atomics (`InterlockedAdd` on storage
  buffers), which every Vulkan 1.1 device has.

## Textures and KTX2

PNG/JPEG decode to RGBA8 (sRGB or UNORM by usage) with CPU mip chains. KTX2 files with Basis
Universal payloads (UASTC or ETC1S, via `KHR_texture_basisu` in glTF) are transcoded at load
time by libktx to ASTC 4x4 on Apple GPUs, BC7 on desktop GPUs, else RGBA8
(`choose_transcode_target`), keeping the file's mip chain. Non-Basis KTX2 payloads are
rejected with a log message. Textures decode on up to 8 threads at load time.
`tools/fetch_test_assets.py --ktx` builds the KTX2 Sponza (UASTC, quality 2, Zstd 18, RDO on
everything except normal maps).

Sponza, material textures: PNG/JPEG 362.7 MB GPU -> KTX2/ASTC 90.7 MB (4.0x less); total GPU
allocation 498.8 -> 223.6 MB; process resident size 624 -> 373 MB. GPU frame time is unchanged
within noise; files on disk are larger (60 MB KTX2 vs 41 MB JPEG/PNG).

## Depth prepass

Every opaque and alpha-tested draw is rendered depth-only first (pbr.slang `vertexMain`; masked
materials add `fragmentDepthMasked`, which alpha-tests). The forward pass then loads that depth,
tests `Equal` and does not write. Two reasons: SSAO needs the depth before forward shading
(so it can be applied to ambient light only), and the forward pass shades each pixel exactly
once with no `discard`, so the GPU's hidden surface removal stays effective on Sponza's
foliage and chains. Measured on Sponza at native 1440p: forward 5.5 -> 3.0 ms for a 0.3 ms
prepass (paced, Low Power Mode). Prepass and forward use the same vertex function, vertex
layout and library, so their depths are bit-identical (Slang cannot emit Metal's
`[[invariant]]`); verified by an AO-off, AA-off frame that matches the Phase 3a image exactly
and by the NaN check, which with this change also clears the HDR target to infinity so any
pixel the forward pass misses shows magenta. Fallback if a GPU ever disagrees:
`GreaterEqual` with a tiny depth bias and `discard` back in masked forward shading.

## Motion vectors

Second color target of the forward pass (`RG16Float`, UV units, previous uv = uv + motion),
computed from the unjittered current and previous view-projection (`FrameData::
unjittered_view_proj`, `prev_unjittered_view_proj`), so jitter never appears as motion. The
sky uses directions (w = 0), so only camera rotation moves it. Object motion is camera-only
for now: vertices are static (baked node transforms); Phase 4 must pass each object's previous
transform to `vertexMain`. Debug view "Motion vectors" shows |motion| (20 px = full red/green).

## Ambient occlusion (GTAO)

Ground-truth ambient occlusion (Jimenez et al. 2016, structured like Intel's XeGTAO), chosen
over classic hemisphere-sample SSAO because it integrates the cosine-weighted visible arc
analytically per slice: it needs far fewer samples for a noise-free result, its output is the
quantity that multiplies irradiance (no arbitrary "intensity" needed: strength 1 is physically
based), and its distance falloff removes the dark halos of SSAO around foreground objects.
Three compute passes at half the internal resolution:

1. `ssao_depth`: linear view depth (top-left texel of each 2x2; a min/max checkerboard was
   tried and turned sloped floors into a zigzag that read as occlusion).
2. `ssao_gtao`: normal from depth (smaller-difference neighbour per axis), 2 slices x 6 steps
   per side, radius = 2% of the scene size (0.7 m in Sponza; overlay), capped at 64 AO texels
   on screen, falloff over the outer 60%. Slice rotation and step offset from a 4x4 Bayer
   pattern.
3. `ssao_blur`: 5x5 depth-aware tent blur whose weights give all 16 noise phases equal weight.

`pbr.slang` upsamples it bilaterally (four nearest AO texels, bilinear x depth similarity),
takes `min(material AO, SSAO)` (they mostly see the same occluders; Filament does the same),
applies Jimenez's multi-bounce fit with the albedo, and uses it for diffuse IBL and Lagarde's
specular occlusion only. Sun and punctual lights are never multiplied by AO. Overlay: toggle,
strength (exponent), radius; debug views "SSAO" and "Combined AO". Effect on Sponza's default
view: mean brightness -10% (enclosed courtyard lit mostly by the sky).

## Temporal anti-aliasing

`taa.slang`, a fullscreen pass at the internal resolution, history in two `RGBA16Float`
textures (ping-pong). All filtering is on exposure-scaled colors compressed by 1 / (1 + luma)
(Karis), in YCoCg:

- current color: 3x3 neighbourhood resampled at the pixel center with a Gaussian fit of
  Blackman-Harris around the jittered sample positions (removes the jitter wobble);
- motion of the nearest-depth texel in 3x3 (dilation, so edges carry the foreground motion);
- history by 5-tap Catmull-Rom (repeated bilinear resampling would blur over time);
- clip toward the mean, to the intersection of the min/max box and the variance box
  (gamma 1.25 sigma);
- current-frame weight 0.06 when still, up to 0.25 with motion (8 px) or when history was
  clipped far (disocclusion); anti-flicker halves it where the neighbourhood's luminance
  contrast is high, which is what sub-pixel geometry does between jitter positions;
- contrast-limited sharpening (0.2) in the output pass, clamped to the 5-tap range (no rings).

Measured with a static camera on chains, ivy and banner edges (frames 240 vs 241, 2560x1440):
mean change 0.07 of 255, 0.007% of pixels change by more than 8 (MetalFX: 0.25 / 0.003%).
While panning, no trails behind the chain, lamp, ivy or pillar edges.

**TAA upsampling (render scale below 1).** `RendererDesc::taa_render_scale` / overlay "Render
scale" in TAA mode / `ENGINE_TAA_SCALE` (0.5-1, default 1 = native). Below 1 every pass up to
TAA runs at the scaled internal resolution and TAA writes its history at the output resolution
(entry point `fragmentUpsample`; the native entry point `fragmentMain` keeps the plain TAA
arithmetic, so native output and cost are unchanged). Per output pixel: the input texel that
contains it and its 3x3 neighbourhood, the same Gaussian weights but on the distance from each
jittered sample to the output pixel center measured in output pixels, the history at output
resolution, and the current-frame weight multiplied by the weight of the nearest sample (an
output pixel far from every sample this frame keeps more history). The jitter cycle grows to
8 x ratio^2 (as for MetalFX), and material textures get a mip bias of log2(scale) (FrameData
`ssrParams.z`, `SampleBias` in `pbr.slang`, prepass included), so texture detail is rebuilt at
the output density.

## Temporal upscaling (MetalFX now, FSR later)

The RHI has one object for it: `rhi::UpscalerHandle` from `Device::create_upscaler(desc)`
(input/output sizes and formats, reversed depth; load or resize time only),
`Device::temporal_upscaler()` to ask which kind exists, and `CommandList::upscale(handle,
params)` outside passes with color, depth, motion, an optional 1x1 exposure texture, the
output, the jitter in input pixels (x right, y down), the motion scale to input pixels and a
reset flag. The renderer is identical for every backend.

- **Metal**: `MTLFXTemporalScaler`, created with `requiresSynchronousInitialization` (its
  final pipelines compile at load, ~1.8 s on Sponza's first run, instead of a slower interim
  upscaler running during the first frames). `jitterOffset` takes the projection's own shift
  in pixels: checked empirically, this sign gives the most stable static image (frame-to-frame
  difference half that of the negated jitter and lower than either mixed-sign combination).
  `motionVectorScale` = internal size (motion is in UV units). Exposure: a 1x1 R16F target
  written by a tiny pass from the tone mapper's exposure each frame.
- **Vulkan (planned)**: AMD FidelityFX Super Resolution (FSR 2/3 upscaler, FidelityFX SDK with
  its Vulkan backend). `create_upscaler` -> `ffxFsr*ContextCreate` (flags: depth inverted,
  infinite far plane, HDR input, motion vectors at render resolution; the context allocates
  its own history), `upscale` -> `ffxFsr*ContextDispatch` on the frame's `VkCommandBuffer` with
  the same inputs (`jitterOffset` in pixels, `motionVectorScale` = render size,
  `reset`, exposure texture, `renderSize`, `frameTimeDelta`, camera near/far/fov, which the
  params struct will need to grow by). The FidelityFX backend records its own barriers;
  textures must be in the documented states before and after. Destroy through the per-frame
  deletion queue. A `UpscalerKind::FidelityFXSuperResolution` value already exists.
- Timing: MetalFX's passes cannot carry counter samples, and a marker compute pass after it
  was not ordered after its work (it ran early; its time landed on the next pass), so the
  first pass that reads the output (bloom's first downsample) carries the resolve slot:
  "upscale" = MetalFX + that small pass. With bloom off, the output pass absorbs it.

When the upscaler is active it replaces TAA; TAA stays the native-resolution path and the
fallback for GPUs without an upscaler. Changing mode or render scale in the overlay recreates
the targets and the scaler (like a resize, outside steady state).

## Bloom

Jimenez 2014 (Call of Duty: Advanced Warfare): no threshold. A chain of up to 6 levels from
half the resolved resolution (`RGBA16Float`): 13-tap downsample (Karis average on the first
level against fireflies), then 3x3 tent upsample added onto the next larger level (additive
blending), so mip 0 holds the sum of all levels. The output pass divides by the level count
and mixes `lerp(color, bloom, intensity)`, which conserves energy; default intensity 0.04
(overlay). Bloom reads the resolved (anti-aliased) image, so it does not flicker on aliased
highlights. Level views use `create_texture_view`; Vulkan barriers on a view cover its mip only.
The chain was `RG11B10Float` until Phase 9b: with a low sun in a fogged sky (examples/ocean) the
halo of the sun, whose radiance is thousands of times the sky's, was quantized by that format's
5-6 bit mantissas into rings visible across the whole sky. `RGBA16Float` (10 bits) removes them;
cost on examples/effects (Release, headless 1440p native TAA): bloom 0.36 -> 0.39 ms, frame
8.93 -> 8.96 ms; 5 MB more transient memory.

## Shader hot reloading (debug builds)

`ShaderHotReload` polls `engine/rendering/shaders/*.slang` and `include/*.slang` every 250 ms
on a worker thread. A change is compiled one poll after the file's time stops moving (editors
write in steps); an include change recompiles every library. The worker runs `slangc` (the
build's own, path baked in by CMake for the Debug configuration only) to MSL (SPIR-V on
Vulkan), loads it with `Device::load_shader_library_file`, and creates new pipelines from the
same descriptions the renderer registered at load (`PipelineRegistry`). The render thread
swaps handles at the start of the next frame (`apply()`, a try-lock: never waits) and
destroys the old ones (frames in flight keep them alive). A compile or pipeline error is
logged with slangc's message and the old shaders stay. Release builds compile the watcher
out and load only the prebuilt `.metallib`. Load-time-only shaders (IBL) and the overlay's
`imgui.slang` are not watched. `ENGINE_SHADER_SOURCE_DIR` (environment) points the watcher at
a copy of the folder for tests.

RHI contract this needs: `load_shader_library*`, `create_*_pipeline` and destroying
libraries/pipelines are thread-safe (Metal: a mutex around those pools, never held while
compiling; `HandlePool` stores slots in a `std::deque` so pointers stay valid while another
thread inserts). Vulkan: the same mutex; `vkCreate*Pipelines` is thread-safe per device.

## Development overrides (environment variables)

Read once at startup by the renderer. `ENGINE_AA`, `ENGINE_RENDER_SCALE` and `ENGINE_VSYNC`
override main.json's `render.anti_aliasing`, `render.render_scale` and `render.vsync`:
`ENGINE_AA=off|taa|metalfx`, `ENGINE_RENDER_SCALE=0.34..1`, `ENGINE_BLOOM=0|1`,
`ENGINE_SSAO=0|1`, `ENGINE_DEBUG_VIEW=n`, `ENGINE_CAMERA_MOTION=1` (slow automatic orbit, to
judge ghosting), `ENGINE_VSYNC=0` (uncapped: see measurements), `ENGINE_SHADER_SOURCE_DIR`.
Phase 6a: `ENGINE_SSR=0|1`, `ENGINE_SSR_MAX_ROUGHNESS=x`, `ENGINE_FOG=0|1`,
`ENGINE_FOG_DENSITY=x`, `ENGINE_RG_ALIAS=0|1`, `ENGINE_PHYSICS_VIEW=1` (read by GameSession),
`ENGINE_FRAMES_IN_FLIGHT=1..3`, `ENGINE_WARMUP_FRAMES=n`.
2026-12-01: `ENGINE_PRESENT_RATE=auto|display|<Hz>`, `ENGINE_TAA_SCALE=0.5..1` (TAA upsampling).
Phase 9c: `ENGINE_VEGETATION=0|1` (model layers and impostors), `ENGINE_GRASS=0|1`,
`ENGINE_IMPOSTORS=0|1` (off: meshes all the way out); also the overlay's "Vegetation", "Grass" and
"Impostors" checkboxes; 2026-12-10: `ENGINE_VEGETATION_OCCLUSION=1` (vegetation tested against
the Hi-Z and drawn in the depth prepass phase 2; see "Vegetation", "Hi-Z occlusion"). Phase 9d: `ENGINE_FLUID_SIM=0`, `ENGINE_FLUID_DRAW=0` (see "Fluid").
Phase 10b: `ENGINE_AUTO_EXPOSURE=0|1` (automatic exposure; see "Automatic exposure"),
`ENGINE_LIGHTMAP_PREVIEW=1` (a bake also writes each page as `preview_<n>.png`; see "Baked lightmaps").
Phase 10a: `ENGINE_LIGHT_PROBES=0|1` (the volume), `ENGINE_REFLECTION_PROBES=0|1`,
`ENGINE_PROBE_SPHERES=0|1|2` (debug spheres by irradiance, distance or state),
`ENGINE_PROBE_BUDGET=x` (update budget scale, 0..4), `ENGINE_PROBE_RECAPTURE=1` (capture the
reflection probes continuously, for measurements); see "Light probes".
Vulkan backend: `ENGINE_BACKEND=metal|vulkan` (as `--backend`), `ENGINE_GPU_VALIDATION=1`
(validation layers), `ENGINE_VULKAN_RAY_TRACING=0|1` (ray queries; off by default on CPU
implementations); see "Vulkan backend".
2026-12-05: `ENGINE_FRAME_LOG=<file.csv>`: one row per rendered frame (up to 36000, in a list
reserved at init) written at shutdown: frame, interval, main-thread time outside `render()`,
`render()` time, recording time without waits, GPU time and the pass groups (26; 31 since 2026-12-15; 33 with "water sim" and "water", 2026-12-16) of the most recent
completed frame (about frames-in-flight earlier), instances, batches, models, upload in progress,
commit this frame, and (2026-12-10) `present_hz` (the present rate chosen for the frame, 0 headless)
and `onscreen_ms` (time between this frame and the previous one actually appearing on screen, from
Metal's `presentedTime` through `Device::presented_seconds()`; -1 when not shown, headless, or on
Vulkan, which does not report it). Used for the destruction hitch measurements ("Destruction",
"Hitch around the detonation").
2026-12-10: `ENGINE_LOCAL_SHADOWS=0`, `ENGINE_FLUID_SHADOWS=0`, `ENGINE_TERRAIN_FAR_SHADOWS=0`
(see "Local light shadows" and "Other shadow casters").
2026-12-15: `ENGINE_VIRTUAL_GEOMETRY=0|1`, `ENGINE_VGEO_PIXEL_ERROR=x` (see "Virtual geometry"),
`ENGINE_VGEO_VISIBILITY=0|1`, `ENGINE_VGEO_SOFTWARE=0|1`, `ENGINE_VGEO_SOFTWARE_PIXELS=1..128`
(see "Visibility buffer"), `ENGINE_RENDER_QUALITY=low|medium|high`, `ENGINE_SHADOW_RESOLUTION=512..4096`
(see "Render quality").

## Reference measurements (Phase 3a)

MacBook Pro M3 Pro, Low Power Mode (60 Hz), 2560x1440 output and internal resolution, Release
build, steady state (after the first two seconds). GPU per pass from the engine's pass timers;
frame intervals from a Tracy capture (`tracy-capture` + `tracy-csvexport`).

| Scene | GPU avg / worst | shadows | forward | output | Frame interval mean / p99 / max | CPU record |
|---|---|---|---|---|---|---|
| Sponza (KTX2) | 8.6-9.3 / 9.6 ms | 2.5-2.9 ms | 5.3-5.8 ms | 0.6 ms | 16.67 / 17.73 / 18.67 ms | 0.27 ms |
| WaterBottle | 2.5 / 2.7 ms | 0.8-0.9 ms | 0.9 ms | 0.7 ms | 16.67 / 18.18 / 19.20 ms | - |

Optimizations measured on Sponza (GPU ms, debug build): 10.1-10.5 before -> 8.4-9.0 after
skipping shadow lookups on surfaces facing away from the sun, trilinear instead of 8x
anisotropic filtering for metallic-roughness/occlusion/emissive, and D16 shadow maps.
Anisotropic filtering on all five maps cost ~1.2 ms; shadow PCF ~2.2 ms; shadow map rendering
~1.7 ms (Sponza's 103 large primitives defeat per-cascade culling: every cascade draws nearly
the whole scene). No missed vsync in steady state; GPU time depends on Low Power Mode clocks.

## Reference measurements (Phase 3b)

MacBook Pro M3 Pro on AC power, Low Power Mode **off** (it was on for 3a), display at 120 Hz,
Release build. Frame intervals from a 10 s Tracy capture after load (`tracy-capture` +
`tracy-csvexport -u -p`, "GPU frame ms" plot timestamps). Paced GPU times are distorted by the
GPU's clock governor, which lowers clocks until the frame just fits the vsync interval (adding
a pass can make the others faster), so cost comparisons use **uncapped** runs
(`ENGINE_VSYNC=0`, GPU saturated, median of per-second averages). Memory: GPU allocation at
load (`currentAllocatedSize`) and the process's physical footprint (`footprint`; RSS excludes
GPU memory on unified memory).

| Scene, mode | Output / internal | GPU uncapped | GPU paced | Interval mean / p99 / max | > 16.6 ms | GPU mem / footprint |
|---|---|---|---|---|---|---|
| Sponza, TAA | 2560x1440 / 2560x1440 | 5.78 ms | 5.96 ms | 8.33 / 8.75 / 13.1 ms | 0 | 308 / 849 MB |
| Sponza, MetalFX 0.67 | 2560x1440 / 1715x965 | 6.62 ms | 7.22-7.39 ms | 8.36-8.41 / 10.0-11.3 / 31-41 ms | 3-4 | 383 / 961-998 MB |
| WaterBottle, TAA | 2560x1440 / 2560x1440 | 4.49 ms | 6.09 ms | 8.33 / 8.73 / 10.1 ms | 0 | 267 / 701 MB |
| WaterBottle, MetalFX 0.67 | 2560x1440 / 1715x965 | unstable (5-25) | 5.96 ms | 8.34 / 9.91 / 15.3 ms | 0 | 342 / 781 MB |
| Sponza full window, TAA | 3024x1704 / 3024x1704 | 8.41 ms | 6.49 ms | 8.39 / 12.2 / 49 ms | 2 | 362 / 934 MB |
| Sponza full window, MetalFX 0.733 | 3024x1704 / 2217x1249 | 12.82 ms | 12.82 ms | 9.85 / 17.3 / 17.5 ms | 159 (120 Hz misses) | 485 / 1080 MB |

Uncapped per pass, Sponza 1440p: TAA path shadows 1.19, prepass 0.18, SSAO 0.85, forward
1.66, TAA 1.13, bloom 0.38, output 0.37 ms; MetalFX path shadows 0.96, prepass 0.11, SSAO
0.22, forward 0.79, upscale 3.96, bloom 0.18, output 0.39 ms. MetalFX costs a nearly fixed
~4-5 ms at 1440p output (5.0 ms even for the 4.5k-triangle bottle) and ~6 ms at 3024x1704; in
MetalFX runs the next frame's shadow passes also look slower, which suggests its work
overlaps them, so total GPU time is the reliable figure. Conclusion for this machine and
these scenes: native TAA is cheaper than MetalFX at both 1440p and full display size, and
holds 120 Hz where MetalFX does not. Both stay well inside the 60 Hz target (16.6 ms). MetalFX
remains the default as requested for Phase 3; it pays off only when shading cost per pixel
is much higher than in Sponza today (later phases), so the default should be revisited with
measurements then. Load: MetalFX's synchronous initialization adds ~0.4-1.8 s.

Isolated effects (Sponza, AA off, paced): bloom +0.1 brightness levels (subtle at 0.04);
SSAO -10% mean brightness; prepass + Equal forward pass gives the same image as 3a without
AO. Static-camera shimmer (frames 240 vs 241, chains view): TAA mean 0.07/255, 0.007% of
pixels > 8 levels; MetalFX 0.25/255, 0.003%.

Caveat: part of this session ran with the screen locked (no compositing, no vsync, 1 s
drawable timeouts); those runs were discarded. Several remaining runs show isolated 25-100 ms
and 1 s stalls while the machine was in use; the table uses clean captures and gives ranges
where repeats differed.

## Reference measurements (Phase 4)

Same machine and settings as Phase 3b (Low Power Mode off, 120 Hz display, Release, 1440p
output and internal, TAA, vsync), 10 s Tracy capture after load (`measure2.sh` in the session
scratch directory). Interval = time between "GPU frame ms" plot points.

| Scene | GPU median | Interval mean / p99 / max | > 16.6 ms | CPU "Record scene" mean / max | Culling + draw lists mean / max | footprint |
|---|---|---|---|---|---|---|
| Sponza, before (42e3df6) | 5.94 ms | 8.33 / 9.42 / 9.87 ms | 0 | 0.61 / 1.31 ms | - | 871 MB |
| Sponza, after | 5.91 ms | 8.35 / 9.46 / 15.4 ms | 0 | 0.72 / 1.41 ms | 0.025 / 0.056 ms | 877 MB |
| Stress: Sponza + 50 WaterBottles (x3 scale) floating and spinning, scripted camera dolly, one bottle destroyed and respawned every 0.2 s | 5.95 ms | 8.33 / 10.09 / 10.78 ms | 0 | 0.82 / 1.50 ms | 0.048 / 0.151 ms | 1085 MB |

Per pass, stress scene: shadows 1.49, depth 0.23, SSAO 0.66, forward 1.59, TAA 1.18, bloom
0.39, output 0.38 ms; 116 main-view draws, 505 shadow draws, ~426k triangles drawn. The 50
bottles cost ~0.4 ms of shadow and ~0.05 ms of depth time; the GPU total is unchanged because
the clock governor raises clocks (see "Reading the numbers"). No instance-ring or draw-list
growth was logged. CPU per frame stays far below the 8.3 ms interval, so GPU instancing is not
needed at this scale.

## Asynchronous scene upload (Phase 5)

A scene switch, a scene hot reload or an asset hot reload never blocks a frame on the GPU
upload. Interface (`Renderer.h`, wired in `core/Application.cpp` and `runtime/GameSession.h`):

1. `GameSession::apply_pending()` returns true once a requested scene's assets have loaded
   (CPU side, job system). With `GameSessionDesc::swap_after_upload` (set by the
   Application) the scene is *not* swapped yet: `render_assets()` describes the pending
   scene, and `render_assets_serial()` identifies the request.
2. The Application calls `Renderer::begin_scene_upload(assets)` and then, every frame,
   `update_scene_upload()`; the old scene keeps running and rendering.
3. When `update_scene_upload()` returns true (every copy and dispatch has finished on the
   GPU), the Application checks the serial is still current, calls
   `commit_scene_upload()` (the renderer swaps models and environment) and
   `GameSession::render_assets_uploaded()` (the session swaps the scene: old scripts get
   on_destroy, new ones start). Both happen in the same frame, before update and render.
   A newer request before the commit replaces the upload; assets both requests use carry
   over. A stale completion (the request was dropped) is ignored.

What `update_scene_upload()` does each frame, within budgets (constants in `Renderer.cpp`):

- Creates the next GPU resources of new models (buffers first, then one texture at a time;
  `newBuffer`/`newTexture` cost 0.03-0.16 ms each on the M3 Pro, so creation stays on the
  main thread: a worker would need a mutex on every texture/buffer lookup during recording
  and would gain nothing) and enqueues their copies on the `UploadQueue`.
- Copies data into the 64 MB staging ring (Upload memory, persistent, ~16 GB/s memcpy) in
  1 MB chunks, up to 2 ms of main-thread time and 24 MB per frame, and records the GPU copies
  (textures in bands of rows, so any size fits) into the background command list.
- Records the IBL precomputation's next dispatches (sized by the GPU headroom).
- Submits the background command list (one per frame). Staging space is reused when the
  GPU has finished the submission that read it (`StagingRing`, freed by ticket).

Nothing is allocated per frame by the queue (the task list grows at `begin_scene_upload`);
no pipeline is created. `commit_scene_upload()` releases what the new scene no longer uses
without waiting (the RHI keeps resources alive while frames in flight use them), and there
is no warm-up frame and no `wait_idle()` on the switch (both used to cost 3-15 ms each).
A request whose models and environment are all held already (collector -> win, a scene hot
reload) commits in the same frame. The blocking `load_scene_assets()` (begin, upload
without budgets, commit, then the warm-up frame) remains for renderer init and the
Application's start-up phase, while the window is still hidden.

Warm-up: none on switches. The first frame that draws newly uploaded models showed no
extra frame time (swap-frame intervals equal the vsync period, below), so first use of
textures costs nothing measurable here; pipelines and render targets are not new on a switch.

Memory: the staging ring adds 64 MB of Upload memory (GPU memory at load 416 MB instead of
366 MB on Sponza; the ring's pages are touched once).

**Vulkan mapping.**

| Here | Vulkan |
|---|---|
| Background queue | A second `VkQueue` of the graphics family (copies, `vkCmdBlitImage` for mips and compute are all needed; the same family needs no queue-family ownership transfers). A device with a single queue submits background work to the main queue (still non-blocking). A dedicated transfer-only queue could take the copies alone; it would then need release/acquire ownership barriers for every uploaded resource. |
| Tickets, `background_complete`, `wait_background` | One timeline semaphore signalled with the ticket by each background submit; `vkGetSemaphoreCounterValue` polls, `vkWaitSemaphores` waits. A command pool (or a reset command buffer) per in-flight ticket slot (16). |
| Visibility of uploaded data to frames | The CPU sees the ticket complete before a frame uses the resources; for a formal memory dependency the frame's `vkQueueSubmit2` also waits on the background timeline semaphore at the last completed value (already signalled, so it never stalls). |
| Staging ring | One `HOST_VISIBLE \| HOST_COHERENT` buffer, persistently mapped, usage `TRANSFER_SRC \| UNIFORM_BUFFER`; offsets 256-aligned (covers `optimalBufferCopyOffsetAlignment` and the uniform offset alignment). |
| `copy_buffer`, `copy_buffer_to_texture` | `vkCmdCopyBuffer`, `vkCmdCopyBufferToImage` (`bufferRowLength` from the row pitch, `imageOffset.y` = first row). |
| Texture states | `barrier(Undefined -> CopyDst)` before the first band and `CopyDst -> ShaderRead` after the last become image layout transitions on the background queue. |
| Destroying a resource background work still uses (a superseded upload) | The deletion queue keys each object on the frame *and* the background ticket that last used it. |

**Measurements.** See "Reference measurements (Phase 5: asynchronous scene upload)".

## Reference measurements (Phase 5: asynchronous scene upload)

MacBook Pro M3 Pro **on battery, Low Power Mode on (display at 60 Hz)**, Release, 1280x720
window points (2560x1440 output), TAA, vsync. Another agent's low-priority build ran at the
same time (load average 3-5). Lua-driven switches hello -> sponza -> collector -> hello,
three cycles (`rs_switch` in the session scratch directory). Frame intervals from Tracy
("GPU frame ms" plot timestamps) and from the dt that scripts see; "upload" = from
`begin_scene_upload` to the commit.

| Switch | Before (HEAD b26bef4): swap frame | After: worst interval, request to 3 frames after the swap | After: upload | After: request -> swap |
|---|---|---|---|---|
| hello -> sponza (new model, 69 textures, new 2k environment) | 116.5 ms | 19.5-21.0 ms | 118.5 MB, 57 frames, 934 ms | 1.23-1.34 s |
| sponza -> collector (bottle model, same environment) | 65.8 ms | 18.7-20.5 ms (one 48.5 ms `nextDrawable` wait, see below) | 85.5 MB, 5-7 frames, 67-117 ms | 219-286 ms |
| collector -> hello (environment 1k) | 49.8 ms | 19.2-21.3 ms (one 30 ms) | 4 MB + IBL, 14-18 frames, 217-284 ms | 269-351 ms |
| collector main -> win (autoplay; no new asset) | 17-28 ms (engine-systems) | 17.2 ms (worst frame of that second) | nothing: committed on the request frame | 8 ms |
| scene hot reload (no new asset) | 17-28 ms (engine-systems) | 18.4 ms (worst frame of that second) | nothing: committed on the request frame | 1 ms |
| asset hot reload (WaterBottle.glb) | (synchronous) | 17.7 ms | 85.5 MB, 5-7 frames, 67-100 ms | - |

Main-thread time of `update_scene_upload()`: worst 2.0-3.4 ms per frame (budget 2 ms, checked
per 1 MB chunk). Texture creation 0.03-0.16 ms each. Copy throughput into the staging ring
~16 GB/s. Memory (`footprint`) over three cycles: Sponza 1060-1080 MB, collector 1150-1190
MB, hello 1020-1110 MB, no growth from cycle to cycle (HEAD showed the same retention when
returning to hello: 712 -> 979 MB). GPU memory +50 MB for the staging ring.

Missed vsyncs: every interval above 25 ms in these runs is a wait in `nextDrawable` (the
display had no free drawable), at the same rate inside upload windows as outside them
(0.37% of 538 frames vs 0.43% of 3240, two Tracy runs), including plain gameplay frames
of 33-83 ms with no load in progress. In Low Power Mode the GPU clock governor keeps the
collector at a median GPU frame of 13.3 ms (p99 16.1, 1% of frames above 16.6 ms), so
occasional misses are expected there; they are not caused by the upload. Not measured: AC
power at 120 Hz (the machine was on battery); the IBL band size adapts to the GPU headroom
for that case (README "Image-based lighting").

## Terrain (Phase 9a)

Files: `TerrainRenderer.h/.cpp`; `shaders/terrain.slang` (prepass + forward), `terrain_shadow.slang`,
`terrain_cull.slang`, `terrain_generate.slang`, `terrain_normals.slang`, `terrain_textures.slang`,
`include/terrain_common.slang`, `include/terrain_noise.slang`. The CPU side (parameters, the
height function, the heightfield, LOD node bounds) is `engine/simulation/Terrain*.h`; the scene
component, physics and Lua sides are in `docs/scene-format.md` ("terrain"),
`engine/physics/README.md` and `engine/scripting/README.md`.

**Data flow.** The session builds the CPU heights on the job system while the scene loads
(`runtime/SceneTerrain.h`; a 4097^2 terrain: 0.7 s in Release, about 1.0-1.4 s in Debug, the noise file is
compiled with `-O2` in every build type) and cooks the Jolt height field from them (0.35 s).
The renderer receives `SceneRenderAssets::terrain` (`RenderTerrain`: description, origin, heights
version, the shared CPU heights) and keeps its GPU data while the version is unchanged, so a
scene hot reload that only changes the material or LOD settings costs nothing.

**GPU heights at upload.** Procedural terrains: `terrain_generate.slang` evaluates the same
height function as the CPU (`include/terrain_noise.slang`, a line-for-line mirror of
`simulation/TerrainNoise.cpp`: integer lattice hash, so both pick identical gradients). The
Catch2 test `tests/simulation/TerrainGpuTests.cpp` runs the real compute shaders headless and
compares: max height difference 0.44 mm (mean 0.03 mm) over 350 m, normals within 0.007
(8-bit quantization). Heightmap files: the CPU heights are copied through the staging ring.
Then `terrain_normals.slang` writes the RGBA8 normal map (central differences, the same formula
as `TerrainHeightfield::sample_normal`, which Lua's `terrain.normal` uses) with a large-scale
occlusion term in alpha (the horizon in 8 directions at 2-64 texels: valleys and the foot of
cliffs get less sky light; SSAO only covers about a metre), and its mips are generated. All of
it runs on the background queue in bands of rows sized by the frame's GPU headroom (like the
IBL), so a scene switch to a new terrain does not hitch; at start-up it runs at once (56 ms for
4097^2). Textures: heights R32F (67 MB at 4097^2) and normals RGBA8 with mips (89 MB): 149 MB.

**Continuous LOD (CDLOD, Strugar 2009).** Every frame the CPU selects a quadtree of nodes
(`select_nodes`, no allocation, a few microseconds): a node of S metres splits while its
distance to the camera is below `lod_distance` x S (default 2). Every selected node is drawn as
the same 64 x 64 cell grid (no vertex buffer: the vertex index is the grid position; one 16-bit
index buffer), so a node at level L has cells of 2^L heightmap texels. In the last 30% before the
parent's split distance each vertex morphs toward the next coarser grid (odd vertices slide onto
their lower even neighbour, so a fully morphed node *is* the coarser grid). The distance metric is
the horizontal distance combined with the camera's height above the terrain's whole height range
(not the plain 3D distance to each node's box): it is continuous across nodes, which bounds the
level difference of neighbours to one and makes the finer node fully morphed where they meet, so
there are no cracks; and the morph is continuous in the camera position, so a split never pops.
The cells are split along the diagonal (i, j)-(i+1, j+1), the same as Jolt's height field, so at
the finest level the rendered ground is the physics ground. Heights are fetched with manual
bilinear filtering (4 loads; exact at texels; no dependence on R32F filtering support). Motion
vectors use last frame's morph (the previous camera), so morphing vertices reproject in TAA.
4 km terrain, camera on the ground: 244 nodes selected (2.0M triangles), about 70 in the view.

**GPU culling.** `terrain_cull.slang`, one thread per selected node, before the shadow passes:
frustum test for the main view (set 0: depth prepass and forward) and the same light-space test
as the scene's culling for each cascade rendered this frame (sets 1-4). Each set is one indexed
indirect draw (`DrawIndexedIndirectArgs` in an Upload ring; visible node lists in another).
Graph pass "Terrain culling", timing group "terrain cull" (0.01-0.02 ms).

**Passes.** The terrain is drawn in the depth prepass (phase 1, so it occludes models in the
Hi-Z occlusion culling), the forward pass (depth Equal, same vertex function and library as the
prepass: bit-identical depth) and each shadow cascade (`terrain_shadow.slang`); everything
screen-space (SSAO, contact shadows, Hi-Z, fog) follows from the depth. It writes no SSR inputs
(reflection weight 0: rough ground; the IBL reflection stays).

**Material** (`terrain.slang`). Four layers generated by compute at renderer init
(`terrain_textures.slang`, 33 ms GPU once; two RGBA8 arrays of 5 x 1024^2 with mips, 28 MB):
grass, dirt with pebbles, rock with strata and cracks, wind-blown snow, all tileable, plus a
landscape noise layer. Per pixel: the macro normal and large-scale occlusion from the normal map;
weights from slope (rock, also on gentler ground higher up), height (a noisy snow line), noise
patches and hollows (dirt), the rest grass; the two strongest layers are blended by their height
channels (rocks poke through grass); each layer is sampled at two scales blended between 22 and
50 m (no visible repeat far away); rock on steep slopes is tri-planar (no stretching on cliffs);
the noise layer (600 m repeat) varies brightness and dries the grass on crests and higher up.
Lighting is the PBR forward lighting (`include/pbr_lighting.slang`): cascaded sun shadows,
contact shadows (fading out between 6 and 12 m on the terrain: further away the depth buffer's
slope at grazing angles and the folds of coarser LOD triangles read as occlusion), punctual
lights, IBL with SSAO and the terrain occlusion, volumetric fog / aerial perspective. Shadow
lookups move off the surface by 0.15 m + 0.5% of the view distance (coarser triangles further
away). Debug views: 1 base color, 2 normals, 4 occlusion, 5 shadow, 10 LOD level.

**Island and beach (Phase 9b).** `shape.island` sinks the ground toward the edges with a radial,
warped falloff (`TerrainNoise.cpp` step 6, mirrored in `terrain_noise.slang`; the GPU test checks it
with `island` 0.5), the inside lifted to at least 20% of the height so a sea plane floods only the
coast. `material.beach_height` (in `material1.w`) forces the dirt layer below a wobbly line, also
under the water (sand and pebbles with a sandy `dirt_tint`).

**Not done.** The terrain does not move with its entity after load; textures are procedural only
(no photo-texture layers yet); the terrain's edge is a rim (`border`) or a cut; no sediment or
wetness texture for the material after erosion (at load or while playing, "Run-time erosion"). Vulkan: no
new RHI calls; the same buffer barriers are recorded.

### Terrain erosion

Files: `simulation/TerrainErosion.h/.cpp` (CPU, job system), `TerrainDesc.h` (`TerrainErosion`);
the scene keys are `terrain.hydraulic` and `terrain.thermal` (`docs/scene-format.md`).
`build_heightfield` runs it after the heights are generated or loaded, before the physics cook,
so physics, Lua, the scatter and the drawn ground all see the eroded heights. An eroded terrain's
GPU heights are uploaded from the CPU copy (the GPU generator would give the uneroded ones).

- **Hydraulic** (droplets, after Beyer 2015): a droplet starts at a hashed position, follows the
  gradient with inertia, takes sediment while it speeds downhill (up to a capacity that grows with
  speed, water and slope), drops it where it slows or climbs, and evaporates. It erodes with a
  brush of `radius` cells and deposits bilinearly. Heights are in cell units inside, so the knobs
  do not depend on the grid spacing. `droplets` is per square kilometre.
- **Thermal**: Jacobi passes on the 4-neighbourhood: a sample sheds `rate` of its excess above the
  `talus` slope to its lower neighbours (rows in parallel, double-buffered).
- **Deterministic on any number of workers.** The grid is cut into tiles of 2 (steps + radius + 2)
  cells processed in four checkerboard phases: a droplet moves at most one cell per step, so two
  tiles of the same phase never touch the same sample. Each tile runs its droplets in order, in
  place (the sequential algorithm), the tiles of a phase run on any worker, and droplet counts and
  start positions are hashed from (seed, tile, index). `tests/simulation/TerrainErosionTests.cpp`
  checks bit-identical heights with no job system, 2 and 7 workers and across runs (another seed
  gives other heights), that erosion carves and deposits with the mass roughly kept, and that an
  eroded terrain's GPU heights are uploaded.

examples/terrain (4097^2 samples, 40 000 droplets/km^2 = 670 429 droplets, 24 thermal passes),
Release, M4 Pro: 374 ms of erosion while the scene loads (heights 354 -> 762 ms; the scene is
active 1.42 s after the request instead of 0.79 s); up to 5.8 m lowered, 3.6 m raised, mean change
6.6 cm. The Jolt cook grows from 383 to 595 ms (rougher heights compress less).

### Run-time erosion

Lua `terrain.erode(x, z, radius [, options [, id]])` (`engine/scripting/README.md`, "Terrain")
erodes a disc of a running terrain. Files: `runtime/TerrainErosionRunner.h/.cpp` (requests,
batches, the job), `simulation/TerrainErosion.h` (`erode_disc`), `TerrainHeightfield.h`
(`refresh_bounds`), `GameSession::update_terrain_erosion` (publish), `physics/PhysicsWorld`
(`set_heightfield_heights`), `TerrainRenderer::apply_live` and `shaders/terrain_patch.slang`.

- **Batches.** A request runs as batches of up to 8192 droplets, then batches of up to 8 thermal
  passes, one batch in flight at a time on the job system (background priority); up to 64
  requests wait in order. A batch copies the terrain's current height field (the published one
  stays untouched for Lua, physics and the renderer), erodes the square around the disc with the
  load-time algorithm (`erode_disc`: the same tiled checkerboard, so deterministic on any number
  of workers, its seed hashed from the request's seed and the batch index), blends the result
  into the copy (weight 1 inside 70% of the radius, smoothstep to 0 at the radius: no step at the
  edge) and recomputes the LOD bounds of the nodes it touched and every coarser level.
- **Publish** (main thread, the frame the batch finishes, after the scripts and physics): the
  terrain's heights are swapped for the copy (`SceneTerrain::replace_heights`, new version), so
  `terrain.height` / `terrain.normal` see them at once; the physics height field gets the square's
  samples (`HeightFieldShape::SetHeights`, padded to Jolt's 4-sample blocks; holes kept) and bodies
  above it wake up; `RenderWorld::terrain_live` carries the new heights and an edit (previous
  version, version, rectangle; a ring of 16).
- **GPU** (`TerrainRenderer::apply_live`, then the "Terrain culling" pass): the union of the
  rectangles since the version the GPU has (the whole terrain if more than 16 edits were missed)
  is uploaded through a 1 MB-per-frame ring and copied into the height texture by `patchHeights`
  (rows in bands over several frames when larger than 1 MB), then the normal map is regenerated
  around it (`generateNormals` over the rectangle plus the filter's reach, band `z`/`w` = columns)
  and its mips rebuilt. The next frame the sun shadow mask (terrain shadows beyond the cascades,
  1024^2) is marched again only where the edit can change it: a window over the edited rectangle
  swept away from the sun by the farthest distance at which the ground can still shade a ray
  (height range / (sun rise - penumbra / 2)), and inside it only the texels whose ray passes over
  the edit (a slab test); the rest keep their values, which a full march would give unchanged
  (headless screenshots with a full march after each patch differ by 0.05-0.07 levels on average,
  the TAA noise between runs). A full march costs about 6.5 ms on the M4 Pro and ran after every
  batch in the first version (GPU frame up to 18 ms while eroding). No allocation, no pipeline change.
- **Tests**: `tests/simulation/TerrainErosionTests.cpp` ("run-time erosion of a disc": identical
  heights with no jobs and 2 / 7 workers, changes only inside the disc's square, bounds
  refreshed), `tests/runtime/TerrainSessionTests.cpp` ("run-time erosion": `terrain.erode` from
  Lua changes Lua heights, physics raycasts and the render world's edits, bit-identical heights
  without a job system and with 4 workers).

Measured (2026-12-10, M4 Pro, Release, headless 2560x1440 TAA, `ENGINE_HEADLESS_HZ=120`;
examples/terrain's 4097^2 terrain at 1 m, a fixed camera 90 m from the disc; three
`terrain.erode(x, z, 40, { droplets = 60000, strength = 2 })` calls at frame 20; Debug log
"Terrain erosion: ... published"): 24 batches (8 per request, 81 x 81-sample squares), 12.7-13
ms each on one worker for 8192 droplets (21 ms for the first; an estimated 2 ms of it, from the shorter last batches, is copying the
4097^2 height field), all published 0.36 s after the first (one batch per 1-2 frames at 120 Hz,
before frame 100); publishing 0.15-0.25 ms on the
main thread (physics `SetHeights`, Lua, render world). GPU frame while eroding: Metal median 5.12
ms (p90 5.48, worst 8.4) against 5.14 ms (p90 6.02, worst 6.6) for the same view without erosion;
Vulkan 5.65 (p90 6.31, worst 6.9) against 5.36 ms (p90 6.14, worst 6.6). Main thread outside
`render()` +0.3-0.4 ms median while batches publish. The same requests give the same heights on
both backends and every run (`terrain.height` at the centre 285.288 m after, from 289.9 m).

Not done: the scattered vegetation and trunk colliders keep their height (a tree on an eroded
slope floats or sinks: place them again or keep erosion away from them); the ocean's shore
depth, the fluid's ground and the ray-traced terrain copy are not updated; the normal map's whole
mip chain is regenerated per patch; no sediment or wetness texture.

### Terrain holes

Cave and tunnel entrances: `terrain.holes` (circles and rotated boxes, metres relative to the
entity) and/or `terrain.hole_mask` (a grayscale PNG over the whole terrain, black = hole, north =
-z at the top). Both mark grid samples (`TerrainHeightfield::hole_at`); a triangle with a hole
sample at a corner is removed, so the edge follows the grid (1 m in the example).
- **Drawing.** An R8 coverage texture with a mip per LOD level (t19 in `terrain_common.slang`; a
  1 x 1 "no holes" texture otherwise). A vertex whose texel is mostly hole at its node's level gets
  a NaN position, which discards its triangles; the same function runs in the prepass, the forward
  pass and the shadow passes, so depth, shading and shadows agree. Coarse nodes far away use the
  mip, so a hole smaller than a node cell disappears with distance instead of flickering.
- **Physics.** The Jolt height field gets `cNoCollisionValue` on hole samples
  (`JoltCommon.cpp`): bodies and characters fall through.
- **Lua.** `terrain.height` returns nil on a hole (or the ground of another terrain below it);
  `terrain.hole(x, z)` says whether a point is on one.
- **Vegetation.** The scatter skips hole samples and the grass shader draws no blades on them.
Tests: `tests/simulation/TerrainErosionTests.cpp` ("terrain holes": the mask from shapes, the
triangle rule, the physics data; height fields of any power-of-two size cook with holes) and
`tests/runtime/TerrainSessionTests.cpp` ("several terrains": queries and physics on and around a
hole).

### Several terrains

Up to `terrain::kMaxTerrains` (4) `terrain` entities per scene, in file order. Each has its own
build (heights, erosion, holes, physics height field body) in `runtime/SceneTerrain.h`; the first
is the main terrain (grass, ocean shore waves, fluid ground). The renderer
keeps one `TerrainRenderer` per terrain: the others are created with `init_secondary` and share
the main one's pipelines, grid, material layers and samplers, owning only their heights, holes and
per-frame rings; each is culled, drawn in the prepass (phase 1, so it occludes models in Hi-Z),
the forward pass and the shadow cascades. Vegetation layers scatter on every terrain with the same
rules (one instance list per layer). Lua queries look at every terrain: `terrain.height` is the
highest ground without a hole at the point, `terrain.at(x, z)` names the terrain it came from, and
an optional last argument (the entity id) asks one terrain. Typical use: a small second terrain
under a hole of the main one (the sinkhole floor in examples/terrain). A second 257^2 terrain costs
3 ms to build and 4 ms to cook. Test: `tests/runtime/TerrainSessionTests.cpp` ("several terrains":
Lua queries, holes and physics agree).

### Fixes to existing features found while building it

- **BRDF LUT of the procedural sky IBL.** `Environment::begin_procedural` set the LUT handle and
  then cleared it with `shutdown()` on its first capture, so every PBR surface of a scene with
  `"sky": "atmosphere"` sampled an unbound LUT: no specular IBL and a specular energy
  compensation of about 41x (bright, washed-out, beige-white surfaces). Fixed; atmosphere scenes
  now look as the hdri ones do.
- **Contact shadows beyond 60 m** are skipped (faded from 40 m): they are below a pixel there,
  and open terrain fills the screen with distant ground (Sponza is unaffected: under 40 m).
- The test triangle of an empty scene is not drawn when the scene has a terrain; SSR and contact
  shadows are on for a terrain without models.

### Measurements (2026-12-01)

M3 Pro, Release, headless 2560x1440 native TAA, examples/terrain (4 km, 4097^2 samples, the Fox
running in autoplay), 700-800 frames, "GPU busy" per second (the cost per frame without the
overlap of frames). The machine was loaded (load average 6-12: a VM, WindowServer and another
GPU application), so the ranges are wide.

| Scene | GPU busy per frame |
|---|---|
| Same scene without the terrain (sky, Fox) | 6.1-6.9 ms (7.6-7.9 ms in an earlier run) |
| With the terrain, first version | 17.0-18.1 ms |
| With the terrain, final | 11.5-13.0 ms |
| With the terrain, `lod_distance` 1.5 | 11.0-12.5 ms |

Per pass with one frame in flight (no overlap, so each pass time is real, but the GPU clock is
lower and every number about 1.5x higher than at full rate), without / with the terrain: shadows
0.21 / 0.41, depth 0.04 / 0.26, forward 0.27 / 2.53, culling 0.15 / 0.24, terrain cull - / 0.016,
SSAO 0.43 / 1.11, contact 0.20 / 0.83 ms. The terrain's own passes (shadows, prepass, forward,
culling) cost about 2.8 ms at that clock, about 1.7-1.9 ms at full clock; SSAO and contact shadows
cost about 1.3 ms more because the screen is ground instead of sky (any full-screen scene pays
that). What the optimization did (first version 17.5 -> 12 ms): each pixel blends its two
strongest layers instead of four (register pressure and samples; -4 ms), one noise texture sample
instead of three gradient-noise evaluations, the terrain writes no SSR inputs, the distance blend
band is narrower, contact shadows end at 60 m. Earlier test: shadows off for the terrain saved
about 1 ms, `lod_distance` 1.5 about 0.4-1 ms (202 instead of 244 nodes).
Frames from a camera gliding at 20 m/s, consecutive frames: mean difference 3.3 levels, 0.008%
of pixels over 40 levels (no pop clusters); static camera 0.49 levels (TAA jitter).
Memory: terrain textures 149 MB, material layers 28 MB, CPU heights 67 MB (the Jolt height field's
size was not measured); GPU allocation 633 MB, peak process footprint 1.17 GB for the example.

## Ocean (Phase 9b)

Files: `OceanRenderer.h/.cpp`; `shaders/ocean_simulate.slang`, `ocean.slang`, `ocean_copy.slang`,
`ocean_textures.slang`, `include/ocean_spectrum.slang`, `include/ocean_common.slang`. The CPU side
(parameters, spectrum, the CPU waves for buoyancy and Lua) is `engine/simulation/Ocean*.h`; the
scene component, physics and Lua sides are in `docs/scene-format.md` ("ocean", "buoyancy"),
`engine/physics/README.md` ("Water") and `engine/scripting/README.md` ("Ocean").

**Data flow.** The session builds `RenderWorld::ocean` every frame (`RenderOcean`: description with
the wind scripts set, sea level, wave clock = the scene's simulation time, a generation that changes per
scene, the camera-under-water flag from the CPU waves). `OceanRenderer::set` recomputes the
spectrum's derived tables (slope variance, foam thresholds, Gerstner waves: about 0.1 ms) only when
the waves change, so a script can change the wind every frame. Everything GPU-side is created at
renderer init (18.1 MB): no allocation, pipeline or texture creation later.

**Spectrum** (`simulation/OceanSpectrum.h`, mirrored line for line in `include/ocean_spectrum.slang`).
JONSWAP from wind speed and fetch with Donelan-Banner directional spreading (Horvath 2015) and a
`spread` share of isotropic waves; deep-water dispersion with frequencies quantized to a 256 s
period (the clock wraps without a jump and float phases stay exact); each mode's Gaussian amplitude
comes from an integer hash of (seed, cascade, nx, nz), identical on both sides. Three cascades,
tiles of 400, 63 and 11 m (not multiples of each other: no common repeat), 256^2 each; cascade c
carries the wavenumbers from 4 texels of the previous tile to 4 texels of its own (wavelengths
6.25 m and up, 0.98-6.25 m, 0.17-0.98 m). Waves travel downwind (h0 e^-iwt).

**Simulation** (graph pass "Ocean simulation", before the shadows; timing group "ocean sim").
`oceanFftRows`: one 256-thread group per row of every cascade evaluates the spectrum at this frame's
time (no stored initial spectrum: a new wind applies on the next frame), packs the eight real fields
(Dx, Dz, Dy, Dx_dz, Dy_dx, Dy_dz, Dx_dx, Dz_dz; Hermitian spectra, so two per complex transform)
and runs a radix-2 inverse FFT along x in thread-group memory (16 KB). `oceanFftColumns`: the same
along z, then the (-1)^(x+z) sign, the Jacobian of the horizontal displacement and the foam it
leaves (fresh where the Jacobian falls below a threshold, kept as max(previous x e^(-0.4 dt), fresh)
in a buffer: whitecaps linger about 2.5 s), written to the displacement array (rgb dx dy dz, a foam)
and the derivatives array (Dy_dx, Dy_dz, Dx_dx, Dz_dz), RGBA16F, one layer per cascade; then mips
(blit). Gerstner mode: `oceanGerstner` sums 8 waves per cascade (picked from the same spectrum,
snapped to the tile's lattice) per texel and does the same assembly. Three displacement arrays are
rotated (frame N writes one that frames N-1 and N-2, possibly still in flight, do not read: no
frame-to-frame serialization) and the previous one feeds the motion vectors; two derivative arrays.
Foam thresholds follow the wind: the share of fresh whitecaps is Monahan's 3.84e-6 U^3.41 (x 2 x
`foam_amount`), and the threshold of each cascade is that quantile of its Jacobian (Gaussian with
the cascade's slope deviation x choppiness), so a calm sea has no foam and a 15 m/s sea a few
percent. Test `tests/simulation/OceanGpuTests.cpp`: GPU texels equal the CPU's full-spectrum FFT
within 0.23 x the half-float tolerance (largest displacement 2.1 m); Gerstner identical at the origin.

**Mesh: camera-centred CDLOD.** World-aligned quadtree nodes from 8 m (32 x 32 cells of 0.25 m) to
32 km (level 12), the 3 x 3 roots around the camera's root tile (32-64 km of sea in every direction:
past the horizon below about 300 m of altitude). A node of size S splits while the camera is closer
than `lod` x S (low 1.5 with 16 m nodes, medium 2, high 3), with the terrain's distance metric
(horizontal distance with the height above the waves' range), so neighbours differ by at most one
level and odd vertices morph onto the coarser grid in the last 30% of the range: no cracks, no
pops. CPU frustum culling of each node's box (sea level +- 0.9 Hs, widened by the choppy sideways
motion), one instanced draw of the visible nodes (`kMaxNodes` 2048). The vertex shader displaces
each vertex by the three cascades at a mip chosen from its distance (continuous, so shared edge
vertices agree; distant vertices see only the long waves and do not alias), and again with last
frame's displacement and camera for the motion vectors. Texture coordinates are relative to an
anchor near the camera (4 km steps, offsets per cascade in double precision): no precision loss
far from the origin. Beach view, medium: 729 nodes selected, 252 drawn, 516k triangles.

**Passes in the frame** (after "Forward (HDR)", before SSR, so reflections, their Hi-Z, TAA,
particles and fog see the water):
1. "Ocean refraction source": half resolution, scene color (2 x 2 average, RG11B10F) and the
   closest view depth of each 2 x 2 block (R32F, 1e6 for sky), graph transients. 0.12 ms.
2. "Ocean": the surface into the HDR color with premultiplied blending, depth test and write,
   motion vectors, and the SSR inputs (normal; weight = Fresnel x (1 - foam) x edge, roughness).
   Timing group "ocean" = both passes.

**Shading** (`ocean.slang`):
- Normal from the summed derivatives of the cascades plus a detail layer (the finest cascade 4.7x
  smaller, drifting downwind: ripples to ~4 cm near the camera), divided by the Jacobian terms.
- Roughness from slope variance, LEAN-style: the variance each cascade's sampled mip no longer
  shows (a CPU table per cascade and mip, from the spectrum's integral above 4 texels of that mip),
  the variance of waves shorter than the detail layer down to 2 cm, and the normal's screen-space
  variation (Tokuyoshi-Kaplanyan). Distant water widens the sun's reflection into the glitter path
  instead of sparkling; no fireflies under TAA (consecutive frames, still camera on the glitter:
  mean 1.3 levels, 0.13% of pixels over 40, all moving glints).
- Fresnel (F0 0.02, reduced on rough water at grazing angles) between the reflection (prefiltered
  environment, mirrored above the horizon; the SSR composite replaces it where it finds the scene,
  only where the Fresnel is above ~0.04: looking down the water keeps the sky's reflection) plus the
  sun's GGX highlight (clamped), and the light from below: the half-resolution scene color at the
  pixel offset by the normal (scaled by the water in between; not where the offset finds something
  in front of the water), attenuated per channel by `exp(-absorption x (view path + depth))` with
  absorption = -ln(shallow_color) / clarity (turquoise shallows, blue depth), plus the light the
  water scatters (deep color lit by the sun, refracted so a low sun still lights it, and the sky).
- Subsurface: the sun behind a crest, through its thin top (height above the mean, faces turned
  away from the sun, the view toward the sun).
- Foam: whitecaps (the simulation's accumulated foam of cascades 0 and 1 and the Jacobian of the
  summed cascades against its own threshold) carved by the procedural foam texture (512^2 RGBA8
  from three octaves of periodic Worley edges, made at init: `ocean_textures.slang`), so thinning
  foam becomes lacy lines; shore foam in bands that ride in with time within 1.2 m of depth.
- Shoreline: the vertical depth to the ground behind (from the refraction depth) fades the water
  in over its first 8 cm, so the full-resolution ground shows through at the waterline.
- Sun shadows: one comparison tap of the cascade covering the pixel (the surface moves and TAA
  blends frames; the 9-tap PCF cost 0.3 ms more for nothing visible), fading out at the shadow
  distance. Volumetric fog applied at the surface.
- Back faces (wave folds, crests between the camera and the water behind) are the surface seen
  from below: the water's scattered light and the sky through Snell's window.
- Camera under water (the session's CPU height at the camera): after the surface, two full-screen
  draws multiply the scene by the water's transmittance along each view ray (to the scene, or the
  calm surface for rays going up; capped at 400 m) and add the light it scatters, with caustics on
  the scene and light shafts (below, "Local detail").

**Debug views** (overlay): 2 normals, 3 roughness, 5 shadow, 8 motion vectors, 9 SSR only.

**Local detail (2026-12-10)**: `OceanRendererLocal.cpp`, `shaders/ocean_local.slang`, run after
the waves in the simulation pass (timed into "ocean_sim", slot +32):

- Wakes: a 256^2 grid at 0.25 m (64 m) centred on the camera, scrolled by whole texels; a damped
  wave equation (speed 2.2 m/s, damping) plus foam, pushed by up to 64 sources
  (`RenderOcean::wakes`: buoyancy bodies and wading characters within 40 m, from the session)
  by their speed through the water (terrain water: the session subtracts the current, so a body
  drifting with the river makes no wake). Foam builds up, growing with the square of that speed,
  in a lane aft of the body's centre (an ellipse along its velocity, narrower than the hull), a
  thin crescent at the bow and on steep wake crests (channel b, decays over 4 s), and in a narrow,
  hash-broken propeller lane (channel a, 1.5 s); the shading sums both. On terrain water the
  current (the flow texture, t4, plus the whirlpools) carries the waves and the foam:
  semi-Lagrangian, a bilinear sample of last frame's state traced back along the velocity (the
  explicit spread is reduced by the blur that sampling already adds). The ocean has no current.
  The wave equation steps with a fixed 1/60 s whatever the frame time (a frame time that
  alternates, e.g. 24 / 33 ms on a shared GPU, pumped its checkerboard mode by parametric
  resonance into a grid of spikes and crest foam); foam decay, emission and advection use the
  real dt. The whole wake kernel costs about 0.03 ms on an M-series GPU (256^2). Height added to the
  displacement, foam to the crest foam.
  Ocean and terrain water turn foam coverage into opacity with `waterFoamCover`
  (`water_lighting.slang`): wide transitions over the foam texture (thin foam shows its brightest
  threads, half see-through and a little darker), never a narrow step that shatters the edge.
- Shore waves: a 256^2 water-depth grid at 4 m (1 km) from the terrain heights, recomputed when it
  moves or the terrain / sea level changes. In the vertex shader the FFT waves are scaled down in
  shallow water and a breaking wave train (period 6 s, from 7 m depth) grows (capped at
  0.32 x depth), leans toward the shore and turns to foam where it breaks.
- Caustics: a 256^2 texture from the cascade-2 wave slopes (refraction focus at 1.5 m and 4 m),
  with mips; sampled on what is seen through the surface and, underwater, on the scene (lod grows
  with depth so deep floors get soft caustics), masked by the sun's shadow.
- Light shafts: in the underwater scatter pass, a jittered 8-step march over 30 m: shadow map x
  caustics at the sun's entry point x absorption, Henyey-Greenstein g = 0.6.

**Not done.** No planar reflection fallback when SSR is
off (the sky's reflection stays), the ocean is not drawn into the shadow maps (it receives, it does
not cast), one ocean per scene, quality does not change the FFT size (always 256^2).
Vulkan: no new RHI calls; the simulation records its own texture and buffer barriers.

### Measurements (2026-12-10, local detail)

M4 Pro, Release, headless 2560x1440, unpaced, frames 300-900 (copies of examples/ocean with each
feature off). Above the water: frame interval 5.55 ms all off, 5.42 ms all on (within noise);
"ocean" 0.96 -> 1.01 ms. Under the water (`scenes/underwater.json`): all off 4.63 ms interval,
"ocean" 0.65 ms; all on 5.58 / 1.56 ms; without shafts 4.65 / 0.67 ms; without caustics 5.31 /
1.31 ms. So light shafts cost about 0.9 ms (only while the camera is under water), caustics
about 0.25 ms underwater and too little to measure above it, wakes and shore waves too little to
measure. The "ocean_sim" group is noisy (it is charged from the end of the previous timed pass).

### Measurements (2026-12-02)

M3 Pro, Release, headless 2560x1440 native TAA, examples/ocean (beach view toward a sun 9 degrees
up, about half the screen water; the machine had a load average of 2.6-9), GPU busy per frame
(median of per-second values over 25-40 s), one frame in flight for clean per-pass times:

| Configuration | GPU busy per frame | ocean sim | ocean (copy + surface) | SSR |
|---|---|---|---|---|
| Same view without the ocean | 5.97 ms | - | - | 0.69 |
| Ocean, quality low (371k triangles) | 8.18 ms | 0.17 | 1.48 | 1.37 |
| Ocean, quality medium (516k triangles) | 8.21-8.37 ms | 0.17 | 1.52-1.66 | 1.35 |
| Ocean, quality high (911k triangles) | 8.56 ms | 0.17 | 1.87 | 1.37 |

The ocean's own passes cost 1.7-1.8 ms at medium (refraction copy 0.12 ms, surface ~1.4-1.5 ms,
simulation 0.14-0.17 ms); the frame pays another ~0.65 ms of SSR for the water's reflections.
Pipelined (3 frames in flight): 8.38 ms native (60 Hz with the adaptive present rate), 6.66 ms with
`taa_render_scale` 0.8 (6.35 ms on the playable scene with the fox and the floaters): below the
7.3 ms that holds 120 Hz in the Phase 6b measurements. What the optimization did (surface 1.87 ->
1.37 ms before the detail layer and foam were added): the single-tap shadow (was the 9-tap PCF,
-0.3 ms) and anisotropy 8 instead of 16 (-0.2 ms). CPU: node selection a few microseconds; the CPU
waves 0.36 ms per evaluation (once per fixed step, only when something queries them).
Memory: 18.1 MB of ocean GPU resources (3 + 2 wave arrays 256^2 x 3 RGBA16F with mips, FFT and foam
buffers 7 MB, foam texture 1.4 MB), 7.4 MB of transient refraction targets (aliased), CPU waves
about 1 MB; GPU allocation of the example 536 MB.
Consecutive frames: still camera on the glitter path, mean 1.3 levels, 0.13% of pixels over 40
levels (moving glints); camera gliding at 10 m/s, 3 m over the sea: 7.4 levels, 4.2% (the near
water moves many pixels per frame); no swimming or popping seen in the frames.

## Terrain water (2026-12-16)

Files: `WaterRenderer.h/.cpp`; `shaders/water.slang`, `water_simulate.slang`,
`include/water_lighting.slang` (shared with `ocean.slang`). The simulation is
`engine/simulation/ShallowWater.*` (CPU, not rendering); the scene component and Lua side are in
`docs/lake-showcase-plan.md` ("Contract"). Ocean and terrain water can be in the same scene.

**Data flow.** The session fills `RenderWorld::water` every frame (`RenderWater`: description,
grid corner and cell size, spans into the solver's depth / bed / velocity / wetness, a
`revision` that changes when the solver steps, a `generation` per scene, the camera-under-water
flag, up to 16 whirlpools, up to 64 wakes). `WaterRenderer::set` creates the grid textures when
the generation or the grid size changes (outside the frame loop's steady state: a scene load);
nothing else is created or allocated later. Grids wider than 2048 texels are averaged down
(factor 2 or 4, beds over cells with ground only: the session's 30 km "no ground" bed is never
averaged in). Cells outside every terrain are dry and never make geometry; the surface texture
caps beds at the highest water + 2 m.

**Upload** (CPU, `prepare`, only when `revision` changes). A window around the camera (low 256,
medium 320, high 512 texels per side, on 16-texel block boundaries) and a band of rows sweeping
the whole grid (16 / 32 / 128 rows a frame) are packed into the frame's upload ring as uint4 per
texel (bed and depth float, velocity half2, wetness float). Small grids go whole. The packing
also bounds each 16 x 16 block (wet or not, lowest and highest surface; never reading back the
upload memory) and a min/max pyramid over the blocks, used for culling. Lake example (1000 x 280
texels): 126 k texels a frame, 0.7-1.4 ms on the main thread under a load of 7.

**GPU passes.** Graph pass "Terrain water simulation" (timing group "water sim", after the
ocean's): `waterUpload` (unpacks into the raw RG32F bed/depth texture, the RGBA16F flow texture
and the wetness buffer the terrain reads), `waterSurface` (over what changed + 1 texel: wet
texels keep their level, dry texels beside wet ones take the neighbours' mean level so the
surface runs on flat under the bank and the terrain cuts the shoreline; RGBA32F premultiplied by
coverage), `waterSurfaceMip` x 7 (coverage-weighted levels: far vertices sample the level that
matches their spacing and still reach the shore), `waterFoam` (foam carried by the flow:
semi-Lagrangian advection, sources from fast, converging, steep and supercritical flow x
`flow_foam`, none around whirlpool cores), then the ocean's FFT kernels with a short fetch
(rows, columns, mips; same spectrum code), the ocean's wake kernel (256^2 at 0.25 m around the
camera, the 64 nearest wakes) and caustics. Graph passes "Terrain water refraction source"
(only when the ocean has not made one) and "Terrain water" (timing group "water"; after the
ocean, before SSR; writes colour, motion, depth and the SSR inputs).

**Mesh.** The ocean's CDLOD (32 x 32 cells per node, geomorphing) restricted to the grid's
rectangle; nodes over dry blocks (the pyramid) or outside the frustum are skipped. The vertex
shader reads the surface level for its spacing, adds the whirlpools' Rankine funnels (the
solver's own formula, slope analytic), wind waves (vertical, faded out under 1.5 m of depth and
in fast flow) and wakes. Dry vertices sink below the bed; fragments discard where coverage is
below one half, and the colour fades in over the first 6 cm of water depth (soft shoreline).

**Shading** (`water_lighting.slang`, the ocean's own code moved into an include, not copied:
the ocean's images are unchanged, checked against screenshots of the main and underwater
scenes). Fresnel reflection of the environment and the sun, refraction with absorption over the
real path to the bed (`clarity`, `deep_color`, `shallow_color`), caustics, subsurface, sun shafts
under water. Detail: the FFT cascades (1 / 2 / 3 by quality) plus a finer layer, advected with a
two-phase flow map (period 1.6 s, speed capped at 5 m/s), rougher in rapids. Foam: whitecaps,
carried flow foam, shore bands, wakes, and the whirlpools (thin streaks on logarithmic spirals
that turn at the core's angular speed, a broken lip at the funnel's rim, a dark throat).

**Terrain wetness.** `TerrainRenderer::set_water_wetness` binds the wetness buffer (storage slot
10) and the grid's rectangle; `terrain.slang` darkens albedo (x0.45) and lowers roughness toward
0.58 on gentle slopes, scaled by the wetness and `wetness`. A lower roughness (tried 0.06 and
0.42) gives sun highlights metres across on drained mud.

**Quality** = min(the water's `quality`, the renderer's): low 1 cascade, 1-cell vertex spacing,
no flow map foam carrying (speed-based foam), no caustics; medium 2 cascades, half-cell spacing;
high 3 cascades, quarter-cell spacing, wider upload window.

**Measurements** (M3 Pro, headless, 2560x1440, TAA, load 4-11 from other work: rough).
Lake example overview (1000 x 280 grid, 32-36 nodes drawn): water sim 0.48 ms, water 1.22 ms.
Spillway close-up: about 1.6-2.5 ms total under heavier load. A close full-screen view (camera
30 m over the water) costs the same as the ocean in the same view: surface 4.4 ms (ocean 4.1).
The pass timestamp of the first compute encoder of the frame ("water sim" or "ocean sim", 11.8
ms in that view for both) includes waiting for the previous frame's work; it is not the cost.

**Not done.** Motion vectors ignore the surface's own change between frames (wave motion only).
With both the ocean and terrain water in view, the refraction source is the ocean's (made before
the terrain water is drawn). The Vulkan path compiles (SPIR-V) but was not run (no Vulkan driver
on the test machine).

## Vegetation (Phase 9c)

Files: `VegetationRenderer.h/.cpp`; `shaders/vegetation.slang` (model layers: prepass + forward),
`vegetation_shadow.slang`, `vegetation_cull.slang`, `grass.slang`, `grass_cull.slang`,
`include/vegetation_common.slang`, `include/wind.slang`, `include/terrain_weights.slang`; the
impostors are in "Impostors". The CPU side (layer rules, the scatter, the wind field) is
`engine/simulation/VegetationDesc.h`, `VegetationScatter.h`, `Wind.h`; the session scatters on a
worker (`runtime/SceneVegetation.h`); the scene components are in `docs/scene-format.md`
("wind", "vegetation"), the Lua API in `engine/scripting/README.md` ("Wind").

**Data flow.** `SceneRenderAssets::vegetation` (`RenderVegetation`): grass settings and, per layer,
its rules, its model (a scene model, uploaded like any other) and its instances (world position,
scale, yaw, tilt, seed: 32 bytes, immutable, shared with the session). The renderer copies every
layer's instances into one GPU buffer through the staging ring when the scatter's `version` is
new, bakes the impostors (below) and, at the commit, builds each layer's draw table (load time;
allocates). `RenderWorld::wind_field` carries the wind every frame (description + phase).

**Wind** (`simulation/Wind.h`, `include/wind.slang` its line-for-line mirror). A mean wind plus
gusts (value noise on a 256-cell periodic lattice, `gust_size` metres across, advected downwind by
the mean speed) and turbulence (6 m swirls that wobble direction and speed). Time enters as a
phase the session advances by the current speed each frame (no jump when a script changes the
speed) and wraps at the lattice period, so floats stay exact. Particles get the field at the
camera (`RenderWorld::wind`), vegetation evaluates it per plant (trees) or per blade (grass) for
this frame and the previous one (motion vectors), and the ocean takes its speed and direction
when its file has no wind.

**Per frame.** `prepare` (no allocation): the frame's uniforms (camera, wind now and last frame,
grass settings), one `VegetationLayerData` per layer and level, the draw arguments copied from the
commit's template into an Upload ring, the list counters zeroed in another (their previous values
are read back for statistics: the frame that used the slot has finished). GPU ("Vegetation
culling", before the shadows; timing group "vegetation cull", 0.03-0.06 ms):
1. `vegetationCull`, one dispatch per layer, one thread per instance: dropped beyond the layer's
   `max_distance`; main view: sphere frustum test, then the coarsest LOD whose projected error is
   within 2^(lod_bias + 1) pixels, the impostor beyond its distance, both in the cross-fade band;
   each shadow cascade rendered this frame: light-space overlap of the sphere, the coarsest level the
   cascade's texels resolve (never finer than the camera's), the impostor from 40% of the impostor
   distance. Appends the instance to list (layer, level, view). Lists are compact per layer (only
   its levels, only the shadow views when it casts shadows) and as long as the layer's instances, or
   bounded by its `max_distance` (the count is clamped to the capacity).
2. `vegetationArgs`, one thread per draw: instance count = its list's counter.
3. `grassCullTiles` (`grass_cull.slang`), one thread per tile of a camera-centred grid of
   world-aligned tiles (4 m, smaller for very dense grass): inside the terrain, within the grass
   distance, in the frustum (a box from five height samples padded by the blade height); appended
   to the list of its distance band (0-25%, 25-50%, 50-100% of the distance).
Draws: one indexed indirect draw per (layer, level, draw item) and view, the impostor quads per
layer, three grass draws; in the depth prepass, the forward pass (depth Equal) and each cascade.
87 draws per view in the example. The model layers and impostors are drawn in the depth prepass
phase 1 (so they occlude models in the Hi-Z culling), or in phase 2 after their own Hi-Z test
when that is on ("Hi-Z occlusion" below; off by default). Grass is always in phase 1.

**Model layers** (`vegetation.slang`). The instance transform is a yaw about +Y and a tilt of +Y
toward the ground normal (`align`), uniform scale. Sway: the plant bends downwind with the wind's
drag (about speed^2, stiffer for taller plants, a slow oscillation with the gusts), quadratic in the
height above the model's base, with the length kept approximately; alpha-tested (leaf) materials
add a fast flutter. Prepass: alpha test and the cross-fade dither (interleaved gradient noise that
shifts every frame, so TAA blends it). Forward: the PBR lighting of `pbr.slang` (cascaded shadows,
contact shadows fading out by 30 m, punctual lights, IBL with SSAO, fog) plus light through leaves:
the side away from the sun transmits (more toward a viewer looking into the sun), and leaves get
some sky from behind; per-instance color variation. Vegetation writes no SSR inputs.
LODs: the model's generated LODs (assets/MeshLod.h), with one exception: in a layer with an
impostor, alpha-tested items keep their full mesh. Simplifying leaf cards removes whole cards (a
pine turned into a bare trunk at LOD 1); card trees are cheap at full detail (the example's pine:
1014 triangles) and the impostor takes over further out.

**Grass** (`grass.slang`). Nothing is stored: blade b of tile (x, z) takes its position, facing,
height and color variation from a hash, its root from the terrain's heights (bilinear: the surface
the finest terrain LOD draws, which covers the grass distance), and its density from the terrain's
own layer weights at that point (`include/terrain_weights.slang`, extracted from `terrain.slang`
unchanged), so blades grow where the ground shows grass, thin out at its edges, and avoid slopes,
the beach and the sea. The density falls as 1/distance beyond 15% of the grass distance: a blade
exists while its index is below share x blades per tile, fading in by that fraction (no popping),
and widening as 1/sqrt(share) (coverage, and at least 0.7 pixel wide: no sparkling). The three
distance bands draw 100%, 60% and 30% of the near blade count with 7, 5 and 3 vertices per blade.
The last 28% of the distance shrinks the blades into the ground, where the terrain's grass
(the same color: the terrain's grass layer at a coarse mip, the same landscape variation and
drying) takes over. Blades curve over (`bend`) and lean downwind with the wind at their root
(about 0.045 + 0.0035 x speed of their height per m/s, at most 75% of the height), with a flutter;
last frame's wind gives the motion vectors. Shading: two-sided, a normal rounded across the blade
and blended toward the ground's further away, darker toward the root, transmission, the sky's
reflection mostly hidden (grazing angles in a field). Grass casts no shadows.

### Grass interaction

`GrassTrail.h/.cpp`, `shaders/grass_trail.slang`. A displacement texture around the camera
(RG16F, 256^2 texels over 64 m, so 25 cm texels) that characters and moving bodies push the
blades into. Each frame the side-effect compute pass "Grass trail" (after vegetation culling)
scrolls last frame's texture with the camera (texel-snapped), relaxes it toward zero (an
e-folding time of 2.5 s: the blades stand up again) and stamps up to 16 benders: blades within
1.6 x a bender's radius are pushed away from its centre, more the closer they are. The session
collects the benders in `build_render_world` (`RenderWorld::grass_benders`): every
`CharacterController` on the ground (radius max(2 x capsule radius, 0.45 m); not while it is more
than 0.5 m up in a jump), then dynamic bodies whose bottom is within 0.6 m of the ground (radius
from the collider's horizontal size), up to 16. The grass vertex shader reads the push at each blade's
root (t3, `FrameData::grass_trail`): the blade leans by it (up to 1.6 x the push) and gets up to
45% shorter. A 1 x 1 zero texture is bound when the pass is off. `ENGINE_GRASS_TRAIL=0` turns it
off (A/B). Cost: 0.02-0.05 ms per frame (examples/vegetation, below); nothing is allocated per frame.

### Tree colliders

`vegetation.trunks.pool` (`runtime/VegetationColliderPool.h/.cpp`): instead of the static trunk
tiles built at load (every trunk of a layer with a `collider`, one compound per tile), a fixed
pool of `budget` static capsule bodies (default 64) follows the cameras and characters. The trunks
are bucketed at load into 16 m cells (`SceneVegetation::Build::trunks`); each update, once a point
has moved 1 m, the pool takes the nearest trunks within `distance` (default 40 m) of each point,
keeps bodies already on one of them, takes the others out of the world and moves free bodies onto
the trunks that lack one. Shapes come from a small cache of cooked capsules keyed by radius (2 cm
steps) and height (10 cm steps), so nothing is cooked once warm. Bodies belong to the terrain
entity (raycasts and contacts report it), layer "static". Physics public API only
(`create_body` out of the world, `set_body_in_world`, `set_body_shape`, `set_transform`). Test:
`tests/runtime/VegetationSessionTests.cpp` ("pooled trunk colliders follow the camera within their
budget": a budget of 12, never more bodies in the world than that, the nearest trunk is solid
and belongs to the terrain entity, a trunk beyond reach is passable, nothing moves under the
refresh distance, the pool follows a moving camera, at most 40 cooked shapes).

### Hi-Z occlusion

Off by default (measured below: it does not pay in the example); `ENGINE_VEGETATION_OCCLUSION=1`
turns it on. Then, with the renderer's two-phase occlusion culling on (`occlusion_culling`, GPU
culling; not in the warm-up frames), the main view's model layers and impostors are culled against the Hi-Z of the
phase-1 depth (models, terrain, grass) like the models are: `vegetationCull` runs twice. The
early dispatch ("Vegetation culling", before the shadows) fills the shadow cascades' lists only
(flag 4: no main view); the late one (graph pass "Vegetation culling (phase 2)", after "Hi-Z
(culling)", before "Depth prepass (phase 2)"; flags 1 | 8) tests the frustum, then the bounding
sphere's screen rectangle against the Hi-Z (the min-depth texel of the level where the rectangle
spans at most 2 x 2 texels, reverse Z, the same test as `gpu_cull.slang` `occluded()`; a
rectangle too large for the pyramid counts as visible), picks the level and appends to the main
view's lists; then `vegetationArgs` recomputes the draw counts. The main view's vegetation draws
move to the depth prepass phase 2 (`record_depth_late`); the forward pass draws the same lists.
Off (the default, `ENGINE_OCCLUSION=0`, `occlusion_culling` false, or CPU culling) everything
stays in one dispatch and phase 1. Shadows are not occlusion-culled (a tree behind a hill still
casts into the view). Vegetation itself no longer occludes models in the Hi-Z (it is drawn after
it); grass still does. The shutdown log line ("Vegetation, last counted frame") says which mode
counted.

Measured (2026-12-10, M4 Pro, Release, headless 2560x1440 TAA, `ENGINE_HEADLESS_HZ=120`,
examples/vegetation's start view, median GPU time of the last 600 of 900 frames, two runs each,
alternating): the Hi-Z test draws 7353 impostors instead of 9781 (-25%; the 107 meshes are all
visible) and the depth prepass is 0.17 ms cheaper on Metal (0.55 against 0.72 ms), but the frame
is not: Metal 7.75 / 7.74 ms with it against 7.67 / 7.67 ms without, Vulkan (MoltenVK) 8.10 / 8.09
against 8.02 / 8.00 ms (+0.08 ms, 1%). The second cull dispatch over all 195 842 instances, the
argument pass, the barriers and models no longer occluded by vegetation in phase 1 (scene culling
0.19 against 0.15 ms) cost what the hidden impostors save: they are cheap. Hence off by default;
it can pay where many full meshes hide behind terrain or buildings (not measured: no such
example). Images: Metal on/off differ by 0.011 levels on average, Vulkan 0.010 (1280x720, 0% of
pixels over 40); no Vulkan validation messages.

**Not done.** Grass is not tested against the Hi-Z (its tiles are culled by frustum and distance;
it is in phase 1 and occludes the rest); the shadow lists are not occlusion-culled; grass
does not cast shadows; only trunks of layers with a `collider` are physics bodies (no branches);
no per-instance LOD hysteresis (levels switch at the 2-pixel threshold, which hid it in the
example); grass needs a terrain; one vegetation component per scene. Vulkan: no new RHI calls
(buffer barriers around the compute writes are recorded).

## Impostors (Phase 9c)

Files: `Impostor.h/.cpp` (the view mapping, unit tested), `shaders/include/impostor_common.slang`
(its mirror), `impostor_bake.slang`, `include/impostor_draw.slang`, `impostor.slang`, the
shadow entry points in `vegetation_shadow.slang`; the bake is `VegetationRenderer::begin_bakes /
record_bakes`.

**Mapping.** Directions from the model's centre toward the viewer, in model space, on an
octahedral map of the sphere, or (default, for things on the ground) the hemi-octahedral map of
the upper hemisphere. Frame (i, j) of an N x N grid (default 8: 64 views) looks from the direction
at grid point (i, j) / (N - 1), so every view direction lies in a triangle of three frames, which
are blended with barycentric weights: no snapping as the camera moves around a tree.

**Bake** (at scene load, on the background queue, for every layer model that has no impostor yet;
kept across scenes per model, version and settings). Every draw item of the model's finest LOD is
drawn instanced once per view: the vertex shader projects the model orthographically from that
frame's direction into its own atlas cell (the bounding sphere maps onto the cell, so nothing
spills into a neighbour) with a depth test per cell. Targets: albedo (RGBA8 sRGB, alpha = covered)
and normal (RGBA8: octahedral model-space normal with normal maps applied, depth toward the viewer
in units of the radius, a foliage flag for alpha-tested materials; two-sided leaves face the
viewer). A full-screen pass then dilates color and normal into empty texels (nearest covered texel
of the same cell within 6 texels, coverage kept in alpha) so filtering and mips never pull black
into the silhouette, and mips are generated down to 8 texels per cell (coarser ones would mix
cells). Default 128 px per view: a 1024^2 atlas pair, 10.7 MB with mips per model. The views are
recorded in bands sized by the frame's GPU headroom (3 ns per triangle and view, measured), so
an asynchronous scene switch does not hitch; a blocking load records all of them at once. Cost:
the example's three models, about 13 ms GPU in one submission, dominated by the 66k-triangle
boulder x 64 views; on a switch the bands spread it over about 200 ms.

**Draw.** One camera-facing quad per instance around its bounding sphere. For each of the three
frames, the quad corner's view ray is intersected with that frame's plane, giving the frame's
texture coordinates (affine: interpolated exactly), so the three frames line up. Fragment:
coverage-weighted blend of the three frames' albedo, normal, depth and foliage; the prepass tests
the blended coverage (0.5) and the cross-fade dither (the pixels the mesh leaves; measured: testing
one frame instead of three saved 0.04 ms and makes the silhouette jump, so it stays three). Lighting
is the scene's PBR: the baked normal rotated by the instance, the sun's shadow looked up at the
baked depth (the surface's real position along the view ray), transmission for foliage, IBL with
SSAO and a canopy occlusion from the baked depth (points deep in the crown get less sky), fog.
The billboard sways with the wind at two thirds of the plant's height. Shadows: the quad facing
the sun, the frames seen from the sun's direction, coverage of the dominant frame. Impostors write
the billboard's depth (a plane through the centre), not the baked depth: SSAO and contact shadows
see a flat card at that distance.

**Any model.** Impostors are baked from any glTF a layer uses (trees, rocks: the example's boulder
from Poly Haven), opaque or alpha-tested, with `hemisphere: false` for things seen from below.
`mesh_renderer` entities get them too, with `"impostor": true` (or an impostor object, the same
keys as a vegetation layer's `impostor`; `docs/scene-format.md`, "mesh_renderer"): the session
groups such entities by (model, impostor settings, casts shadows) into static vegetation layers
(`runtime/SceneVegetation.h`, `StaticLayer`; named "mesh_renderer <model>" in the log), each
entity an instance (its position, uniform scale, yaw and tilt from its world transform), and
leaves them out of the regular models (`RenderWorld` instances). They are then drawn by the
vegetation renderer like a scattered layer: LODs, cross-fade to the impostor, GPU culling (with
the Hi-Z), shadows, no sway. This needs no terrain and no `vegetation` component. Which entities
qualify: visible, the whole model (no `mesh` selection), static (no animator, bone
attachment, character or non-static rigid body on it or its parents), an up axis tilted under
about 78 degrees. The instance has one scale (the mean of the three axes: keep the scale
uniform). Others are drawn as regular models, with a warning. The instances are fixed when the
scene loads: a script that moves such an entity does not move its drawing.

Measured (2026-12-10, M4 Pro, Release, headless 2560x1440 TAA, `ENGINE_HEADLESS_HZ=120`, median
GPU time of the last 400 of 600 frames): `examples/vegetation/scenes/impostor_props.json`, 1640
`mesh_renderer` props (1228 broadleaf trees, 412 66k-triangle boulders on a 9 m grid, no
terrain) with `"impostor": true` against the same scene without the key (regular models: GPU
culling, LODs, shadows). Metal 5.68 ms against 11.25 ms (shadows 1.29 / 4.77, depth prepass 1.02
/ 1.45, forward 0.84 / 1.64); Vulkan (MoltenVK) 5.99 against 12.02 ms. In view: 143 meshes and
1086 impostors, 302 shadow casters. The bake adds the two models' impostors at load (10.7 MB
each). Metal and Vulkan screenshots differ by 0.004 levels on average.

### Measurements (2026-12-02)

M3 Pro, Release, headless 2560x1440 native TAA, examples/vegetation's start view (the Fox in a
valley meadow: grass to 70 m, broadleaf groves, the pine forest and its impostors to the horizon;
load average 2.7-4), "GPU busy" per frame (median of 12 per-second values, 3 frames in flight).
195 842 instances (pines 59 592, broadleaf 5 102, ferns 119 959, boulders 11 189); in view: 107
meshes, 9 780 impostors, 287 grass tiles (141k blades before thinning), 87 indirect draws per view.

| Configuration (`ENGINE_VEGETATION` / `ENGINE_GRASS`) | GPU busy per frame |
|---|---|
| Vegetation off (terrain, sky, Fox) | 8.23 ms |
| Grass only | 9.26 ms (+1.03) |
| Model layers and impostors only | 10.09 ms (+1.86) |
| Everything | 11.07 ms (+2.84) |
| Everything, `taa_render_scale` 0.8 / 0.7 | 9.24 / 8.29 ms |
| First version (everything, before the changes below) | 14.1 ms |

Per pass with one frame in flight (no overlap; lower clock), off / everything: shadows 0.38 / 0.73,
depth prepass 0.15 / 0.97, SSAO 1.04 / 1.10, forward 2.63 / 3.73, scene culling 0.18 / 0.24,
vegetation culling - / 0.055 ms. What the optimization did (14.1 -> 11.1 ms): shadows switch to
impostors at 40% of the impostor distance (the broadleaf crowns' alpha-tested shadows alone cost
0.9 ms out to 275 m), the default impostor distance is 12 x the model's height (was 25 x), the
heavy boulder scan gets its impostor from 70 m (-1.5 ms), grass bands use 5- and 3-vertex blades
(-0.3 ms), the impostor shadow tests one frame. The example holds 60 Hz with headroom (11.1 ms); it
does not reach 120 Hz in this view (the scene without vegetation is 8.2 ms already).
CPU: the scatter takes 53 ms on a worker; `prepare` copies 87 draw arguments and zeroes 100
counters per frame (microseconds); an asynchronous switch to the example uploads in 376 ms (120
frames) with a worst main-thread step of 2.1 ms. Memory: instances 6.0 MB, impostors 32 MB (three
models), visible lists 5.5 MB per frame in flight, grass lists 17 KB.
Terrain example (no vegetation): the `terrain.slang` refactor (layer weights moved to an include)
is neutral: 7.81 / 7.82 ms with the old shader, 7.84 / 7.85 ms with the new one.
Wind and motion vectors checked with the motion debug view (8) in a 13 m/s storm: grass and
meshes carry motion, impostors only their sway.

## Volumetric clouds (Phase 9c)

Files: `CloudRenderer.h/.cpp`, `shaders/clouds_noise.slang`, `clouds_shadow.slang`,
`clouds_march.slang`, `clouds_temporal.slang`, `include/clouds_common.slang`,
`include/cloud_shadow.slang`; the composite in `sky_atmosphere.slang`, the capture in
`ibl_sky_capture.slang`. The CPU side (the `clouds` description) is `simulation/CloudsDesc.h`; the
session fills `RenderWorld::clouds` (`docs/scene-format.md`, "clouds").

**Data flow.** `SceneRenderAssets::clouds` (a `clouds` or `weather` component) puts the three cloud
passes into the scene's frame graph at the commit (with their quality), so clouds turning on and off
during play (`RenderWorld::clouds.enabled`, coverage 0) never rebuild the graph: the passes then
record nothing. Clouds need the procedural sky (graph key `clouds` = scene has clouds and the sky is
the atmosphere and the overlay's "Clouds" is on). Per frame the session hands the layer (the
weather's coverage, density and darkness applied) and its drift: the mean wind x `speed`, in metres,
wrapped where the noise repeats (`clouds::kTilePeriod` = 32 768 m x `size`).
`ENGINE_CLOUDS=1` draws a default layer in any atmosphere scene (`ENGINE_CLOUDS_COVERAGE=x`),
`ENGINE_CLOUDS=0` turns them off.

**Noise** (generated at renderer init by `clouds_noise.slang`, 33 ms GPU once, all tiling): a
weather map (512^2 RGBA8 over 32 km: r where clouds grow, large Perlin weather systems plus fields of
Worley cells; g a type variation), base shapes (128^3 RGBA8 over 4 km: Perlin-Worley and three Worley
octaves, Schneider 2015) and details (32^3 RGBA8 over 512 m: three Worley octaves). 9.4 MB in all.
Note: in a module with several entry points Slang numbers the Metal textures from 0 in declaration
order, ignoring `register(uN)`; the noise shader's outputs are therefore `u0` and `u1`.

**The layer** (`clouds_common.slang`): a shell of the planet (6360 km radius, centred below the
camera) between `bottom` and `top`; ray / shell intersections use a stable quadratic with the
constant term computed without cancellation (float32 radii of 6.4e6 m). Density: the local coverage
from the weather map around the layer's coverage, a height profile from stratus to cumulus, the
base shapes carved by the coverage (`remap(base x profile, 1 - coverage, 1)`), then eroded by the
details (wispy at the base, billowy above). The base shapes and details drift a little against the
weather map (`evolution`), so clouds change as they travel. Extinction 0.06/m x density.

**Lighting** of a sample: the sun through a 6-step march toward it (segments growing x1.8, half the
view extinction: the octave approximation below underestimates how much light multiple scattering
carries into a cloud), four octaves of the multiple-scattering approximation (Wrenninge 2013) with a
dual-lobe Henyey-Greenstein phase (silver lining toward the sun, some back scattering) and a powder
term (darker rims seen away from the sun); the sky's mean radiance from above (CPU atmosphere model,
recomputed when the sun moves 0.5 degrees) and the ground's bounce from below; a little sunlight
scattered down through the layer; darker undersides with `darkness`; a lightning flash adds a glow
around its position. Integration is energy-conserving (Hillaire 2015). Distant clouds fade into the
sky behind them (aerial perspective over 30 km, the sky-view LUT's radiance in that direction).

**Passes** (timing group "clouds"):
1. "Cloud shadow map" (after the shadow cascades): 256^2 R16F, the sun's transmittance through the
   layer for points of a plane at 35% of the layer, in a 16 km square centred where the sun's ray
   through the camera crosses it (texel-snapped); 16 samples along the sun's ray per texel, base
   shapes only, at least 4% transmitted. Lit shaders look it up where their own sun ray crosses the
   plane (`cloud_shadow.slang`; the mean transmittance outside the map): `sunShadow()` of
   `pbr_lighting.slang` (models, terrain, vegetation, grass, impostors), the ocean, the fog inject
   (shafts of light between the clouds) and lit particles. Bound at t14 (t4 in the compute shaders).
2. "Clouds (march)" (after the fog): one ray per texel of a target 1/4 of the internal resolution
   per axis (640 x 360 at 1440p; 1/2 at quality high), 48-96 steps by the length of the path through
   the layer (32-64 low, 64-128 high), a start offset of interleaved gradient noise rotated by the
   golden ratio every frame, rays stop at the farthest scene surface of their block of pixels.
   Output: in-scattered radiance and transmittance (RGBA16F) and the cloud distance (R32F).
3. "Clouds (temporal)": the history at the point's position last frame (the cloud distance along
   the ray, moved back by the drift of this frame), clamped to the 3 x 3 neighbourhood of this
   frame's samples (widened by 25%), 10% new: about ten march offsets per texel. Two persistent
   RGBA16F histories (ping-pong).
The sky (`sky_atmosphere.slang`) composites the history over the sky (bilinear) before its fog, so
the fog volume stays in front of the clouds; TAA then resolves the image as usual.

**Reflections and ambient light.** The sky's IBL capture (`ibl_sky_capture.slang`) marches the layer
too (16-32 steps, 4 light steps, base shapes, no flash), and dims the ground below the horizon by
the layer's mean transmittance, so the irradiance (ambient light, fog ambient) and the prefiltered
cube (water, metals, the SSR fallback) see the clouds. A rebuild starts (on the background queue,
within the frame's GPU headroom, as for a moving sun) when the coverage changed by 0.04, the density
or darkness noticeably, the sky's light by 5%, or the clouds drifted 700 m: every ~1-2 minutes in a
breeze, several times during a weather transition; each swap is a small step, so nothing pops.

**Clouds over geometry** (`shaders/clouds_composite.slang`, pass "Clouds (composite)" after the
forward pass, before the probe spheres and particles). The sky shader composites the clouds over
sky pixels; this full-screen pass blends them over scene pixels that lie *behind* the clouds: the
temporal history (radiance, transmittance) with a weight that fades in where the surface is
farther than the cloud distance (`saturate((surface - cloud) / max(0.1 x surface, 1 m))`), blend
One / SrcAlpha (`rgb x w`, alpha `lerp(1, transmittance, w)`). So a camera above the cloud base
sees the layer over the terrain below, and mountains behind a cloud bank are hidden by it; ground
in front of the clouds is untouched (w = 0). Timed in the "clouds" group.

**Image skies.** With an `hdri` sky the layer is lit by the scene's sun (directional light,
`sun_illuminance x light_scale`) and the environment's mean sky radiance x `ibl_intensity` instead
of the atmosphere model; the march binds a 1 x 1 stand-in for the sky-view LUT (no aerial
perspective toward the sky: `CloudData::sky.w` = 1 switches to the flat `sky.rgb`), and the
composite pass also covers sky pixels (the image sky shader has no cloud composite). The graph key
`clouds` no longer requires the atmosphere.

**Not done.** The march is not amortized over several frames (checkerboard) yet, which the
measured cost did not need; with an image sky the
clouds do not shade the image itself and are not in its IBL (the cube is the image); one layer
per scene. Vulkan: no new RHI calls (compute passes, 2D and 3D storage textures, one full-screen
blend).

**Cloud occlusion of lights** (2026-12-10). The sun is occluded by the clouds already: the cloud
shadow map is looked up by `sunShadow()` in `pbr_lighting.slang` and by the terrain, vegetation,
ocean, fog and particles, so cloud shadows move over everything the sun lights. Punctual lights
(point, spot, area) are not occluded, on purpose: the layer starts at `bottom` (1400 m in the
examples, at least hundreds of metres in any sensible scene) and every punctual light of a scene
sits below it, so the segment from the light to a lit surface never enters the cloud layer;
a lookup per light and pixel would cost forward-pass time and change nothing. The one light
inside the clouds, lightning, is already drawn by the march (the glow around the strokes).

## Weather (Phase 9c)

The CPU side is `simulation/Weather.h` (states, blended parameters, wetness, snow cover, lightning;
unit tested); the session applies it every frame (`GameSession::update_weather`): the wind's speed,
gusts and turbulence (with `drive_wind`), the cloud layer's coverage, density and darkness, and
`RenderWorld::weather` for the renderer; rain and snow are the built-in `rain` and `snow` effects
(preloaded with a scene that has weather, so nothing is created during play), drawn around the
camera at the weather's intensity (`rate_scale`). In the renderer:
- `sun`: multiplies the sun's light at the ground (`FrameData::sun_color`; the clouds are lit by the
  sun above them, without it). `sky`: multiplies the IBL and the background. `exposure`: added to
  the exposure (TAA, the upscaler's exposure, tone mapping).
- `fog`: added to the scene's height fog density (with its height profile, or a 170 m scale height
  above y = 0 when the scene has no fog; the volume reaches 1500 m then). A scene with a `weather`
  keeps the fog passes in its graph even when the scene's fog is 0 (graph key), so fog can come in
  without a rebuild (0.3 ms for the fog volume while it is empty).
- Wet surfaces (`applySurfaceWeather` in `pbr_lighting.slang`, used by `pbr.slang` and
  `terrain.slang`; Lagarde 2013): porous materials darken (albedo x 0.5 at full wetness), upward faces
  get smoother (roughness x 0.3 + 0.05), and puddles form on flat ground where a low world-space
  noise dips, growing with the wetness (roughness 0.03, flat normal, darker): with SSR they mirror the
  scene. Snow cover whitens and roughens upward faces with a noisy edge. Both are multiplied by
  the rain exposure (below), so the ground under a roof stays dry.
- Lightning: the session's flash brightness boosts the IBL and the background (x (1 + 2.5 flash)) and
  makes the clouds glow around the strokes (a 2.2 km Gaussian, in the march).

### Rain occlusion

`runtime/RainOcclusion.h/.cpp` (session), `rainExposure` in `pbr_lighting.slang`. A top-down map
around the camera of the highest surface the rain falls on: 48 x 48 cells of 1.5 m (72 m across),
built with downward physics raycasts that start 60 m above the camera and reach 160 m down. The
grid follows the camera and scrolls when it crosses a cell; only cells not cast yet are cast, at
most 384 rays a frame (a whole new map in 6 frames: when the rain starts or after a teleport).
Cells are not cast again while they stay in the map, unless a shelter moves (below). Only geometry with colliders shelters; the terrain never does (a height field has no overhangs, so
its own surface is open sky). A sloped hit is lowered by the slope across a cell, so a roof does
not shelter itself. The map travels in `FrameData` (`rain_occlusion`: origin and cell size;
`rain_heights`: half floats relative to the camera's height, open sky = -inf), no texture. A
surface point is exposed above the stored height of its cell and dry 0.5 m below it, the four
neighbouring cells' tests blended bilinearly (soft edges); outside the map it is exposed.
Nothing is cast in dry weather. Cost: below the measurement noise of the session's CPU time
(< 0.03 ms a frame, Release, examples/vegetation in a storm). Tests:
`tests/runtime/RainOcclusionTests.cpp` (a roof shelters and the terrain does not; nothing is cast
in dry weather; a moving shelter is cast again where it was and where it is).

**Moving shelters** (2026-12-10). While it rains the map tracks every body that can shelter
(the same layers the rays hit; not triggers, not disabled): its pose (dynamic bodies: the physics
pose; static and kinematic ones: the transform synced to physics) and the xz box of its shape.
When a body moved more than 1 cm or about 0.1 degree, was added or was removed, the cells under
its old and new box become stale. Stale cells are cast first, within the same 384 rays a frame
(then the cells never cast); a stale cell keeps its old height until it is cast again, so a
shelter that moves leaves no gap of open sky meanwhile. Bodies at rest cost a pose compare a
frame. Measured (Release, M4 Pro, `engine_tests "[.rain-bench]" -s`, 400 dynamic boxes tumbling
onto a floor around the camera, 240 frames): the session's frame (fixed update + update) takes
0.21-0.23 ms in rain against 0.15-0.17 ms dry (the difference, about 0.06-0.07 ms, includes the
ordinary casting of new cells); about 160 rays a frame went to stale cells, never more than the
budget (0 stale cells left at the end).

### Thunder

`simulation/WeatherThunder.h/.cpp`, `GameSession::update_thunder`. With `weather.thunder` (a sound
file), every lightning flash schedules a thunder clap that arrives after the sound's travel time
from the flash (its offset in the cloud layer from the listener, at 343 m/s: 3-23 s for strokes
1-8 km away). The volume falls with distance (`1500 / d`, clamped to 0.08..1, times
`thunder_volume`) and far thunder is pitched down (up to -30% at 8 km: a lower rumble). It plays
through the audio public API on the ambient bus as a spatial one-shot 10 m from the listener in
the flash's direction (so it pans). At most 8 claps are pending (the farthest one is replaced).
The clip is preloaded with the scene. The example sound (`thunder.wav`, 7 s, a crack and rolling
rumble) is generated by `tools/generate_sounds.py` (license-free). Tests:
`tests/simulation/WeatherThunderTests.cpp` (delay, volume and pitch by distance, arrival order
within the budget) and `tests/runtime/AudioSessionTests.cpp` ("Weather: thunder after a flash").

### Measurements (2026-12-10, Phase 9 follow-ups)

M4 Pro, Release, headless 2560 x 1440 (native TAA), unpaced, 900 frames, the first 200 skipped;
two interleaved runs each, which agreed within 0.02 ms. "Before" is the commit before this work
(a2c3642) with its own examples; "after" is the new code with the updated examples (terrain:
erosion, a hole with a second terrain under it, a cloud layer; vegetation: thunder, pooled trunk
colliders, grass interaction). Frame interval = the real frame time when the loop is GPU-bound.

| Scene, backend | Before | After | Notes |
|---|---|---|---|
| terrain, Metal | 4.85 ms | 5.65 ms | +0.8 ms: the example now has clouds (clouds group 0.50 ms) |
| terrain, Vulkan | 4.81 ms | 5.69 ms | clouds group 0.59 ms |
| vegetation, Metal | 7.41 ms | 7.61 ms | grass trail off: 7.56 ms |
| vegetation, Vulkan | 7.57 ms | 7.79 ms | grass trail off: 7.77 ms |
| vegetation storm, Metal | 7.52 ms | 7.75 ms | rain occlusion on; session CPU 0.11-0.12 ms in both |
| vegetation storm, Vulkan | 7.66 ms | 7.92 ms | session CPU 0.25 / 0.28 ms |

Every case stays far below 16.7 ms (60 fps at 1440p). The session's CPU time outside rendering
did not change measurably (rain occlusion, trunk pool and thunder together are under 0.03 ms).
Loading examples/terrain: active 0.79 s -> 1.42 s after the request (erosion 374 ms, a slower Jolt
cook of the eroded heights, the second terrain 7 ms). Screenshots of the features (Metal and
Vulkan) were compared by eye and by per-cell image differences while building them.

### Measurements (2026-12-02)

M3 Pro, Release, headless 2560x1440 native TAA, "GPU busy" per frame (median of per-second values
after warm-up, 3 frames in flight); per-pass "clouds" group with one frame in flight (lower clock, so
pessimistic). Views of examples/vegetation: its start view (the Fox in the meadow, little sky) and a
sky view 40 m above the meadow looking at the mountains (about half the screen sky and clouds;
`scenes/viewer.json` camera). `ENGINE_CLOUDS=0` removes the cloud passes and keeps the weather.

| Configuration | GPU busy per frame | clouds group (1 frame in flight) |
|---|---|---|
| Start view, clouds off / clear weather with clouds | 11.02 / 11.60 ms (+0.58) | 0.56 ms |
| Sky view, clouds off | 7.96 ms | - |
| Sky view, clear (coverage 0.22) | 9.19 ms (+1.23) | 1.28 ms |
| Sky view, cloudy (0.5) | 8.95 ms (+0.99) | - |
| Sky view, storm (0.97, rain, wet ground) / storm without the cloud passes | 8.91 / 8.31 ms (+0.60) | - |

The clouds cost 0.6-1.3 ms by the share of sky on screen (dense decks are cheaper: rays stop at an
opacity of 99%); the shadow map and the temporal pass are under 0.1 ms of that. The storm's other
effects add about 0.35 ms over a clear sky without clouds (rain particles 0.25 ms simulation + draw,
wet surfaces and the denser fog volume the rest). A scene with weather keeps the fog volume on
(0.3 ms) even when its own fog is off. Noise generation at init: 33 ms GPU, once.
Weather changes: a cycle through every state every 4 s with 3 s blends (67 sky-IBL rebuilds in 20 s)
shows the same per-second GPU worst as a static sky (14.2-14.5 ms with 3 frames in flight) and no
frame-time spikes beyond those the static run has (the headless loop's occasional 20-30 ms frames,
present in both); nothing is created or allocated by a change of weather: no graph rebuild, effects
preloaded, the IBL rebuilt in budgeted bands. Memory: noise 9.4 MB, cloud histories 3.5 MB at
1440p, transients 2.9 MB (aliased). On-screen frame pacing during weather changes is still to be
confirmed in a windowed play session.

## Fluid (Phase 9d)

Files: `FluidRenderer.h/.cpp`; `shaders/fluid_simulate.slang`, `fluid_splat.slang`,
`fluid_smooth.slang`, `fluid_copy.slang`, `fluid_composite.slang`, `include/fluid_common.slang`,
`include/fluid_draw.slang`. The CPU side is `engine/simulation/Fluid*.h` (description, the
controller that schedules emitters and Lua commands, and the reference solver the GPU mirrors),
`engine/runtime/SceneFluid.h` (component, collision shapes from physics, coupling) and Lua
`fluid.*` (`engine/scripting/README.md`, "Fluid"); the scene component is in
`docs/scene-format.md` ("fluid").

**Data flow.** At the scene commit (`SceneRenderAssets::fluid`) the renderer creates the pool:
`work` (float4: two particle arrays of position + foam, velocity + density, position at the start
of the last step, each stored as three separate arrays of `capacity` float4 (structure of arrays,
so a kernel that reads only positions touches only positions); two predicted-position arrays
whose w holds the particle's lambda; vorticity; lambda + density; the three anisotropy arrays:
208 B per particle), `grid` (uint: the state block with counts and indirect arguments, per-cell
counts and starts, the scan's block sums, per-particle cell + rank, the neighbour lists: 48 per
particle, transposed in blocks of 32 particles (entry k of particle i at (i & ~31) x 48 + k x 32 +
(i & 31), so the threads of a SIMD group read consecutive words and one particle's list stays
within 6 KB)),
a statistics Readback buffer per frame slot, and the ground heights under the domain (from the
terrain's CPU heights, R32F). Example: 64k particles, 4.6 x 2.6 x 4 m domain at 0.1 m cells:
23.1 MB (12 MB of it the neighbour lists). Every frame `RenderWorld::fluid` brings the
controller's spawn batches (block lattices and emitter layers, tagged with their fixed step),
impulses, the drains, up to 64 collision shapes (boxes, spheres and capsules of static,
kinematic and dynamic bodies and characters near the domain, exported by the session from the
ECS and Jolt's velocities) and the fixed-step alpha. Nothing is allocated per frame: spawns,
shapes and uniforms go through two Upload rings.

**Simulation** (position-based fluids, Macklin and Mueller 2013; graph pass "Fluid simulation",
before the shadows; timing group "fluid sim"). One run per fixed step (1/60 s; the session counts
the steps, so 120 Hz frames simulate every other frame and draw the particles between their last
two positions), `substeps` per step (default 1), `iterations` density solves per substep (default
4). Every kernel is its own compute pass; per-particle kernels are dispatched indirectly with the
live count, so the CPU never reads it:
- spawn: the step's batches appended past the live particles (refused and counted when the pool
  is full);
- predict: gravity, impulses, prediction, collisions (domain box or open domain, terrain heights,
  shape SDFs with friction and the surface velocity of moving bodies), drains; then a counting
  sort over a dense grid of cells at least the kernel radius on a side (atomic counts, a
  three-dispatch exclusive scan, reorder of particles and predictions into cell order; removed
  particles go to an extra last cell, so the sort also compacts);
- neighbours: each particle's neighbours within h, once per substep (48 at most); the same pass
  sums the density and writes the first lambda (it already has every neighbour's distance), then
  `iterations` x (position correction with s_corr and collisions, lambda), Jacobi;
- vorticity (curl of the velocity; it also copies each particle's velocity aside, so the next
  kernel reads its neighbours' velocities without racing their updates), then XSPH viscosity,
  vorticity confinement (linear in the vorticity, faded out where the water is sparse, at most a
  quarter of the speed per step), foam (trapped-air potential, decays over ~2 s), commit; in the
  last substep the same neighbour loop also accumulates the anisotropy (below).
Particles at the same point (two spawned into the same spot, or pressed into a corner where the
collisions clamp them) have no spiky gradient between them; `pairGradient` (`include/
fluid_common.slang`, mirrored in `FluidSolver.cpp`) gives such pairs, closer than 1e-3 h, a fixed
pseudo-random direction from their two indices (opposite for the two), so the density solve pushes
them apart. Without it a dam break pressed a quarter of its particles onto one point in the tank's
corner (see the measurements of 2026-12-10, second).
Shapes whose world bounds do not reach the domain (plus a particle radius) are left out on the
CPU; each kept shape carries a bounding radius, so `collide` skips the far ones after one load.
Density is normalized by the poly6 sum of the rest lattice (h = 2 spacings, ~33 neighbours); the
constraint is one-sided at the surface (no tensile clumping), `cohesion` lets it pull a little.
The CPU reference (`simulation/FluidSolver.cpp`) runs the same steps: `tests/simulation/
FluidGpuTests.cpp` checks that three GPU steps match it (positions within 2e-4 m, velocities
within 2e-2 m/s, densities within 1e-3) and that a GPU dam break conserves every particle, stays
in its tank and settles at rest density with both solver settings.

**Coupling and floating bodies.** At the prediction, a particle pushed out of a dynamic body gives
it the opposite momentum (fixed-point atomics per shape); the statistics readback carries it to the
CPU 2-3 frames later, where the session applies it as an impulse (at most 0.5 m/s of the body's
velocity per readback). That carries light bodies along currents and splashes (the bodies push
the water through the same collisions: two-way), but it is not buoyancy (the pressure on a hull
is counted a few frames late and capped). The lift comes from the volume of water a body
displaces (`buoyancy: "volume"`, the default) or from the water's surface (`"surface"`, the
previous model):
- **Water columns.** In the last substep of a frame, `fluidFinish` adds every settled particle
  (density >= 0.4 of rest, so not spray) to the column of the grid's x / z cell under it: highest
  height, count and the sum of the velocities (atomic max / add on a small array in the grid
  buffer, 5 uints per column: 46 x 40 columns in the example). `fluidColumns` copies the array to
  the frame slot's readback region (after the statistics) and clears it. No extra dispatch walks
  the particles; the cost is not separable from noise (< 0.05 ms).
- **Occupancy** (volume buoyancy). "Fluid occupancy" counts the particles of each coarse cell
  (blocks of k x k x k grid cells, k chosen so there are at most 16384) from the sort's cell
  starts, one thread per coarse cell, into the readback after the columns. No pass over the
  particles; 64 KB of readback.
- **Volume buoyancy** (`simulation/FluidBuoyancy.h/.cpp`, applied by `SceneFluid`). Each dynamic
  body near the water is sampled on a 5 x 5 x 5 lattice clipped to its collision shape (box,
  sphere, capsule; the shape's SDF). A body carves a hole in the particles, so the occupancy
  inside it says nothing; the water at a sample comes from the occupancy columns just outside the
  body's footprint (one spacing wider, weighted by inverse squared distance), each coarse cell's
  water lying at the cell's bottom (a cell that is 40% full holds water in its lower 40%;
  compressed cells count their extra mass). The submerged fraction of each sample gives a force
  rho g V_sample at the sample's position (so a tilted hull rights itself), and a drag of 5 /s
  against the ring's water velocity (from the columns), an angular drag of 1; all through
  `PhysicsWorld::add_force` (at a point) and `add_torque`. While a body is submerged it loses the
  upward part of the particles' push (counted once). Implicit buoyancy (`set_implicit_buoyancy`)
  is off with volume buoyancy; bodies with a `Buoyancy` component keep the surface model.
  `SceneFluid::submerged(entity)` reports the fraction under water.
- **Surface model** (`buoyancy: "surface"`). `WaterSurface` (`simulation/FluidController.h/.cpp`)
  builds a height (highest particle's centre + half a spacing) and a mean velocity per column
  from the newest readback, fills the holes under bodies from the open water around them (up to
  8 rings) and smooths them [1 2 1] x [1 2 1]; `ScenePhysics::set_water` answers with it where the
  fluid has water, else the ocean's; bodies with a `Buoyancy` component float as on the ocean,
  and light bodies without one too (`set_implicit_buoyancy`, density under 900 kg/m^3, drag 5).
Both lag the readback (2-3 frames): a body drops in, bobs for a second or so and settles at its
waterline, drifting with the current.
Tests: `tests/simulation/FluidTests.cpp` (surface from columns, the hole under a body),
`tests/runtime/FluidSessionTests.cpp` (surface model: a cube floats at 1.33 m on a fake surface;
volume model on a fake occupancy: a 0.33-density cube floats at its waterline, a stone sinks, a
current carries a body), `tests/simulation/FluidGpuTests.cpp` (the whole path on the GPU: a 0.3 m
tank, a 400 kg/m^3 cube floats with 0.4 +- 0.08 of it submerged and its centre over the water
measured by the columns, a 2000 kg/m^3 cube lies on the floor).

**Screen-space surface** (after the opaque scene and the ocean, before SSR; timing group "fluid"):
0. Anisotropy (in the last substep's "Fluid finish", from the neighbour list it already walks): per particle the
   weighted covariance of its neighbours (Yu and Turk 2013: weights 1 - (r/h)^3, Jacobi
   eigen-decomposition in 5 sweeps, axis ratio at most 4, volume-preserving scales clamped to
   [0.35, 2.5], position smoothed toward the weighted mean by 0.9). Particles with at least 24
   neighbours whose mean lies within 0.12 spacings of them are interior: they are skipped by the
   depth and shadow splats (they would be hidden anyway). Three float4 arrays (`work2.z`).
   Overlay/scene `anisotropic` (default on), `ENGINE_FLUID_ANISOTROPIC=0`,
   `ENGINE_FLUID_CULL_INTERIOR=0`.
1. "Fluid depth": every non-spray particle as a camera-facing impostor (own D32F depth buffer,
   reverse Z); with anisotropy, an ellipsoid (1.25 x its scales) ray-cast in the fragment shader
   (flat surfaces come out flat instead of a quilt of spheres, thin sheets stay thin): nearest linear view depth (R32F) and that particle's motion vector (RG16F). The
   sphere is 1.7 particle radii wide (`kSurfaceSplat`) and moved back along the view by the
   difference, so its crown is where the particle's own sphere would have it: neighbours overlap
   and the lattice's valleys fill in (spheres of one radius left 2.5 cm-deep pits between particles
   that no filter could remove, because the narrow-range test takes them for another layer; that was
   the rough, quilted pool); fast
   particles are capsules stretched along their motion in the view plane, so jets and sheets are
   continuous instead of beads; fragments behind the opaque scene are dropped.
2. "Fluid thickness" (half resolution, additive RG16F): soft spheres of twice the radius give the
   thickness along the view (normalized to the water each particle holds) and the foam.
3. "Fluid smoothing (x / y)": separable narrow-range filter (Truong and Yuksel 2018) over
   `smoothing` x 4 particle radii in world space (at most 48 px), comparing samples with the plane
   through the centre's local slope (a plain range test pulls slanted surfaces toward the camera
   and leaves streaks).
4. "Fluid scene copy": the opaque scene's color (RG11B10F) and depth, inside the fluid's region.
5. "Fluid": a full-screen pass scissored to the domain's screen rectangle: normals from the
   smoothed depth (the smaller one-sided difference per axis), refraction of the copy offset by
   the normal and the thickness (not where the offset lands in front of the water), Beer-Lambert
   absorption by the thickness (`color`, `clarity`) plus scattered sun and sky light (`scatter`),
   Fresnel reflection of the prefiltered sky and the sun's highlight (cascaded and cloud shadows),
   foam, fog; writes depth, motion vectors and the SSR inputs (SSR then reflects the scene in the
   water). Then the spray (density below 0.25 of rest): soft droplets, lit, depth-tested.
**Half-resolution surface** (`look.half_resolution`, overlay "Fluid surface": scene / full / half,
`ENGINE_FLUID_HALF_RES=1`; graph key `fluid_half`): the depth splats, motion, smoothing and smoothed
targets are half the internal size (a quarter of the pixels; the smoothing radius in pixels halves
with them); the composite upsamples the depth with a depth-aware 2 x 2 filter (the four nearest
half-resolution texels, keeping those on the nearest layer within a relative tolerance, coverage at
least 0.5) so silhouettes against the scene do not bleed. The thickness pass was half resolution
already. Pools of 98304 particles or more (`kHalfSurfaceParticles`) use the half-resolution surface
unless the overlay or `ENGINE_FLUID_HALF_RES=0` asks for full. The depth splats write
`SV_DepthLessEqual` (the ray-cast only moves depth back), so early depth testing stays on, and
interior particles leave the vertex shader before loading the particle.
Debug views: 2 normals, 8 motion vectors, 9 SSR only, 10 depth contours of the smoothed surface
(5 cm). `ENGINE_FLUID_SIM=0` / `ENGINE_FLUID_DRAW=0` turn the simulation or the drawing off (to
measure them apart).

### Measurements (2026-12-03)

M3 Pro, Release, headless 2560x1440 native TAA, one frame in flight, GPU busy per frame (median
of per-second values over 25 s). Courtyard scene of `examples/fluid` from its camera; the same
2.9 m^3 of water as a dam break in half of the pool (box domain 3 x 1.6 x 2.4 m), the particle
radius chosen for the count; the scene without a fluid costs 6.22 ms. Default solver (1 substep x
4 iterations):

| Particles (radius) | Simulation | Surface and spray | Total |
|---|---|---|---|
| 15k (2.8 cm) | 0.17 ms | 0.97 ms | 1.14 ms |
| 30k (2.2 cm) | 0.66 ms | 1.19 ms | 1.85 ms |
| 63k (1.8 cm) | 1.79 ms | 1.71 ms | 3.50 ms |
| 126k (1.4 cm) | 6.4 ms | 6.0 ms | 12.4 ms |

With 2 substeps x 3 iterations the simulation of 63k costs 3.3 ms (the GPU test checks both). The
example itself (about 24k particles, fountain and spout running, 55% of the screen's width):
8.31 ms per frame against 6.20 ms without the fluid. Before the neighbour lists the simulation of
25k particles cost about 1.5 ms (every pass scanned the 27 cells: ~200 candidates for ~33
neighbours). 126k does not scale linearly (the 20 MB working set no longer fits the GPU's cache;
not investigated further): 64k is the practical maximum next to a full scene at 60 Hz. The
surface costs ~0.9 ms even with few particles (full-resolution targets: the transient memory of
the example's frame graph is 149 MB, 63 MB without the fluid).

**Not done.** Buoyancy from the particles' pressure on the hull inside the solver (the volume
model samples the occupancy around the body, 2-3 frames old), a Lua query for the surface height, surface tension beyond `cohesion`, cloud shadows on the spray, wet surfaces where
the water touched, foam advected on the surface, caustics, MetalFX's reactive mask, several fluids per scene, a converged solve at the bottom of deep pools (4 Jacobi
iterations leave the lowest layers compressed: 4-11k of 126k particles have more than the 48
neighbours kept), a cheaper thickness pass (about 1.1 ms at 126k; see the measurements below). Vulkan: no new RHI calls; the passes record ShaderWrite ->
ShaderWrite / IndirectArgument barriers between dispatches.

### Measurements (2026-12-03, floating bodies and the smoother surface)

Same machine and method (one frame in flight, `examples/fluid`, medians of per-second GPU times
over 3 runs of 1800 frames each, the previous build in a second worktree run alternately).
Machine noise is about +-0.15 ms (the no-fluid scene read 6.3-7.5 ms across runs).

| Configuration | Before (3f00bbe) | After |
|---|---|---|
| Example, fountain running (about 18k particles) | 8.53 ms (8.60, 8.50, 8.53) | 8.75 ms (8.66, 8.75, 8.85) |
| Surface drawn, simulation off (`ENGINE_FLUID_SIM=0`) | 7.34 ms | 7.44 ms |
| Simulation only (`ENGINE_FLUID_DRAW=0`) | 6.8-7.5 ms | 6.8 ms |
| Neither (`ENGINE_FLUID_SIM=0 ENGINE_FLUID_DRAW=0`) | 6.4-7.5 ms | 6.3-6.5 ms |

The whole change costs +0.2 ms in the example (the larger depth splats cover more pixels; the
column accumulation and copy are in the noise). The smoothing filter and its range are unchanged.

### Measurements (2026-12-10, solver layout, anisotropy, half resolution; M4 Pro)

M4 Pro, Release, headless 2560x1440, TAA, one frame in flight, frame-log medians of frames 900-1300
of `scenes/dam_break_128k.json` (126140 particles, radius 1.4 cm, box domain 3 x 1.6 x 2.4 m),
three alternating runs of the build before this work (a2c3642) and this one. Two other
agents were running GPU work on the machine at the same time: run-to-run spread is +-1-3 ms, so
only the per-kernel differences measured in isolation are firm.

| Run | GPU frame | fluid sim | fluid surface | shadows |
|---|---|---|---|---|
| before (3 runs) | 19.0 / 17.6 / 18.5 ms | 5.5 / 7.2 / 6.3 ms | 6.2 / 4.9 / 7.0 ms | 2.6 / 0.8 / 0.9 ms |
| after, full resolution | 17.1 / 24.5 / 20.6 ms | 6.4 / 6.4 / 5.4 ms | 5.2 / 12.3 / 9.9 ms | 1.0 / 0.9 / 1.0 ms |
| after, half-resolution surface | 16.0 / 18.0 / 19.0 ms | 6.1 / 5.9 / 6.7 ms | 4.8 / 6.7 / 7.2 ms | 0.9 / 0.9 / 1.0 ms |

Per change, measured kernel by kernel at 126k: the transposed neighbour lists and the
structure-of-arrays particles shortened the neighbour search and the density solves (the
neighbour pass about 1.2 ms, each lambda about 0.5 ms, each position correction about 0.35 ms per
substep), and folding the first lambda into the neighbour search saved about 1 ms. The anisotropy
pass and the occupancy count add back about 0.5 ms (they are in "fluid sim"). A finer grid (cells
of h / 2) was slower and was reverted. The target of 3 ms for simulation and surface at 128k is
**not met**: about 6 ms of simulation plus 5-7 ms of surface. (These per-kernel numbers were taken
with a quarter of the particles collapsed onto one point; see the next measurements.) 64k (1.8 cm) stays the practical
size next to a full scene at 60 Hz; the half-resolution surface is the lever for the drawing cost.
In the courtyard example (about 20k particles) the surface with anisotropic splats and interior
culling costs about the same as before (the interior particles no longer drawn pay for the
ray-cast), and the shadow pass of the fluid's casters is cheaper.

### Measurements (2026-12-10, second: 128k within budget; M4 Pro)

M4 Pro, Release, headless 2560x1440, TAA, `ENGINE_FRAMES_IN_FLIGHT=1` (with two frames in flight
the timestamps of overlapping frames inflate the fluid groups), frame-log medians of frames
900-1300 of `scenes/dam_break_128k.json` (126140 particles), the build before this work (main
a2ba4b8) and this one run alternately three times each.

| Run | GPU frame | fluid sim | fluid surface | shadows |
|---|---|---|---|---|
| before (3 runs) | 24.6 / 18.0 / 19.3 ms | 6.4 / 5.1 / 5.0 ms | 12.6 / 7.7 / 9.2 ms | 0.85-0.97 ms |
| before, half-resolution surface | 16.4 ms | 6.2 ms | 5.1 ms | 0.89 ms |
| after (half resolution, the default at this size; 3 runs) | 8.92 / 8.89 / 8.86 ms | 1.78 / 1.79 / 1.79 ms | 2.20 / 2.21 / 2.21 ms | 0.68-0.73 ms |
| after, full resolution (`ENGINE_FLUID_HALF_RES=0`) | 9.25 ms | 1.80 ms | 2.51 ms | 0.69 ms |
| after, surface off (`ENGINE_FLUID_DRAW=0`) | 5.46 ms | - | - | 0.19 ms |

The "fluid sim" group now starts at its own timestamp (`kTimingFluidSimStart`): before, it also
could count untimed work recorded ahead of it (about 2 ms in this scene). The before build has the
old grouping; its simulation cost is confirmed by the bench below (a whole step 6.5-7 ms of GPU
time before, 1.75 ms after).

The cause of most of the cost: in the dam break about a quarter of the particles (30k of 126k)
ended on one exact point in a corner of the tank. The collisions clamp them to the same position,
the spiky gradient of two coincident particles is zero, so nothing ever separated them; each of
them then scanned every particle of its cell (7364 candidates per particle on average, the
neighbour pass about 5 ms) and the surface drew a pillar of overlapping splats. `pairGradient`
fixes it (test: a block thrown into a corner keeps fewer than 50 coincident particles; before
24267). The previous per-kernel numbers were measured in that state.

Per pass after the fix (`[fluid-bench]` in `tests/simulation/FluidGpuTests.cpp`, GPU timestamps
of split submissions, 126k, after 300 or 1000 warm-up steps): a whole step 1.75 ms; neighbours
0.41-0.47 ms, the three lambdas 0.31 ms together, the four position corrections 0.44 ms, velocity
0.29 ms, vorticity 0.15 ms, sort and the rest under 0.1 ms. Smaller changes: neighbour lists in
blocks of 32 (shorter strides), anisotropy folded into the last finish (one neighbour walk less),
shape culling and bounding radii (~0.1 ms in the courtyard), conservative depth on the ellipsoid
splats and the interior cull before the particle load (depth 1.05 ms at half resolution, 1.23 ms
full; the fluid's shadow casters 0.3 ms cheaper). The thickness pass is now the largest surface
cost (about 1.1 ms, geometry-bound: 126k instanced quads). Tried and reverted: staging the
neighbour lists in threadgroup memory (6.8 ms, slower), quarter-resolution thickness (1.54 vs
1.29 ms), non-instanced splats from an index buffer (no gain). Still open: the bottom of the pool
stays compressed with 4 Jacobi iterations (4-11k particles with more than the 48 neighbours kept;
pre-existing, a quality limit rather than a cost).

## Light probes (Phase 10a)

`ProbeLighting.h/.cpp`, `RayTracedScene.h/.cpp`, `ProbeGrid.h/.cpp`, `RendererProbes.cpp`,
`shaders/probe_*.slang`, `include/probe_common.slang`, `include/probe_reflections.slang`. Scene
components `light_probes` and `reflection_probe` (`docs/scene-format.md`), Lua `light_probes.*`
and `reflection_probe.*` (`engine/scripting/README.md`). Before 10a only the sky's IBL lit
indirectly: a gallery under a roof got the whole sky's light (minus SSAO), a corridor no bounce.

**Why hardware ray tracing.** The M3 Pro traces in hardware and Slang emits Metal
`intersection_query` code from `RayQuery`, so the RHI only needed acceleration structures and one
binding call (see "Ray tracing" under "RHI design"; Vulkan maps 1:1 to `VK_KHR_ray_query`). A
software path (SDF or voxels) would have needed a voxelizer, leaks through thin walls and a second
representation of the scene to keep in sync; it remains an option for GPUs without ray tracing,
where the probes are simply off (the lit passes keep the sky's light; logged).

### Ray tracing scene

- **Bottom level, per model**: the unskinned level-0 draw items as geometries (alpha-tested
  materials non-opaque), from the model's own vertex and index buffers (stride 48), built on the
  background queue during the upload, after the model's copies (`advance_scene_upload`); the
  commit waits for the queue as for every upload. Sponza: 103 geometries, 262k triangles.
- **Per committed scene** (`RayTracedScene::commit`): every model's vertices and indices copied
  into two combined buffers (GPU to GPU, the first frame; rays read normals and texture
  coordinates there), one record per geometry (first index, first vertex, material, flags) and per
  material (emissive, alpha cutoff, metallic), a 128x128 RGBA16F albedo layer per material (its
  base color texture x factor at the matching mip, alpha kept for the alpha test, then mips;
  emissive and metallic are the mean of their textures x factors). 42 MB for Sponza (the
  structures 21 MB).
- **Top level, every frame**: the static instances (`RenderMeshInstance::static_geometry`: no
  dynamic or kinematic body, character or animator on the entity or its parents) of whole models
  and of `mesh_renderer.mesh` parts, with their transforms, and per instance the rows of its normal
  matrix (Upload ring). Rebuilding it every frame (a few hundred instances, tens of microseconds)
  means a scripted mover is seen at once. At most `RayTracedScene::kMaxInstances` (16384, was 4096:
  1.5 MB more of instance ring; the build cost follows the instances actually listed).
- **Mesh parts** (`mesh_renderer.mesh`, 2026-12-10): a model whose glTF meshes are placed one by
  one (a level kit) gets, at the upload and on the same background queue as its own structure, one
  bottom-level structure per mesh that is only part of the model (the mesh's unskinned items; a
  single-mesh model needs none: the part is the whole model's structure). They read the model's own
  vertex and index buffers, and the commit adds one record per part geometry pointing into the same
  combined buffers (no geometry is copied); a part's instance is the entity's transform with the
  mesh's node transform removed, as drawn. Generated models (fracture chunks) get none: they move.
  Cost: the parts' structures (about the model's own structure again for a kit whose meshes are all
  parts).
- **Hits**: closest hit with the candidates of alpha-tested geometry accepted by their albedo
  layer's alpha (so leaves and chains let light through where their texture is transparent),
  geometric normal from the triangle (no reliance on winding conventions), back faces of one-sided
  surfaces reported as "inside geometry". Shading: albedo x (sun x N.L x shadow ray + punctual
  lights x shadow rays + the volume's irradiance at the hit x `bounce`) + emissive; the sky (the
  lighting environment's cube) where nothing is hit. Degenerate triangles and normals fall back so
  no NaN reaches the probes (it would spread through the bounces).

### Irradiance volume (DDGI)

Majercik et al. 2019 ("Dynamic Diffuse Global Illumination with Ray-Traced Irradiance Fields") and
2021 (relocation, classification):

- **Grid**: `light_probes.size` around the entity (zero = the static instances' bounds, at the
  first frame) at `spacing`, at most `max_probes` (the spacing grows to fit). Sponza example:
  20 x 11 x 10 = 2200 probes at 1.15 m.
- **Atlas**: one RGBA16F texture: per probe 6x6 irradiance texels (+1 border: 8x8) and 14x14
  distance-moment texels (mean, mean squared; +1 border: 16x16), octahedral (`ProbeGrid.h`), and
  one data texel (relocation offset, state). Sponza: 928 x 915, 6.5 MB.
- **Update** (graph pass "Light probes", before the shadows): a round-robin range of probes every
  frame (automatic budget: 32k rays, i.e. 256 probes at 128 rays: a sweep of Sponza every 9 frames;
  `probes_per_frame`, Lua `set_update_rate` and the overlay scale it). `traceProbes`: one thread per
  ray, spherical Fibonacci directions under a random rotation per frame; results (radiance,
  distance, negative for back faces) in a storage buffer. `blendProbes`: one 256-thread group per
  probe loads its rays into group memory; 196 threads update the distance moments (cos^50 lobe,
  distances clamped to 1.5 x the spacing's length), 36 the irradiance (cosine-weighted mean
  radiance = E / pi, the sky irradiance cube's units; back faces left out), each blended with the
  previous value by `hysteresis` (0.95; at most 0.5 for the first four sweeps so a scene lights up
  in a fraction of a second; lowered by 0.25 where a value changes by more than half; none on a
  probe's first update or after `light_probes.update()`), and written with its octahedral border
  copies (no separate border pass); one thread relocates the probe (out through the closest back
  face when more than 25% of its rays hit back faces, away from a front face closer than a quarter
  of the spacing; within 45% of the cell) and classifies it (inactive while more than 25% of rays
  hit back faces). Multi-bounce: hits sample last update's probes.
- **Sampling** (`sampleProbeIrradiance`): the 8 probes around the point, each weighted by
  trilinear x a smooth backface term x Chebyshev visibility from its distance moments (crushed
  below 0.2), a surface bias of (0.2 N + 0.8 V) x 0.75 x min spacing x `bias`; inactive and
  never-updated probes skipped. The volume's weight is 1 inside the probes' extent and fades to 0
  half a spacing outside it (surfaces on the outer walls and floor keep the probes' light).
- **Gather** (graph pass "Light probe gather", after the SSAO linear depth): the probes'
  irradiance at a quarter of the internal resolution (every other texel of the SSAO's half
  resolution depth; normals from depth), premultiplied by the volume's weight; the lit passes
  upsample it depth-aware like the SSAO (4 texels). Sampling 8 probes in the forward shader itself
  cost 3.0 ms at 1440p (occupancy of an already large shader); at half resolution in compute
  0.8 ms; at quarter resolution 0.25 ms. The irradiance is smooth (probes 1-2 m apart) and SSAO
  adds the small-scale detail.
- **Lit passes**: `indirectLight()` in `pbr_lighting.slang` (models, terrain, model vegetation):
  diffuse irradiance = sky x (1 - w) + gathered (w = the volume's weight), times the existing
  SSAO / material AO multi-bounce term. Grass, impostors, ocean and fluid keep the sky's light
  (outdoor). Outdoor scenes without probes are unchanged (screenshots of the vegetation, terrain
  and ocean examples before and after: mean difference 0.01-0.04 levels of 255, isolated pixels,
  the run-to-run noise of those scenes).

### Reflection probes

Up to 8 per scene (`kMaxReflectionProbes`), in one RGBA16F cube array (128 x 128, 6 mips: 1 MB
each), in blend order (higher `priority`, then the smaller box). **Capture** by ray tracing from
the probe's position with the same hit shading (textured albedo at full resolution; the sky
where nothing is hit) into a 128 x 128 capture cube, mips generated, then GGX-prefiltered into the
probe's cube with the IBL's prefilter pipeline (filtered importance sampling, 64 samples; mip m =
roughness m / 5, the same mapping as the sky). One probe at a time, spread over 5 frames (3 x 2
faces, then mips 0-1, then 2-5). Captures run when the scene starts (after 3 volume sweeps, so
they see the bounced light), when the sun moves by more than 2 degrees or changes by more than
10%, and on `reflection_probe.update()`. **Use** (`blendReflectionProbes`): for each probe in blend
order, its box influence (fading over `fade` metres inside the faces) times what earlier probes
left; box projection of the reflection vector (faded toward the plain vector with roughness); the
sky gets the rest. The SSR composite computes the same environment, so screen-space reflections
replace exactly what the forward pass added (SSR first, then local probes, then the sky).

### Volumes that follow (2026-12-10)

`light_probes.follow`: `"camera"` or the name of an entity (`docs/scene-format.md`). For open
worlds: a volume of fixed size (zero = 48 x 16 x 48 m) and spacing that moves with the player
instead of covering the whole map (DDGI's "infinite scrolling volumes"). `ProbeGrid.h` (tested),
`ProbeLighting::follow`, `probe_common.slang` `probeSlot` / `probeLogicalCoord` / `slabProbe`.

- **Toroidal grid, no copies**: the volume sits on the world lattice of its spacing; its probe
  (0, 0, 0) is at lattice cell `anchor`. Lattice cell w always lives in atlas slot w mod counts,
  so a probe that stays inside the moving grid keeps its slot, its relocation offset and what it
  learned. The shaders get the scroll (anchor mod counts, `ProbeVolume.base.yzw`, zero for volumes
  that do not move) and map logical coordinates to slots (sampling) and slots to positions (rays,
  debug spheres). Two integer modulos per probe lookup; nothing changes for fixed volumes.
- **Moving**: the anchor centres the grid on the target, per axis, with a quarter-cell
  hysteresis (a target on a cell boundary does not move the grid back and forth). Each move gives
  the layers that entered (one slab per axis that moved, `entering_layers`): their slots are
  reset in the same frame ("Light probes (reset)": zero tiles and data, i.e. "fresh": the lit
  passes skip them and fall back to the probes around and the sky) and queued; the next updates
  trace the queued layers first (up to 3/4 of the volume's budget, the round robin keeps the
  rest), so a layer is lit one or two frames after it enters. A move by the grid's size or more on
  some axis (a teleport) resets the whole volume and relearns it fast (hysteresis 0.5 for the first
  sweeps). Up to 6 slabs wait; older ones are dropped to the round robin.
- **Cost**: the same budget as a fixed volume (layers that enter replace part of the round robin;
  no extra rays), plus the reset dispatch in the frames that move.
- **Vegetation in the ray tracing scene** (`RayTracedOutdoor::refocus`): the 2048 traced trees were
  chosen once at the commit; now the commit keeps the candidates and the choice is made again,
  nearest to the following volumes' current boxes (and the fixed volumes' and reflection probes'),
  when a following volume has moved by a quarter of its smaller horizontal size (at least 2 m).
  Storage reserved at the commit; no allocation.
- **Limits**: a following volume is never baked (its scene's bake is not used) and does not move
  without ray tracing; with its updates frozen (`set_update_rate(0)`) entering layers stay unlit
  (sky). Layers queued while the grid also moves along another axis can miss a few probes (the
  round robin reaches them within a sweep).
- **Measured** (M4 Pro, Release, Metal, headless 2560x1440 unpaced, frames 300-1200 of 1200,
  medians of `ENGINE_FRAME_LOG`, two runs each): `examples/vegetation/scenes/probes_follow.json`
  (the viewer gliding at 10 m/s through the forest, a 64 x 24 x 64 m volume following the camera:
  26 x 11 x 26 = 7436 probes at 2.6 m, 256 probes a frame; 2048 of 75 883 trees traced). GPU time
  per frame 17.0-17.2 ms against 15.3-15.5 ms with `ENGINE_LIGHT_PROBES=0` (+1.6 ms: probe rays
  1.08, blend 0.12, gather 0.18 ms, the rest the lit passes' sampling; p99 of the probe rays 2.0 ms
  in frames that also rebuild the instance list). The same volume with the camera standing still
  costs the same probe-pass times (rays 1.05-1.98, blend 0.11-0.18 ms: run-to-run noise exceeds
  the reset dispatch, which has no timer of its own). Choosing the traced trees again: 0.20-0.31 ms
  of main-thread time, 13 times in 1200 frames (every 1.1-1.5 s at 10 m/s). Not measured: frame
  pacing on screen while moving (play session), a following volume next to a fixed one.

### Probe-lit fluid (2026-12-10)

The particle fluid's surface pass (`fluid_composite.slang`) samples the probe volumes like the
ocean (b2 `ProbeLightingData`, t10 the atlas): the light the body of water scatters back, the foam
and the spray droplets (per droplet, in the vertex shader) take the volumes' irradiance where a
volume covers them, the sky's elsewhere. The reflection keeps the sky and SSR. Two 8-probe lookups
per surface pixel, skipped when the scene has no volume. `examples/fluid/scenes/probes.json` (the
courtyard with an automatic volume, 7220 probes): the "Fluid" pass 1.49-1.50 ms with the volume
against 1.48-1.49 ms with `ENGINE_LIGHT_PROBES=0` and in `scenes/main.json` (no volume) (M4 Pro,
Release, headless 2560x1440, medians of two runs): within noise. The water in the shaded pool reads
a little lighter and greener (the scattered light now includes the light bounced off the tiles).
Vulkan (MoltenVK, no ray tracing): the pass binds the stand-in atlas; validation clean.

### Debug

Overlay "Rendering" window, "Light probes (Phase 10a)": the volume and the reflection probes on or
off, "Show probes" (spheres at the probes' relocated positions colored by irradiance, mean
distance or state: green active, red inactive, yellow not yet updated), the update budget, a
continuous recapture. Debug views 12 "Probe irradiance" (the indirect diffuse irradiance), 13
"Probe visibility", 14 "Specular environment" (local probes and sky), 15 "Probe coverage" (red
local reflection probes, green the volume). `ENGINE_PROBE_SPHERES`, `ENGINE_DEBUG_VIEW` and the
other overrides under "Development overrides".

### Frame-loop guarantees and hitches

Everything is created at the scene commit (an automatic volume at the first frame); per frame
only uniform data, the instance records and command recording. Found while measuring: the first
frame of a scene with probes took 92 ms (137 ms of GPU) on a cold shader cache: Metal finishes
the ray query kernels at their first dispatch, and the renderer's warm-up frames ran the previous
frame graph (without the probe passes). Fixed twice: `warm_up()` now rebuilds the graph for the
committed scene first, and `ProbeLighting::init` runs every probe pass once on a one-triangle
scene (16 ms at init with a warm cache), so an asynchronous switch to a probe scene does not pay
it either. Measured afterwards at 60 Hz: worst frame interval 16.98 ms from the first frame.

### Measurements (2026-12-03)

examples/sponza (Sponza, 4 reflection probes, 2200 probes), Release, 2560x1440 native TAA,
headless, 900 frames, medians of the per-second averages after the first 3 s; "cost" = GPU busy
time per frame (`Device::last_gpu_frame_busy_ms`), the pass times are the exclusive pass timers
(they overlap; the probe passes run concurrently with the culling and shadow passes). Runs
interleaved, off / on x 3:

| Configuration | Cost per frame | probe rays | probe blend | probe gather | forward | SSR group | shadows |
|---|---|---|---|---|---|---|---|
| Probes off (`ENGINE_LIGHT_PROBES=0 ENGINE_REFLECTION_PROBES=0`) | 9.75-9.81 | - | - | - | 1.98 | 2.51 | 3.42 |
| Probes on (default) | 11.09-11.18 | 0.58 | 0.23 | 0.26 | 2.67 | 3.00 | 3.10 |
| On, reflection probes recaptured every frame | 10.99 | 0.58 | 0.23 | 0.26 | 2.50 | 2.99 | 2.38 |

- **Total**: +1.36 ms per frame (busy time; run-to-run spread +-0.1 ms, machine thermals +-0.3).
  The probe update itself (TLAS build, 32k rays with shadow rays and multi-bounce sampling, blend)
  is 0.81 ms of pass time, the gather 0.26 ms, sampling in the lit passes ~0.7 ms in the forward
  pass and ~0.5 ms in the SSR composite (the reflection probes' box tests and cube reads; with the
  volume alone the forward pass grew 0.17 ms, with the reflection probes alone 0.33 ms).
- **Budget**: 48k rays a frame cost 0.72 + 0.36 ms (rays, blend); 32k (the default) 0.58 + 0.23 ms.
- **Reflection capture**: 0.74-0.92 ms in a capture frame (each of the 5 steps of a probe; 20
  frames for Sponza's 4 probes at load), +0.3 ms per frame of busy time while capturing
  continuously. Captures happen at load, on request and when the sun moves.
- **At 60 Hz** (`ENGINE_HEADLESS_HZ=60`, closer to a window: the GPU clocks down): frame interval
  16.67 ms steady (worst 16.98 ms after the warm-up fix), GPU time per frame 12.9-14.1 ms with
  probes against 13.3-14.1 ms without (inside the clock governor's noise: the probe passes overlap
  the rest of the frame at the lower clock); probe rays 0.26, blend 0.14, gather 0.30-0.36,
  forward 3.0-3.5 ms (2.7-2.8 without).
- Not measured: on-screen pacing in a window (to confirm in a play session), the collector with
  its moving bottles, scene switches to and from probe scenes in a window.

### Not done (10a)

Terrain and vegetation in the ray tracing scene (done in wave 2); `mesh_renderer.mesh` instances in
it (done 2026-12-10: "Mesh parts" above); several probe volumes per scene (done in wave 2); probe-lit grass, impostors, particles and ocean (wave 2) and fluid (2026-12-10: "Probe-lit fluid"); probe scrolling around the camera
for very large open worlds (2026-12-10: "Volumes that follow"); probe update prioritisation near the camera (round robin); automatic
exposure (done in 10b: "Automatic exposure"; the +1 EV of 10a was reverted); baked lightmaps (done in
10b: "Baked lightmaps").

## Baked lightmaps (Phase 10b)

`LightmapDesc.h` (plain data), `LightmapBake.h/.cpp` (CPU half of a bake), `RendererLightmaps.cpp`,
`RendererProbes.cpp` (`bake_lightmap_texels`), `ProbeLighting` (`record_bake`, `read_volume`,
frozen volumes), `shaders/probe_trace.slang` (`bakeLightmap`), `shaders/pbr.slang`;
`assets/LightmapUv.*` (UV2), `assets/LightmapFile.*` (files), `runtime/LightBake.*` (the CLI),
`runtime/SceneLightmaps.*` (loading). Scene component `lightmaps` (`docs/scene-format.md`), Lua
`lightmaps.*`, `engine <game> --bake-lighting [--scene S] [--quality low|medium|high]`
(`docs/making-a-simulation.md` "Baked lighting"). The same lighting path as 10a: lightmaps light the static
geometry, the probes (dynamic or baked) what moves.

### Bake (`--bake-lighting`)

The scene runs headless for 240 frames (the probe volume converges at four times its budget, the
reflection probes are captured, the ray tracing scene is committed even without probes), then:

- **UV2** (`assets/LightmapUv.h`): the model's own TEXCOORD_1 when every unskinned primitive has it,
  it stays in [0, 1] and overlaps less than 5% of its texels (the loader keeps TEXCOORD_1 through
  tangent welding); otherwise xatlas (MIT, vendored in `third_party/xatlas`, single-threaded so
  charts are identical on every run) at the quality's texels per metre (`maxCost` 4: Sponza made
  10000 charts at xatlas's defaults, whose padding alone overflowed the atlas; re-packed smaller,
  padding 2, until it fits the page). Charts split vertices along seams: the result is a remap (per
  primitive: source vertex, UV, triangles) saved to `<game>/baked/uv2/<model>.uv2` with the model's
  `geometry_hash`. The asset pipeline applies it when it loads the model, before the LODs (which
  then carry UV2 through the vertex reorder); a changed model is detected by the hash and loads
  without (logged).
- **Pages** (`pack_rects`): one rect per static whole-model instance (its model's atlas x the
  instance's scale), shelf-packed into square pages (multiples of 128 texels, at most 2048 at
  medium quality), more pages when needed. Deterministic.
- **Texel G-buffer** (`rasterize_instance`, CPU): every texel whose centre is inside a triangle in
  UV2 space gets its world position, shading and geometric normals and its world size; texels the
  triangles only graze (within 0.75 texel) take the closest point, so bilinear filtering at chart
  borders reads lit texels. Only covered texels go to the GPU (Sponza medium: 1.33 M of 3.2 M).
- **Path tracer** (`bakeLightmap`, hardware ray queries over the 10a ray tracing scene, the same
  textured and alpha-tested hit shading as the probes): per texel cosine-weighted paths (PCG hash
  per texel and sample), at each hit the hit's direct light (sun and lamps with shadow rays) and
  emission, albedo-weighted continuation, the probe volume's irradiance after the last bounce
  (when the scene has one: it stands for the remaining bounces), the sky where nothing is hit. In
  "full" mode also the texel's own direct light: sun jittered over its 0.53 degree disc and lamps
  over 5 cm spheres (soft shadows). Sums per texel: radiance and sample count, luminance-weighted
  direction, luminance squared and the paths that left through a back face (inside geometry).
  Fixed batches (128k texels x 8 paths per immediate submission, tens of milliseconds each so the
  machine stays responsive), so the sums do not depend on timing.
- **Resolve** (`resolve_page`, CPU, threads over rows): means; texels with more than half of their
  paths inside geometry are dropped; an edge-aware a-trous filter (steps 1, 2, 4, 8, B3 kernel;
  weights: normal (cos^32), distance off the texel's plane and between texels relative to the
  texel size (other charts are never mixed), luminance against the estimated noise of the mean);
  4 dilation passes into the padding. Units: E / pi like the sky's irradiance cube and the probes.
- **Encode**: irradiance RGB9E5 (shared exponent, 4 bytes, hardware-filtered), dominant direction
  RGBA8 (direction x directionality, * 0.5 + 0.5); KTX2 texture arrays with Zstd
  (`irradiance.ktx2`, `direction.ktx2`), `probes.ktx2` (the DDGI atlas, RGBA16F) and
  `lightmap.json` (mode, page size, settings, per instance: entity, model, geometry hash, world
  matrix, page, UV scale and offset; the probe grid) in `<game>/<lightmaps.path or baked/<scene>>`.

Known answers (`tests/rendering/ProbeGpuTests.cpp`): a texel on an open grey floor under a sky of
radiance 1 bakes E / pi = 1.00 (+-0.02, 512 paths); one bounce at the centre of a 6 m box's floor
under a glowing ceiling of radiance 1 bakes its form factor, 0.239 (+-0.015, 8192 paths), and more
bounces add the walls' light.

### Run time

The session reads the bake on a worker while the scene loads (the swap waits for it, like the
terrain), matches records to entities by id and model and, every frame, by transform (an instance
moved since the bake loses its lightmap); `RenderMeshInstance::lightmap`. The renderer uploads the
pages with the scene (staging ring, background queue), the models' UV2 as storage buffers, and
packs per instance the page, UV transform, flags (full mode, directional) and intensity into
`InstanceData` (240 bytes, was 208). The forward pass (`pbr.slang`) reads UV2 by vertex index
(storage slot 11), samples irradiance and direction (texture slots 16 and 17: `kMaxTextures` is now
20; Vulkan slots 16+ map to bindings 80+), and uses `E x max(1 + N.v, 0) / (1 + Ng.v)` (v =
direction x directionality: unchanged on the surface's own normal, normal maps read) as the diffuse
indirect light instead of the probe gather and the sky (the gather is not sampled there); SSAO and
material AO still apply. Full mode removes the lights' diffuse direct term on lightmapped surfaces
(their specular stays, shadow-mapped). A baked probe volume whose grid is the scene's is uploaded at
the commit and frozen: no probe rays or blends, the gather and the reflection probes as before.
Debug views 16 "Lightmap only", 17 "Lightmap UV checker" (4-texel squares), 18 "Lightmap texel
density" (red < 4, green ~8-11, blue > 16 texels per metre); overlay "Baked lightmaps": on / off,
directional, intensity, the bake's pages and how many instances use it.

### Mesh parts, terrain and vegetation

- **Mesh parts** (`mesh_renderer.mesh`). UV2 generation groups the primitives by glTF mesh (the
  mesh's first node, like the renderer's mesh items; other primitives form one more group). Each
  group is its own xatlas atlas at the same texels per metre, and the blocks are shelf-placed into
  one square UV2 space (`LightmapUv.cpp`, `place_groups`). A model with one mesh (Sponza) gets the
  same layout as before. A static entity that draws one mesh gets a page rect sized to that mesh's
  UV2 bounds (`mesh_uv2_bounds`, plus 2 texels). Its `scale_offset` maps those bounds onto the
  rect. `rasterize_instance(..., mesh)` keeps only that mesh's primitives, with the part's world
  matrix (the entity's world x the inverse of the mesh node's world, as the renderer draws it). The
  record keeps `mesh_index` and `mesh_name`, and loading matches on both. The forward pass needs no
  change: a part reads the model's UV2 buffer like a whole model.
- **Terrain** (the main terrain only). A page rect of `texels + 2 x 2` border texels at
  `terrain_texels_per_unit` (scene key, default per quality: low 0.5, medium 1, high 2 texels per
  metre; clamped to the page). `rasterize_terrain` puts each texel on the surface the path tracer
  hits: the coarse ray-traced copy of the heightfield, split along the same diagonal. This avoids
  self-shadowing where the fine and coarse surfaces differ. The shading normal comes from the full
  heightfield. A bake traces the terrain at `RayTracedOutdoor::kBakeTerrainCells` (1024 x 1024
  cells) whatever the probe budget is. The record (`LightmapBundle::terrains`) stores origin, size,
  samples and a signature (FNV over size, height range and a 65 x 65 height grid). A changed
  terrain loses its lightmap with a warning. At run time `TerrainRenderer::set_lightmap` puts the UV
  transform and info (page, full / directional flags, intensity) in the terrain uniforms. Then
  `terrain.slang` samples t16 / t17 at the local XZ position (directional ratio against the macro
  normal), uses that instead of the probe gather and the sky, and drops the direct diffuse in full
  mode. Debug views 12, 16 and 17 show it.
- **Grass** samples the terrain page at the blade's root as its indirect light (t16, forward pass
  only). This applies in indirect mode only; in full mode the grass keeps the probes, because a full
  page has the ground's direct sun in it.
- **Vegetation layers stay probe- and sky-lit: they are not baked.** They are instanced by the
  thousands, sway in the wind, have alpha-tested foliage and impostors, and have no UV2. A page for
  each would cost more than the terrain's. They do shape the bake: the bake traces up to
  `RayTracedScene::kMaxBakeInstances` (131072) vegetation instances, against 2048 by default at run
time (`ENGINE_RT_VEGETATION`, at most `kMaxInstances`, now 16384, was 4096).
  Layers without shadows (ferns) are not traced, so the terrain page holds the trees' occlusion.
  Trees placed as `mesh_renderer` entities are ordinary static models and bake like any model.
- **Ray tracing.** `mesh_renderer.mesh` instances are in the ray tracing scene (probes and bake),
  through per-mesh bottom-level structures (see "Ray tracing scene", "Mesh parts").

Measured on an M4 Pro (Release, 2026-12-10; scratch copies of the examples, bakes not committed):

- examples/vegetation with a `lightmaps` component, medium quality: the 4096 m terrain at 2044^2
  texels (2 m) in one 2048 page. The bake traces 2.1 M terrain triangles (1024^2 cells) and all
  75883 shadow-casting vegetation instances. 4.18 M texels x 256 paths in 59.6 s (58.6 s GPU; 13.4
  s with 16384 instances traced), GPU filter 29 ms, BC6H 16 -> 4 MB, 60.5 s in all. At run time,
  2560 x 1440, headless, medians of 3 interleaved 600-frame runs: forward pass 2.88-2.89 ms
  against 2.77-2.80 ms without the component (+0.1 ms: terrain and grass sampling); busy time
  7.85-7.87 against 7.75-7.80 (one more outlier run: 9.69).
- A modular kit (courtyard.gltf as 17 `mesh_renderer.mesh` entities, against one whole-model
  entity): 17 parts in 2 pages of 1024, against 1 page of 1408; 0.4 s each. Images 49.9 dB PSNR
  apart (the same light). Forward 1.39 ms (parts) against 1.59-1.88 ms (whole).
- Sponza rebaked: the layout is unchanged (one model, one mesh: one 1792 page). Busy 9.14-9.92 ms
  baked against 10.58-11.09 ms without the component (dynamic probes).
- Metal against Vulkan (MoltenVK, no ray tracing: the baked path only): kit 74 dB, Sponza 60 dB,
  vegetation 43 dB (41 dB lightmap-only view; TAA and wind noise).

Tests: `tests/rendering/LightmapBakeTests.cpp` ("a mesh part rasterizes only its own
primitives", "texels lie on the traced copy of the heightfield", "mesh part and terrain records
round trip"), `tests/assets/LightmapUvTests.cpp` ("each glTF mesh of a model gets its own block of
the atlas"), `tests/rendering/ChunkRenderGpuTests.cpp` ("mesh_renderer.mesh parts are in the ray
tracing scene").

### Measurements (2026-12-04)

Sponza (`examples/sponza`, medium quality), M3 Pro: bake 23.6 s (xatlas charting 15.8 s
single-threaded, 1.33 M texels x 256 paths x 3 bounces 5.9 s of GPU time, resolve 0.5 s), one
1792 x 1792 page (24.5 MB on the GPU; files: 9 MB of pages, 2 MB of probes, 6 MB of UV2), probes stored after 64 sweeps. The collector:
the same, 23.7 s. Low quality: about 16 s; the texel bake itself scales with paths and texels.

GPU cost at 2560 x 1440 native TAA, headless, medians of the per-second busy time (600-frame runs,
interleaved off / baked / dynamic x 3; the machine was warm and drifted +-0.5 ms between runs, so
the totals are approximate):

| Configuration | Busy per frame | vs off | probe rays | probe blend | gather | forward | SSR group |
|---|---|---|---|---|---|---|---|
| Probes off | 9.77-10.50 | - | - | - | - | 2.20-2.35 | 2.47-2.61 |
| Lightmaps + baked (frozen) probes | 10.45-10.97 | +0.39 / +0.91 / +0.47 | - | - | 0.25 | 2.62-2.75 | 2.60-2.69 |
| 10a dynamic probes (no bake) | 10.83-11.01 | +0.87 / +1.06 / +0.51 | 0.57 | 0.22 | 0.25 | 2.68-2.72 | 2.90-2.95 |

The bake removes the probe update (0.79 ms of pass time, which overlapped the shadows) and makes the
SSR composite cheaper; what remains over "off" is the reflection probes' sampling (forward and SSR
composite) and the gather for dynamic objects. Under the 10a cost (+1.36 ms) in every run.

Screens (start views, auto exposure on): Sponza and the collector change by 2.0-2.6 levels of mean
absolute difference against the dynamic probes, slightly brighter (mean 33.8 -> 34.1, 36.0 ->
36.6): crisper corners and contact bounce, no probe-grid blotches; the lightmap's irradiance is ~20%
below the probes' (the probes leak some light through thin walls). Full mode on Sponza matches the
indirect bake with the real-time sun (the baked sun's units agree).

### Not done (10b)

Terrains other than the main one (probe-lit); terrain holes (texels over a hole are baked on the
traced surface, which has no holes); the grass in full mode; vegetation layers (by choice, see above);
packing of mesh parts (one rect per part's UV2 bounds: a 17-part kit takes 2 pages of 1024 where the
whole model takes one of 1408); skinned models (never baked);
BC6H compression (RGB9E5 is uncompressed: 4 bytes per texel); a GPU denoiser (the CPU a-trous
takes 0.5 s per 1792 page); multi-threaded xatlas (deterministic only single-threaded here: most
of a Sponza bake); per-instance texel density overrides; the gather is still computed for the
pixels of lightmapped surfaces (0.25 ms); shadow masks for dynamic shadows on "full" mode surfaces.
Vulkan: the RHI barrier of a texture array is per texture, so the per-layer uploads of the pages
need per-layer barriers there.

## Destruction (Phase 11)

### Generated models

A fractured model is a **generated model** (`assets/GeneratedModel.h`): ModelData built from CPU
mesh data rather than a glTF file, one mesh per chunk (`chunk_<i>`, drawn centred on the chunk's
pivot, so a chunk entity's transform is its rigid body's), registered with
`AssetManager::add_generated_model(name, ModelData&&, error)` under the key `generated:<name>`.
The asset pipeline finishes it on the job system like a glTF load (bounds, geometry hash, LODs,
vertex order) and the renderer uploads it with the scene (`SceneRenderAssets`, background queue),
so nothing about it happens in the frame loop. Each registration gets a process-unique version:
the renderer's `(path, version)` identity never mistakes a new fracture for an older model of the
same name.

**Shared textures.** `build_fracture_model()` copies the source model's materials (the chunks'
outside keeps the original look) and appends one interior material (a named material of the
source, or a plain rough colour: the first material's average colour, darkened). The generated
model has no textures of its own; `ModelData::texture_model` names the source and the renderer
copies the source `GpuModel`'s texture handles together with its `texture_lease` (a
`shared_ptr`): `unload_model()` destroys textures only when it holds the last lease, so the
source and its chunks can be released in any order and no texture is uploaded twice. The
lookup happens in `resolve_materials()` (source active or uploaded in the same request); a
source the renderer does not hold leaves the chunks with plain material factors (logged).

### Chunks in the frame

Nothing new in the draw path: a chunk entity is a `RenderMeshInstance` with `mesh_index` = its
chunk, so it is an ordinary cull object of the instanced, GPU-culled draws, with per-cascade
shadow LODs and screen-space LOD selection (chunks under 64 triangles have one level). Each
chunk part is its own batch (different index range), so 256 chunks with an outside and an
inside part are ~513 indirect draws in the forward pass and ~1450 in the shadow cascades, all
recorded only while the chunks are visible (before the fracture they are not in the
RenderWorld and cost nothing).

**Static geometry, ray tracing, lightmaps.** The ray tracing scene's top level is rebuilt every
frame from that frame's static instances (`prepare_probes`), so hiding the intact
model (its MeshRenderer invisible after the fracture) drops it on the next frame; chunks never
enter it (they are dynamic, and generated models get no per-mesh structures). A lightmap applies
only to instances with a lightmap record (static, baked), so chunks are lit by the probe volume. Checked in
`tests/rendering/ChunkRenderGpuTests.cpp` (`traced_instance_count()`: 2 with the wall, 1 after).
Probes still hold the intact model's light: the optional `ProbeControl::changed_serial` (+ world
box `changed_min/max`) recaptures the reflection probes whose box overlaps the region and makes
the irradiance volume relearn for one sweep (a baked, frozen volume keeps its bake). The session
bumps it when a static destructible breaks.

**Overlay.** The stats window shows `Destruction: N chunks drawn | M generated models (X MB)`
while the renderer holds a generated model: chunk instances (mesh instances of generated
models) this frame, and the generated models' vertex and index memory. Counted by the renderer
itself; the session's chunk pool (alive but hidden pieces) is not visible from here.

### Measurements (2026-12-04)

`ENGINE_CHUNK_BENCH=600 engine_tests "[fracture][gpu]"`: headless 2560x1440, TAA, sun shadows,
SSAO, SSR, contact shadows; a floor, then 256 tumbling chunks (12 triangles each, outside part +
interior part) all moving every frame; M3 Pro, Release; two runs. "CPU" = `render()` without
its waits for a frame slot and the drawable (`last_cpu_record_ms()`).

| Scene | GPU avg | CPU avg |
| --- | --- | --- |
| floor only | 6.70-6.76 ms | 0.16-0.55 ms |
| intact wall (static) | 7.01-7.02 ms | 0.15-0.26 ms |
| 256 instances of one chunk (3 batches) | 7.06-7.08 ms | 0.19-0.48 ms |
| 256 different chunks (513 batches) | 7.07-7.12 ms | 0.62-1.27 ms |

256 different chunks cost the GPU about +0.05-0.1 ms over the intact wall (the extra indirect
draws are nearly free on the GPU) and the CPU about +0.5-1 ms of recording. Worst GPU frames
(8.4 ms) are the benchmark's own restart, where all 256 chunks jump back into the wall at once.
Uploading the 256-chunk model (one model, one vertex buffer, one BLAS) is part of the scene
upload; its textures are the source's.

### Draw buffers sized at the scene upload (2026-12-05)

The per-batch and per-object buffers are sized in `begin_scene_upload()`
(`reserve_scene_capacity()`), not on the first frame: the draw-argument ring for every batch of
the request (models x draw items x LODs, generated models included) plus
`SceneRenderAssets::reserve_batches` plus a quarter more (at least 256 batches); the instance,
cull-object and draw-entry rings for last frame's objects or the request's items (whichever is
larger), every chunk of every generated model visible at once, `reserve_objects` and 256 more;
and the commit's tables (batch info and order, `BatchTable`, CPU counts, occlusion tables, draw
statistics, level-of-detail state, `models_`, `model_slot_`). The commit and the frames after it
then allocate nothing for a scene that was just uploaded. Growth in the frame loop is still
logged ("... grows ... (allocates in the frame loop)") and counted by
`Renderer::frame_loop_growths()` (tests). examples/destruction (904 batches) used to log the
draw-argument ring growing to 128 KB on its first frame; now it is sized to 160 KB at the upload
(info line). Checked headless (2026-12-07): destruction (480 frames) and hello, collector,
effects, animation, terrain, ocean, vegetation, fluid (120 frames each) log no growth, warning or
error.

### Models added while a scene runs (run-time fracture)

For pieces computed on impact (engine-systems registers a generated model with
`AssetManager::add_generated_model` while the scene runs) the scene request carries
`SceneRenderAssets::models_only = true`: the committed scene with only its model list changed.
The same calls as a scene upload (`begin_scene_upload` / `update_scene_upload` /
`commit_scene_upload`; the Application already makes them), but:

- **Upload**: only the new models are staged (buffers through the staging ring on the background
  queue, within the per-frame budgets); no environment, terrain, vegetation, lightmap or sky-IBL
  work, no impostor bakes, no bottom-level build (see below). The frame keeps rendering the
  current models.
- **Commit** (`commit_models_only`): held models keep their index in `models_`; models the request
  no longer lists are released (`unload_model`; Metal command buffers retain what frames in flight
  read, so the memory goes when those finish) and leave an empty slot; new models fill empty slots
  or are appended (capacity reserved at the upload). Batches are rebuilt, the shadow cascade
  cache is kept; nothing else is reset (temporal histories, exposure, calibration, probes,
  particles, fluid, IBL), so the swap is invisible.
- **Residency**: `Renderer::has_model(RenderModelId id, std::uint64_t version)` is true from the
  frame of the commit (the same frame the Application calls `GameSession::render_assets_uploaded()`)
  while the renderer holds that model at that version; its instances are drawn in that frame.
  Measured in `tests/rendering/ChunkRenderGpuTests.cpp` (a 256-chunk, 3072-triangle model, frames
  paced at 60 Hz, 25 runs): resident after 1 frame (17.5-20.4 ms after `begin_scene_upload`).
  With the bottom-level build it took 2-8 frames (the build on the background queue competes with
  the frames), so models-only uploads skip it.
- **Ray tracing**: models swapped in this way are not in the traced scene (probes, lightmap bake)
  until the next full commit (`GpuModel::rt_committed`); fracture pieces never are anyway (they
  select a mesh). A released model that the traced scene's top level still lists keeps its bottom
  level until the next `commit_probes()`.
- **Fallback**: if the environment or the lightmaps differ from the committed ones, or the request
  replaces a full upload in progress, it is uploaded as a full scene request (logged).
- **Headroom**: `SceneRenderAssets::reserve_batches` / `reserve_objects` (what run-time fractures
  may add: pieces x 2 parts x LODs, pieces visible at once) are reserved at the scene's upload, so a
  model added mid-scene grows nothing in the frame loop; the default headroom (256 batches, 256
  objects) covers four 32-piece fractures.

The GPU test adds the model after the first frames, checks residency within 3 paced frames, that
the pieces are drawn with the source's shared texture, releases it mid-scene, adds it again (new
version, into the freed slot) and checks `frame_loop_growths()` did not change.

### Hitch around the detonation (2026-12-07)

Reported: a ~30 ms frame (a missed vsync) 2-5 s after start in a windowed run of
examples/destruction. Measured headless only, 2560x1440, TAA, with `ENGINE_FRAME_LOG` on a copy of
the example with `demo` true (fire at 1 s, the ball breaks a wall at frame ~84, 7 objects / 256
pieces detonate at frame 121, restore at frame 361), 480 frames. "Unpaced": frames as fast as the
GPU allows (interval = throughput); "60 Hz": `ENGINE_HEADLESS_HZ=60` (the GPU idles between frames
as with a display, so its clock governor lowers clocks). Record = `render()` without its waits;
outside = main thread between two `render()` calls (scene, scripts, physics). Before = ee494a3
(with the frame log added); after = this branch. Runs were taken only while no other engine
process ran.

| Run | Frames 121-123 (detonation): interval / record / outside / GPU | Worst frame of the run (frame: interval, GPU, top pass) |
| --- | --- | --- |
| Before, unpaced (2026-12-05) | 6.0-7.2 / 2.5-3.2 / 1.0-2.6 / 8.1-8.3 ms | f179: 62.9 ms interval, outside 62 ms (main thread descheduled; load average 36) |
| After, unpaced, 5 runs | 5.2-5.7 / 0.8-1.7 / 0.3-1.5 / 7.4-7.5 ms (quiet run) | quiet run: 5.7 ms interval, 7.9 ms GPU median, nothing above 7.5 ms near the detonation |
| Before, 60 Hz (battery, Low Power Mode) | 16.67 / 0.6-0.8 / 16.0-16.4 / 13.1-13.5 ms (TAA 3.5 at low clock) | f49: 19.1 ms (outside 18.7, before any event); GPU f400 49.8 ms (forward 26 ms, after the restore: another GPU client) |
| After, 60 Hz, 2 runs | 16.67 / 1.5-2.2 / 14.8-17.3 / 8.2-9.6 ms | f236: 16.7 / 17.1 ms interval; GPU worst 11.8 / 14.9 ms (TAA 2.2 / 5.6) |
| After, unpaced, + light probe volume and reflection probe | 5.8-6.2 / 0.9-1.1 / 0.5-1.1 / 8.1-8.2 ms | 7.5 ms interval, 9.9 ms GPU; the recapture after the break is spread over frames 127-128 (probe capture 1.1-1.4 ms each) |

Per-second worst GPU time at 60 Hz, interleaved A/B with the same binary pairs: before 9-13 ms,
after 11-13 ms; no hitch line (frame > 25 ms) in either. Screenshots of the example (120 frames)
and of the demo (300 frames, pieces on the ground) are identical before and after (largest
difference 8 levels in one pixel, the same as between two runs of one binary).

What this shows:

- **Nothing in the renderer makes a frame miss the budget at the fracture or the detonation**,
  before or after: no upload, no acceleration-structure rebuild (pieces never enter the traced
  scene, the top level is rebuilt every frame anyway), no buffer growth (the draw buffers are sized
  at the upload now, "Draw buffers sized at the scene upload"), and the probe recapture is already
  spread over frames. The detonation adds ~0.1 ms GPU (shadow draws of 256 pieces) and ~0.5-1 ms
  CPU for 2-3 frames (recording ~1450 shadow and ~500 forward indirect draws, physics of 256 new
  bodies). Recording on those frames took 0.6-3.2 ms across all runs, before and after; the
  spread follows the machine's state (the steady record time moves with it), not the code, so no
  improvement is claimed there.
- **Slow frames measured headless come from other GPU work on the machine.** In runs taken while
  the GPU was shared (other sessions' tests and a virtual machine), every pass took 2-3x longer
  (shadows, the frame's first pass, 8-11 ms instead of 2.3; GPU 24-36 ms instead of 7.5-9) for
  whole seconds regardless of what the scene did, with the same binary that ran at 7.5 ms minutes
  later. In a window, the window server and other apps compete for the GPU the same way.
- **Not reproducible headless, so most likely presentation**: the automatic present rate ("Present
  rate") starts at 60 Hz and, 1.5 s grace + 2 s dwell after the scene swap, raises to 120 Hz when a
  full second fits 6.25 ms of GPU time (the destruction scene costs ~5.5-6 ms before the
  detonation), or probes 120 Hz after 5 s. A detonation shortly after a raise adds ~1 ms and may
  push frames over the 8.33 ms budget until the pacer drops back. Both fall in the reported 2-5 s
  window. The play-session checks below decide it.

#### Follow-up (2026-12-10): swap latency, deadline, hitch

M4 Pro, 120 Hz display, AC power, Release, examples/destruction copied to a scratch folder with
`demo` true (ball at 1 s breaks `wall_west`, detonation of the other 6 objects at 2 s, restore at
6 s); `ENGINE_FRAME_LOG` on every run; no other engine process or build running. Headless runs:
`--headless` (2560x1440), `ENGINE_HEADLESS_HZ=60|120|45|40|30` with `--fixed-dt` matching the rate
(simulation time = wall time, as in a window), or unpaced (simulation time 1/60 s per frame, frames ~3.4 ms).
Variants: the example as shipped (2 walls with `impact_fracture`), none, all 7.

**Crash found and fixed.** Headless at 60 Hz the demo crashed (SIGSEGV in `read_gpu_draw_stats`)
at the second run-time model in 10 of 10 runs (2 of 10 at 120 Hz): the models-only upload resizes
the draw-argument ring in `reserve_scene_capacity()` while the old batches keep rendering until the
commit, and the statistics readback of a frame slot recorded before the resize pointed into the
freed ring. The resize now drops those pointers. 0 crashes in the 100+ runs since.

**Swap latency** (hit to the frame that draws the run-time pieces; "steps" = 60 Hz fixed steps;
from the "broke around the impact" / "missed the deadline" log lines):

| Pacing | Scene | Swaps | Frames | Steps | Wall clock | Fallbacks (deadline 4) |
| --- | --- | --- | --- | --- | --- | --- |
| 60 Hz, 10 runs | 2 impact walls | 20 | 4 | 3 | 49.9-50.6 ms | 0 |
| 60 Hz, 5 runs | all 7 impact | 35 | 4 | 3 | 50.0-50.4 ms | 0 |
| 60 Hz + GPU competitor, 5 runs | 2 impact walls | 10 | 4 | 3 | 49.9-50.6 ms | 0 |
| 120 Hz, 10 runs | 2 impact walls | 20 | 4 (9 once) | 1-2 (4 once) | 24.9-26.1 ms (66.6 once) | 0 |
| 120 Hz, 5 runs | all 7 impact | 35 | 4 | 1-2 | 24.9-25.5 ms | 0 |
| 45 Hz, 5 runs | 2 impact walls | 10 | 4 | 4 | 66.7-67.1 ms | 0 (no margin left) |
| 40 Hz, 5 runs | 2 impact walls | 0 | - | 5 | - | 10 of 10 |
| unpaced, 10 runs | 2 impact walls | 15 | 4-5 | 3-4 (5) | 9.4-14.3 ms | 5 of 20 (the detonation's wall at 5) |
| Vulkan 60 Hz / 120 Hz, 3 runs each | 2 impact walls | 6 / 6 | 4 / 4 | 3 / 1-2 | 49.8-50.5 / 24.9-26.0 ms | 0 |

The latency is **frame-bound**: the worker cut (4-10 ms) is ready the next frame, the generated
model finishes on the job system and is requested the frame after, the models-only upload is
resident one frame later, and the swap happens in that frame: 4 frames at every rate. In fixed steps
that is 4 at 45 Hz, 3 at 60 Hz and 1-2 at 120 Hz, so the former deadline of 4 steps left no margin at
45 Hz, one step at 60 Hz (one late frame or the 5-frame detonation case falls back) and failed every
hit at 40 Hz. **Deadline now 6 steps (100 ms of simulation time)**: verified headless, unpaced 0 fallbacks
in 20 (swaps at 4-7 frames, 3-6 steps), 45 Hz 0 of 10, 40 Hz 0 of 10 (5 steps, 74-77 ms), 30 Hz half
fall back (6 steps, 101-104 ms: the intended limit; below ~40 fps the load-time pieces break at once
instead of a hit that visibly waits). Steps rather than frames: they are simulation time, so the bound
on the visible delay is the same at every refresh rate; the effect plays at the hit and covers the
50 ms (60 Hz) / 25 ms (120 Hz) typical wait.

**Hitch.** Late frames (interval over 1.5 periods) per configuration, headless paced: 60 Hz 3 in 10
runs with impact and 3 in 10 without; 120 Hz 7 and 42 (the latter clustered in two runs while the
machine was busy); none within -100..+500 ms of the detonation in any paced run. Every one of them
is main-thread time outside `render()` (`outside_ms` 12-43 ms against 16 ms of pacing sleep,
`record_ms` 0.3-2.5, GPU 3.5-12 ms), at random times (before the hit, after the restore) with and
without `impact_fracture`, so they are the thread waking late (scheduling), not destruction work.
GPU around the detonation: 60 Hz 3.4-13 ms (clock-dependent), 120 Hz 4-9 ms; the detonation frame
costs +2-3 ms unpaced. With a GPU competitor (a second headless engine at 3840x2160, unpaced) the
120 Hz GPU time rises from 5.7 to 7.3 ms median, p99 7.0 to 10.0 ms: over the 8.33 ms budget, so in
a window contention shows as 8.3/16.7 ms alternation at 120 Hz, not a single 30 ms frame.

Present rate: inactive headless, so its decisions were replayed offline: `PresentPacer` (auto,
120 Hz display, start 60 Hz) fed with the GPU times of the 60 Hz paced run while at 60 Hz and of the
120 Hz paced run while at 120 Hz, 15 run pairs. At 60 Hz the GPU clocks down and takes 5-13 ms,
above the 6.25 ms raise threshold, so it **never raises directly**; it probes 120 Hz 5 s after the
grace and the probe passes, every time. Three visible windowed runs taken before test runs went
headless-only (auto, `--foreground`) agree: 60 Hz with every frame on screen at 16.67 ms through
the hit and the detonation (swaps 3 steps / 4 frames, 49.8-52.6 ms), the probe at ~6 s, "120 Hz
holds", only the switch frame itself at 16.7 ms; elsewhere one 25 ms and one 41.7 ms on-screen
frame (that one: 39.7 ms main thread outside `render()`, 2.3 s after the detonation, no rate
change). So in this timeline neither the raise nor the probe coincides with the detonation, and
the slow frames seen are main-thread stalls. Not settled headless: whether a hand-fired detonation
during the probe (~5-6 s after start) or with the GPU shared looks bad on screen.

Play-session checks (a real window; needs someone at the machine): with `ENGINE_FRAME_LOG` the log
now has `present_hz` and `onscreen_ms`, so an on-screen hitch shows as `onscreen_ms` over 1.5x
`1000 / present_hz`. In a scratch copy of the example with `demo` true:

    ENGINE_FRAME_LOG=auto.csv  build/Release/engine/engine <copy> --foreground --frames 1000 --mute
    ENGINE_PRESENT_RATE=60 ENGINE_FRAME_LOG=fixed60.csv build/Release/engine/engine <copy> --foreground --frames 540 --mute
    ENGINE_PRESENT_RATE=display ENGINE_FRAME_LOG=fixed120.csv build/Release/engine/engine <copy> --foreground --frames 1080 --mute

Keep the window in front for the whole run (a covered window shows `onscreen_ms` -1). Look for
`onscreen_ms` spikes around the detonation (frame ~121 at 60 Hz, ~241 at 120 Hz) and around the
"Present rate: trying 120 Hz" line; for each, `outside_ms` / `record_ms` / `gpu_ms` say main thread,
recording or GPU. Without `demo` (interactive, Space fires, E detonates), detonate during the
probe at 5-6 s as well. On screen, check that the side walls break into the smaller run-time pieces
around the hit (a log line "broke around the impact", not "missed the deadline").

## Reference measurements (Phase 6a)

MacBook Pro M3 Pro **on battery, Low Power Mode on (display at 60 Hz)**, Release, 2560x1440
output and internal resolution, TAA, vsync, overlay off; 10 s Tracy capture after load
(`measure.sh` in the session scratch directory). The machine was shared: another agent's
builds and a virtual machine (200-500% CPU, load average 6-43) ran during these runs, which
shows in the p99 and max intervals of every configuration, the baseline included.
"All" = the scratch scenes `sponza_atmo` / `collector_atmo`: `"sky": "atmosphere"`, fog
density 0.012, anisotropy 0.6, a 100000 lux sun at 55 degrees, SSR on.

| Scene, features | GPU median | Interval mean / p99 / max | shadows | depth | SSAO | forward | TAA | bloom | output | volumetrics | SSR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Sponza, baseline (before Phase 6a) | 12.9-13.9 ms | 16.7-17.1 / 17.6-33.6 / 18-107 ms | 2.6-3.4 | 0.4 | 2.5-2.7 | 3.0-3.7 | 2.2 | 0.7 | 0.7 | - | - |
| Sponza, render graph only (SSR off) | 13.47 | 16.78 / 20.3 / 46.8 | 3.18 | 0.38 | 2.54 | 3.50 | 2.20 | 0.74 | 0.69 | - | - |
| Sponza, SSR (default) | 13.9-14.3 | 16.7-17.0 / 17.4-33.6 / 18-51 | 2.1-2.3 | 0.3-0.5 | 1.5-2.8 | 2.3-2.9 | 1.3-1.7 | 0.5-0.8 | 0.4-0.5 | - | 3.7-4.8 |
| Sponza, all | 13.42 | 16.93 / 32.5 / 53.3 | 2.32 | 0.36 | 2.63 | 2.39 | 2.03 | 0.68 | 0.65 | 0.62 | 1.50 |
| Collector, SSR off | 13.06 | 17.00 / 37.5 / 83.2 | 2.80 | 0.45 | 3.05 | 3.26 | 2.17 | 0.72 | 0.69 | - | - |
| Collector, SSR (default) | 14.10 | 16.67 / 20.1 / 21.0 | 1.85 | 0.25 | 1.78 | 2.85 | 1.80 | 0.59 | 0.55 | - | 4.42 |
| Collector, all | 13.76 | 16.78 / 26.4 / 83.6 | 2.13 | 0.29 | 3.75 | 2.06 | 1.49 | 0.64 | 0.43 | 0.87 | 1.69 |

Reading these: in Low Power Mode the GPU clock governor lowers clocks until the frame just
fits the 16.7 ms interval, so the GPU median sits at 13-14 ms whatever the load and the
per-pass times move together (adding SSR made shadows, TAA and output "faster"). They show
that every configuration fits the 60 Hz budget at these lowered clocks; they are not costs at
full clock. Two further effects: with SSR on, the forward pass stores four targets and the
stage-boundary timestamps charge part of that store to the next timed pass (SSR), and the
SSR group with a roughness cutoff of 0.05 (almost nothing traced) still read 3.45 ms, so most
of that group is the fixed cost of its seven small passes and the forward pass's extra
stores at low clock, not the tracing (cutoff 0.5: 2.4 ms; 0.8: 3.7-4.8 ms). Uncapped numbers
on AC power at full clock (the Phase 3b method) were not possible in this session (battery).
GPU memory at load: 264 MB (238.8 MB before; + fog and SSR history volumes, the sky IBL
slots and LUTs). Transient memory with everything on: 72-80 MB in the graph's heap.

Defaults chosen: SSR on (TAA or upscaler only), max roughness 0.8, intensity 1; volumetric
fog on but only where a scene sets `fog.density` (none of the examples do yet); the
atmosphere only with `"sky": "atmosphere"`; render-graph aliasing on. Everything fits the
budget in these runs; if SSR's cost at full clock turns out high, the first lever is the
cutoff (`ENGINE_SSR_MAX_ROUGHNESS`, overlay).

Render-graph port (A/B against a build of the commit before it, interleaved, same
conditions): GPU median 13.37 / 13.90 ms before, 13.50 / 13.58 ms after; per pass within
0.05 ms; no frame above 32 ms in either. Aliasing on or off: no difference measurable.

## GPU-driven rendering (Phase 6b)

`DrawBatching.h` (pure, tested), `RendererDraws.cpp`, `shaders/gpu_cull.slang`,
`shaders/cull_hiz.slang`, `shaders/include/instancing.slang`.

**Instancing.** Every scene draw is an instanced draw of a *batch* = (model, draw item, LOD):
same buffers, index range, material and pipeline. A *cull object* is one draw item of one
instance. Per frame the CPU writes, into per-frame-in-flight Upload rings: the `InstanceData`
of every instance (structured buffer, storage slot 8), and the batch layout (`BatchTable`:
objects counted per batch, ranges laid out in pipeline/model/material order). Each draw reads
its instances through a *visible-entry list* (slot 9): entry = instance | LOD << 24; the
draw's first instance is where the batch's entries start (`SV_InstanceID +
SV_StartInstanceLocation` in Slang: Metal `instance_id - base_instance + base_instance`,
Vulkan `InstanceIndex`). The per-instance 256-byte uniform slot and per-instance draw are gone.

**Draw sets.** Lists and arguments exist per pass: 0 depth prepass (phase 1), 1 depth prepass
phase 2, 2 forward, 3..6 shadow cascades. An object reserves one slot in every batch it may be
drawn with (camera LOD and per-cascade shadow LODs).

**GPU culling (default; overlay "GPU culling", `ENGINE_GPU_CULLING=0` for the CPU fallback).**
The CPU writes the cull objects (world bounds, entry, batch word) and the indirect arguments
(`DrawIndexedIndirectArgs`, instance count 0). Two-phase occlusion culling:

1. `GPU culling (phase 1)` (compute, before the shadows): frustum test; objects visible last
   frame (persistent GpuOnly visibility buffer) go to set 0; casters overlapping each cascade
   rendered this frame go to 3 + c (same light-space test as `cascade_overlaps`). Atomic
   increment of the batch's instance count, entry written at first_instance + slot.
2. Shadows, depth prepass (set 0).
3. `Hi-Z (culling)`: min-depth (reverse Z: farthest) pyramid of this frame's phase-1 depth, one
   dispatch per level, level 0 = floor(size / 2), odd remainders folded into the last cell so
   every pixel is covered at every level (`tests/rendering/DrawBatchingTests.cpp` checks this).
4. `GPU culling (phase 2)`: frustum + Hi-Z test (8 projected corners, 1 px margin for jitter,
   lowest level where the rectangle spans 2x2 texels, too-large rectangles pass). Set 2 =
   drawn in phase 1 or visible now; set 1 = visible now but not drawn in phase 1; the result is
   next frame's visibility. Newly visible objects (fast turns, disocclusion) are drawn in the
   same frame, so there are no holes (checked with a 240 deg/s turn in the stress scene).
5. Depth prepass phase 2 (set 1, depth loaded), then forward draws set 2.

Shadows are frustum (cascade) culled only. Overlay counts in GPU mode are read back from the
arguments of the frame that last used the slot (3 frames old). `ENGINE_OCCLUSION=0` turns off
phase 2 (forward then draws set 0).

**CPU fallback** (`gpu_culling` off): the same batches, lists and shaders; the CPU does the
frustum and cascade tests, writes the entries and records `draw_indexed` with its counts
(only non-empty batches).

**Recording cost.** GPU mode records one indirect draw per non-empty batch per set, whatever
the culling result (Metal has no draw count without indirect command buffers, and the
per-batch material binding needs a draw boundary). Metal: `drawIndexedPrimitives:...
indirectBuffer:indirectBufferOffset:` per batch. **Vulkan mapping:** storage buffers =
`STORAGE_BUFFER` push descriptors at binding 64 + slot; `draw_indexed_indirect` =
`vkCmdDrawIndexedIndirect`; consecutive batches that share pipeline, buffers and material can
become one `vkCmdDrawIndexedIndirectCount` (with bindless materials, all batches of a pipeline
can); `buffer_barrier` = `VkBufferMemoryBarrier2` (COMPUTE_SHADER SHADER_WRITE ->
DRAW_INDIRECT INDIRECT_COMMAND_READ | VERTEX_SHADER SHADER_READ; the calls are already in
`record_cull_phase1/2`); `SV_StartInstanceLocation` needs `shaderDrawParameters` (core 1.1);
the visibility buffer is device local. Metal tracks all of these hazards itself.

## Skinning (Phase 8)

`Skinning.h` (pure, tested), `RendererDraws.cpp` (bottom), `skinVertices` in
`shaders/skinning.slang`, the vertex fetch in `shaders/include/instancing.slang`. The CPU side
(clips, state machines, palettes, posed bounds) is `engine/animation/`; the boundary is
`anim::SkinningFrame` (`animation/SkinningFrame.h`), handed over as `RenderWorld::skinning`
(the application sets it after `GameSession::build_render_world`).

**Upload.** A model whose `ModelData::skin_vertices` is non-empty gets a second buffer, the
skin weights (24 bytes per vertex: 4 x uint16 joints already in palette indices, 4 x float
weights), and its vertex buffer becomes a storage buffer too. `skinned_vertex_range()`
records the vertex range spanned by the skinned primitives (`ModelPrimitive::skin >= 0`) and
the palette size their non-zero weights reference. Draw items of skinned primitives are
marked `skinned`; per model and per glTF mesh the bounds of the unskinned items are kept
apart (`StaticBounds`).

**Per frame** (`resolve_instances`): an instance is skinned when its `SkinRange` has
`count > 0`, its model has skinning data, the selection (whole model or `mesh_renderer.mesh`)
has a skinned item, and `skin_range_usable()` holds: both palettes contain
`[offset, offset + count)` and the GPU mesh's palette size is at most `count`. That last test
is the hot-reload guard: while the GPU copy of a reloaded model is still the older version
with a larger palette, the instance is drawn unskinned (bind pose) and a warning is logged
once, until the sizes agree. Each skinned instance gets a job (its place in the skinned
vertex buffer, palette offset and count) and `InstanceData::skin` = (base - first vertex,
first vertex, end vertex, 1).

**The pass.** Both palettes (this frame's matrices, then last frame's, copied once per frame
into an Upload ring) are bound as one structured buffer. One dispatch per model (up to 64
instances: x = vertex of the model's skinned range, y = instance) computes per vertex

    M  = sum_k w_k * palette[offset + j_k]           (bind space -> model space)
    Mp = sum_k w_k * previous[offset + j_k]
    position = M * p, previous position = Mp * p, normal / tangent = normalize(M * n / t)

with joint indices clamped below the instance's palette count (never past `count`), zero
weights passing the vertex through (unskinned primitives inside the range), and writes three
float4 per vertex (position + previous x, previous yz + normal xy, normal z + tangent xyz) into
this frame's skinned vertex buffer.

**Morph targets.** A skinned model with `ModelData::morph_vertices` gets two more storage
buffers: per vertex (first delta, delta count | weight base << 8) and the deltas (36 bytes:
position, normal, tangent; one per target that moves the vertex). Animated nodes and meshes
with morph targets but no skin come from the loader as rigid one-joint skins, so they go
through the same pass. Each job carries `morph_offset`, the instance's first weight in
`SkinningFrame::morph_weights` (or ~0); this frame's and last frame's weights are copied into
the palette ring after the matrices and bound at slot 11 (vertex ranges slot 8, deltas slot
10; dummies when the model has none). The shader adds `sum(weight * delta)` to position,
normal and tangent before the palette, once with this frame's weights and palette and once
with last frame's for the previous position, so motion vectors include the morph.

With GPU culling (the default) the dispatches run in
culling phase 1's compute encoder, right after the cull dispatch; with CPU culling they are a
pass of their own, `Skinning` (timing group "skinning").

Why not an encoder of its own with GPU culling: such an encoder depends on nothing from the
previous frame (binding an unused buffer does not count; Metal tracks what the pipeline
uses), so Metal starts it while earlier frames are still running. The work is the same, but
the frame's GPU time (command buffer start to end), the overlay's GPU graph and the upload
budget then count that overlap: Sponza + 1 Fox measured 26 ms per frame instead of 12 for an
unchanged GPU busy time. Culling phase 1 waits for the previous frame's draws (it rewrites
the argument and entry rings they read), and skinning inherits that order. (CPU culling
already shows the same span inflation without any skinned model: its first pass, the shadow
map, does not wait either.)

**Draws.** Every scene vertex shader (`pbr.slang` vertexMain: prepass and forward;
`shadow.slang`: cascades and the particle occlusion map) checks `InstanceData::skin`: for a
skinned instance and a vertex index (`SV_VertexID`; scene draws have vertex offset 0) in the
range it reads the posed vertex from storage slot 10 instead of the vertex attributes. So
skinned and unskinned instances of one model stay in one instanced batch, and every pass sees
the same pose. The motion vector uses the previous pose with `previous_world`, so TAA
reprojects moving limbs. Everything screen-space (SSAO, contact shadows, SSR, Hi-Z) follows
from the depth and normals.

**Bounds.** The instance box of a skinned instance is the posed box (`SkinRange::bounds_min/max`,
model space, times the world matrix) united with the static bounds of its unskinned items;
with several items, skinned items are culled with the posed box. This box feeds frustum,
cascade and Hi-Z occlusion culling (CPU objects and GPU cull objects), the shadow depth
range and the LOD distance. Skinned primitives use the same LOD selection (see "Skinned LODs").

**Memory, no allocation.** One skinned vertex buffer per frame in flight (48 bytes per vertex),
not regions of one buffer: Metal tracks hazards and Vulkan barriers act per buffer, so a
shared buffer would make each frame's skinning wait for the previous frame's draws. At scene
commit the buffers are sized for 16 instances of every skinned model (and the palette ring
for their matrices). The renderer does not know at upload how many instances a scene will
skin; more skinned vertices or matrices in one frame than ever before grow them (x2,
logged, like the instance ring), which happens once for a scene with more than 16 copies of a
character, on its first frame. The job list keeps its capacity (`push_logged`).

**Vulkan mapping.** Storage buffers at binding 64 + slot (9 output, 13 source vertices, 14
weights, 15 palettes, 8 morph vertex ranges, 10 morph deltas, 11 morph weights; 10 in the draw
shaders), `b1` for the dispatch uniforms. The calls are
already in place: `buffer_barrier` on the frame's skinned buffer ShaderRead -> ShaderWrite
before the dispatches and ShaderWrite -> ShaderRead after them (COMPUTE_SHADER SHADER_WRITE ->
VERTEX_SHADER SHADER_READ). `SV_VertexID` of an indexed draw is `VertexIndex` (index + vertex
offset), the same as Metal's `vertex_id`.

**Measured** (M3 Pro, Release, headless 2560 x 1440 TAA, Sponza with the Fox, 900 frames,
mean of five 1-second GPU timestamp summaries; "static" = the same Foxes without an animator,
drawn in bind pose):

| | GPU busy (ms) | culling + skinning (ms) | shadows (ms) | forward (ms) | frame span (ms) |
|---|---|---|---|---|---|
| 1 Fox static / animated | 9.08 / 9.04 | 0.198 / 0.260 | 3.15 / 3.09 | 1.91 / 1.91 | 11.89 / 11.83 |
| 50 Foxes static / animated (86,400 skinned vertices) | 9.28 / 9.50 | 0.198 / 0.294 | 3.17 / 3.27 | 1.83 / 1.86 | 12.07 / 12.46 |

The skinning dispatches cost about 0.06 ms (1 Fox) and 0.1 ms (50 Foxes); the whole frame
about 0.2 ms more with 50 animated Foxes (the dispatches plus the vertex fetch in the
prepass, the shadow cascades and the forward pass). With CPU culling the separate pass
measures 0.13 ms for 50 Foxes. Buffers for 50 Foxes: 3 x 5.3 MB skinned vertices, 150 KB of
palettes per frame.

Morph targets and many instances (M4 Pro, Release, headless 2560 x 1440 TAA): the animation
example with 101 skinned Foxes and 100 morphing AnimatedMorphCubes measures 0.18 ms (Metal) and
0.08 ms (Vulkan) for culling + skinning + morphing, frame 6.2 / 5.7 ms.

**Skinned LODs.** `MeshLod.cpp` simplifies skinned primitives too: the attribute metric gets the
vertex's weighted joint position (so vertices that different bones move are not merged), and
the simplified levels index the same vertices, so the skin weights and morph ranges stay valid.

**Not done.** A model whose palette size is unchanged by a hot reload but whose joint
order changed is skinned with the new palettes against the old weights for the frames until
its upload commits. Per-item posed boxes (one box per instance covers all its skinned items).

## Level of detail (Phase 6b)

Generated at asset load on the job system (`engine/assets/MeshLod.h`, meshoptimizer 1.3,
MIT): per primitive, LOD 0 is reordered for the vertex cache, up to 3 coarser levels are
simplified from it (`meshopt_simplifyWithAttributes`, position + normal + UV, borders locked
so neighbouring primitives keep shared edges, ~50% per level, a level that saves < 20% is
dropped, primitives < 64 triangles get none), each cache-optimized, and the primitive's
vertices are reordered for fetch locality over all levels. Each level keeps its geometric
error (model units). Sponza: 78 of 103 primitives get LODs (+215k triangles of index data);
the bottle 4510 -> ~2250/1130/560. Collision meshes still use LOD 0.

Selection (`select_lod`, per cull object, on the CPU): the coarsest level whose error x
instance scale, projected at the distance to the object's bounds, is at most
`2^lod_bias` output pixels (main.json `render.lod_bias`, overlay "LOD bias",
`ENGINE_LOD_BIAS`). Hysteresis 0.25: refine as soon as the current level exceeds the
threshold, coarsen only below 0.75 x threshold, so objects at a boundary do not flip. With a
1 px threshold transitions are below the pixel and TAA, so the dithered cross-fade below is off by
default (no popping seen at the default bias); it matters with a coarser `lod_bias`. Shadow casters use per cascade the coarsest level whose
error is below half a shadow texel, never finer than the camera's (no distance dependence,
so no hysteresis needed). Debug view "Level of detail" (10): white 0, green 1, yellow 2, red 3.

**Dithered cross-fade** (`LodCrossFade.h`, `shaders/include/lod_dither.slang`; main.json
`render.lod_crossfade`, overlay "LOD cross-fade", `ENGINE_LOD_CROSSFADE=0|1`; on in the medium and
high render quality since 2026-12-15, off before and in low). When an
object's level changes, the old level stays as a second cull object (appended after the others, so
object indices, which key the hysteresis state, do not move) for 15 frames. The two copies carry
the fade in their visible-list entries (bits 26..29: frames since the change, bit 30: outgoing;
the LOD field is bits 24..25) and draw complementary 4 x 4 Bayer screen-door masks: the new level
keeps the pixels whose threshold is below t, the old one the rest, so every pixel has exactly one
of them. Only batches with a fade this frame use the dithering pipelines (a depth prepass with a
fragment stage that discards, and the same for the shadow maps); the forward pass needs nothing
(its depth Equal test only passes where the prepass kept the fragment). On screen the mask moves
through the 16 offsets of the tile, one per frame (`frame.debug.w`), so TAA averages it into a
blend; shadow maps use the masks unshifted, so the shadow does not shimmer, and a shadow caster's
old and new levels fade together with the camera's (consistent shadows). Cost: Sponza with a dolly
camera (fades in ~40% of frames, up to 6 objects at once), 2560x1440: not measurable against the
machine's noise (GPU frame 7-11 ms either way). Tests: `tests/rendering/LodCrossFadeTests.cpp`
(fade state, entry packing, complementary masks with exact t / 16 coverage at every phase, each
pixel incoming in t of 16 frames).

## Shadows (Phase 6b)

- **Cascade cache:** cascades 0 and 1 render every frame, cascades 2 and 3 on alternate frames
  (one of them each frame, so the cost stays even). A cascade that is not rendered keeps the
  matrix its map was made with (radius x 1.06 for those cascades, so the moving view slice stays
  inside); the shadow map now starts each frame in ShaderRead. Invalidated (all four rendered)
  on setting changes, resize, warm-up and when shadows were off. Overlay "Cache far cascades",
  `ENGINE_SHADOW_CACHE=0`. Moving casters in the far cascades update at 30 Hz.
- **Contact shadows** (`contact_shadows.slang`, after the depth prepass, internal resolution,
  R16F): 12-step ray toward the sun through the depth buffer, 0.2 m (scaled 0.5-2x with
  distance), occluder thickness 0.15 m, dithered per pixel and frame for TAA; the forward
  pass multiplies the sun's shadow by it. Overlay toggle and length/thickness,
  `ENGINE_CONTACT_SHADOWS=0`, debug view 11.
- Point/spot light shadows: not done.

## Reference measurements (Phase 6b)

MacBook Pro M3 Pro **on battery, Low Power Mode on (60 Hz)**, Release, 2560x1440, TAA, vsync,
overlay off, 10 s Tracy capture after 8 s (`phase6b/measure.sh` in the session scratch). A
Virtualization VM used ~200% CPU; load average 5-9. Baseline = build of 206b08e. Stress scene
= Sponza + 2000 WaterBottles in a 40x5x10 grid (scratch Lua spawner), camera in the arcade.
In Low Power Mode the GPU clock governor lowers clocks until the frame just fits 16.7 ms, so
GPU medians sit at 13-14 ms whenever the frame fits; per-pass times compare only roughly.

| Scene | Interval mean / p99 / max | GPU median | shadows | depth | forward | culling | contact | CPU "Record scene" mean / max | Draws main (instances) / shadow (instances) |
|---|---|---|---|---|---|---|---|---|---|
| Sponza, baseline | 16.67 / 17.83 / 17.99 | 13.65 | 2.12 | 0.26 | 2.91 | - | - | 0.92 / 3.17 | ~75 / ~227 (one per item) |
| Sponza, 6b (GPU + occlusion) | 16.67 / 17.58 / 19.41 | 14.02 | 0.96 | 0.24 | 2.59 | 0.29 | 2.19 | 1.06 / 3.64 | 75 (75) / 227 (227) |
| Stress, baseline | 20.53 / 34.77 / 41.03 | 24.89 | 11.40 | 2.77 | 4.92 | - | - | 3.45 / 6.30 | ~2000+ per view |
| Stress, 6b GPU + occlusion | 16.75 / 18.05 / 49.1 (one spike) | 14.07 | 2.46 | 0.28 | 2.16 | 0.58 | 1.98 | 1.21 / 2.33 | 81 (898) / 284 (5141) |
| Stress, 6b CPU fallback | 16.67 / 17.72 / 18.46 | 13.00 | 3.06 | 0.59 | 2.20 | - | 1.06 | 1.02 / 1.76 | 92 (1923) / 284 (5140) |

Reading these: the stress scene went from missing 60 Hz (baseline p99 35 ms, GPU 25 ms, shadows
11 ms from ~10M shadow triangles) to fitting it: per-cascade shadow LODs and the cascade cache
cut shadows ~4.5x, instancing cut CPU recording ~3x (3.45 -> 1.0-1.2 ms), occlusion culling
halves the main-view instances (1923 -> 898) and triangles (2.4M -> 1.25M). Sponza is one
instance of 103 items, so instancing cannot help there; GPU and CPU paths cost about the
same. Contact shadows cost 1-2.2 ms at these lowered clocks: the first lever if a scene runs
short (half resolution or 8 steps). Image vs baseline (Sponza, TAA): mean difference 0.12
levels, p99 3 levels; stress: 0.19 / 4 (LOD + contact shadows).

## Particles (Phase 6c)

Files: `ParticleEffect.h` (data model, pure helpers; no GPU types), `ParticleLibrary.h/.cpp`
(built-in effects), `ParticleSystem.h`, `ParticleSystem.cpp` (resources, registration),
`ParticleSystemFrame.cpp` (per frame), `RendererParticles.cpp` (renderer glue, top-down
occlusion map), `shaders/particle_sim.slang`, `particle_render.slang`,
`particle_textures.slang`, `shaders/include/particle_common.slang`. The effect files, the
`particles` scene component and the Lua API that fill `RenderWorld::effects` are documented in
`docs/effects.md`.

### Interface for the effect files, the scene component and Lua (engine-tooling)

Everything the scene runtime fills is plain data in `ParticleEffect.h` and `RenderWorld.h`:

- `fx::EffectDesc { name; std::vector<fx::EmitterDesc> emitters (<= 8); fx::LightDesc light; }`.
  `fx::EmitterDesc` = `ShapeDesc` (Point, Sphere, Hemisphere, Cone, Box, Disc; radius,
  thickness, cone angle, box half extents, offset), `SpawnDesc` (rate/s, bursts
  `{time, count, cycles (0 = forever), interval}`, duration, loop, start_delay,
  max_particles), `MotionDesc` (lifetime and speed ranges, local start velocity,
  inherit_velocity, gravity in g, world acceleration, drag 1/s, wind 0..1, curl-noise
  turbulence strength/frequency/speed), `AppearanceDesc` (start size/rotation/spin ranges in
  m and degrees; curves over normalized age: `color` (Gradient, linear, HDR allowed),
  `opacity`, `size` (x start size), `rotation` (degrees added), `emissive` (x
  `emissive_intensity` for unlit, x `emission` for lit); `color_variation`), `RenderDesc`
  (mode Billboard / Stretched / Ribbon; blend Additive / Alpha / Premultiplied;
  `fx::BuiltinTexture`; flipbook columns/rows/frames, frame_rate (0 = once over the
  lifetime), random_start, blend_frames; stretch; soft_fade and camera_fade in m; lighting
  Unlit / Lit with lit_wrap and lit_translucency; distortion; sort; draw_order),
  `RibbonDesc` (points/s, width, lifetime, min_distance), `CollisionDesc` (None, Depth,
  HeightMap; bounce, friction, kill, splash_emitter index + splash_count),
  `CameraVolumeDesc` (weather around the camera), `local_space`.
  Instance transform: shape positions, start velocities and offsets go through the
  instance's world matrix; particle sizes (and ribbon widths) are multiplied by its largest
  axis scale at spawn. World-space emitters (default) then leave particles where they are;
  a moving world-space emitter spreads its spawns along this frame's path. Local-space
  emitters carry their live particles with the instance every frame - position and velocity
  through `current * inverse(previous)` (move, rotate, scale), size by the ratio of the
  largest axis scales (`fx::local_space_follow`) - and spawn without the path spread.
  Curves: `fx::Curve::from({{t, v}, ...})` (<= 8 keys), `fx::Gradient::from({{t, {r,g,b}}, ...})`.
  Built-in flipbook textures (Smoke, Fire) always use their own 4 x 4 layout.
- `fx::builtin_effect(name)` / `fx::builtin_effect_names()`: fire, smoke, rain, snow, sparks,
  dust_motes, magic_orb, magic_impact, fracture, fracture_wood (Phase 11). A JSON file can start from one of these.
- Registration: `SceneRenderAssets::effects` (`RenderEffectAsset {id, name, version,
  shared_ptr<const fx::EffectDesc> desc}`), uploaded with the scene (commit_scene_upload
  writes the descriptions into a persistent table; unchanged (id, name, version, desc)
  entries keep their slots, changed ones get new slots and the old are freed after the
  frames in flight). Every effect an instance may reference must be listed: spawning at
  runtime then creates nothing (no pipeline, buffer or texture).
- Per frame: `RenderWorld::effects` (`RenderEffectInstance {id (stable, unique, != 0),
  effect, world, playing, play_generation (change = restart the timeline), rate_scale
  (rain/snow intensity), tint (rgb, a = opacity), intensity (emission and light), emit (extra
  particles this frame, Lua e:emit(n))}`) and `RenderWorld::wind`. An instance that
  disappears stops spawning; its particles live out their lifetime.
- `fx::effect_total_duration(desc)`: when a one-shot instance can be removed (CPU, no readback).
- `fx::advance_spawn`, `fx::flipbook_frame`, `fx::allocate_budgets`, `fx::bake`,
  `fx::local_space_follow` are the
  CPU halves of what the GPU does (unit tested in `tests/rendering/ParticleTests.cpp`).

### GPU simulation

One pool (default 262144 particles, 64 B each, 20 MB with the lists; `ENGINE_PARTICLE_POOL`),
a dead list, two alive lists (ping-pong), per emitter instance ("slot", up to 1024) a draw
range of the pool and an indirect draw (`DrawIndexedIndirectArgs`, a 6-index quad, one
instance per particle). Budgets: every slot asks for its `max_particles`; when the sum
exceeds the pool they are scaled down proportionally (`fx::allocate_budgets`); the GPU also
refuses spawns past a slot's budget or when the dead list is empty (counted as dropped).
Spawn counts are computed on the CPU (deterministic clocks; seeds from the spawn sequence),
so the GPU never decides how many particles an emitter makes. Per frame, each its own
compute pass: begin, emit (pop dead, init, append to the input list), arguments (the
simulate dispatch size; new RHI call `CommandList::dispatch_indirect`), simulate (age,
gravity, acceleration, drag, wind, curl noise; collision against this frame's depth or the
height map with bounce, friction, kill and queued splash requests; lighting of lit
emitters; survivors into the output list and their slot's draw range), splash (pops only:
no concurrent push/pop on the dead list), finish (draw arguments, per-slot counts,
statistics into a Readback buffer read 3 frames later), sort, ribbons. Nothing is allocated
and no pipeline is created per frame; per-frame data goes through two Upload rings
(emitter records, lists).

### Rendering and ordering

Graph: "Particle occlusion map" (after the shadows; only re-rendered when needed),
"Particle simulation" (after the depth prepass, reads depth, cascades, occlusion map),
then after the opaque scene and SSR composite: "Scene color copy (distortion)" and
"Particles" (HDR color, loaded; TAA reactive mask, cleared), then TAA / upscaling, bloom,
tone mapping. Particles are anti-aliased and upscaled with the scene, and their HDR values
feed bloom (emissive > 1).

- One blend state (One, OneMinusSrcAlpha) serves all modes: additive writes alpha 0, alpha
  and premultiplied write their coverage.
- Ordering: emitter instances are drawn far to near by instance origin (weather volumes
  last), `draw_order` within an effect; inside an alpha/premultiplied emitter the GPU sorts
  the draw range back to front (bitonic sort in threadgroup memory, up to 4096 particles per
  emitter; past that the rest is drawn unsorted). Additive emitters are never sorted.
  Chosen over weighted-blended OIT: smoke needs real back-to-front compositing to stay
  dense and lit, and emitters rarely exceed 4096 particles; OIT would also need two extra
  targets and a resolve every frame. There is no transparent geometry pass yet; when one
  exists, its objects must be sorted with the effect instances on the CPU (same key).
- Soft particles: the scene depth is sampled (no depth attachment), so the fade is also the
  depth test; near-camera fade too.
- Lit: per particle in the simulation (sun visibility through the cascades with two
  comparison taps, sky irradiance up/down/side, punctual lights), per pixel a sphere normal
  (or the smoke flipbook's normals) with wrap lighting and forward scattering. Effect
  lights (`fx::LightDesc`, flicker) are added to the frame's punctual lights while slots
  are free (8 lights in total).
- Fog: color x T + S of the integrated volume at the particle's depth (additive: x T only).
- Distortion (heat haze): emitters with `distortion` > 0 draw first and replace the scene
  behind them with a refracted copy (offsets from the smoke flipbook's normals).
- Ribbons: a ring of 64 points per ribbon emitter (up to 64 ribbons), added at a rate while
  the emitter moves, simulated like particles, drawn as 63 camera-facing segments.
- TAA: particles write no motion vectors; they write a reactive mask (max blend: 1.0 for
  stretched, 0.8 ribbons, 0.35 billboards, x coverage) that raises TAA's current-frame
  weight, so rain and sparks do not leave history trails. The temporal upscaler (MetalFX)
  does not get the mask yet.
- Weather: `CameraVolumeDesc` spawns anywhere in a box around the camera and wraps
  particles horizontally; `CollisionMode::HeightMap` kills (rain, with splashes) or rests
  (snow) particles at the top-down occlusion map: 1024^2 D16 over 64 m around the camera,
  orthographic from above, rendered with the shadow pipelines when an effect needs it and
  the camera moved 16 m from its centre, every ~10 s, or after a scene change.
- Built-in textures: generated by compute at init (two RGBA8 arrays with mips: flipbooks
  1024^2 x 2 = smoke (normals + density) and fire; sprites 256^2 x 7).

### Debug

Overlay: "Particles alive / pool | effects, emitters | dropped" (GPU counts 2-3 frames old),
GPU groups "particle sim" and "particles"; Rendering window: "Particles" (off: nothing
spawns or draws) and "Emitter gizmos" (shapes and weather volumes as lines; also
`ENGINE_PARTICLE_GIZMOS=1`). `ENGINE_PARTICLE_LOG=1` logs per-emitter GPU counts every 120
frames. `ENGINE_SUN_ELEVATION_OFFSET` / `ENGINE_SUN_AZIMUTH_OFFSET` (degrees) steer the sun.

GPU timing: the simulation is timed on its "finish" pass; the optional sort and ribbon
passes after it are untimed (charged to the next timed group). A counter sample on the
ribbon encoder cost a real 5.5 ms of GPU time on the M3 Pro whenever two effect lights were
active (fire + magic orb: 20.9 ms -> 15.7 ms GPU frame after moving the sample). Cause not
understood; keep timing samples off tiny compute encoders that end a group of passes.

### Vulkan mapping

`dispatch_indirect` = vkCmdDispatchIndirect; the buffer barriers recorded around the passes
(counters ShaderWrite <-> IndirectArgument, lists and pool ShaderWrite -> ShaderRead) are
the ones Vulkan needs; Metal tracks them. Threadgroup memory of the sort: 16 KB.

### Mesh emitters (2026-12-10)

`ParticleMesh.h/.cpp`: at model upload every model gets an emission table (CPU-visible storage
buffer, 16 B per level-0 triangle: three vertex indices and the running sum of the areas,
grouped by glTF mesh; `GpuModel::emission_meshes` gives each mesh's range). Each frame
`Renderer::resolve_particle_meshes` finds the frame instance a spawning mesh emitter samples
(`RenderEffectInstance::emit_mesh`, the index of a `RenderWorld::meshes` entry, filled by the
session from `Particles::emit_from` or the effect's entity / nearest ancestor with a
MeshRenderer) and hands
the system the table range, the world matrix (with the mesh unbake for a named mesh) and the
vertex buffer: the model's own, or `skinned_vertices_` at the instance's skin offset when it is
skinned this frame (embers follow the pose). Mesh emitters spawn in their own dispatch
(`particle_emit_mesh.slang` = `particle_sim.slang` with `PARTICLE_EMIT_MESH`, which binds the
table and the vertices at t14/t15 in place of the stats and ribbon buffers: the RHI's storage
buffer slots are 8..15 only). Sampling: binary search of u x area in the range's running sums
(area-weighted), square-root barycentrics, interpolated normal; the target is clamped below the
last sum so u = 1 never picks a trailing zero-area triangle. The CPU mirror
(`fx::pick_triangle`, `fx::sample_barycentric`) is tested for the area distribution and the
uniform barycentrics (`tests/rendering/ParticleMeshTests.cpp`).

### Physics shape collision (2026-12-10)

`runtime/EffectColliders.h/.cpp` (session side, engine/physics public API only): each frame the
box, sphere and capsule colliders of rigid bodies (not triggers or model colliders) and the
characters' capsules within 60 m of the camera go into a fixed array of 1024 candidates, and
`fx::select_colliders` keeps the 64 nearest (partial sort in place; no allocation, tested).
`RenderWorld::effect_colliders` -> `ParticleSystem::set_colliders` -> appended to the frame's
lists buffer (16 uints each, `kListColliders`). The simulation tests particles of emitters with
`collision.shapes` against them (bounding sphere, then the signed distance of the box /
sphere / capsule), pushes them out, and applies the same response as depth hits relative to the
body's velocity: bounce, friction, kill, splash requests.

### Custom flipbooks (2026-12-10)

`render.texture` may name a PNG / KTX2 file of the simulation folder; `load_effect` decodes it
(RGBA8 or Basis -> RGBA8, up to 8192^2) with the effect, in the background. At the scene upload the
particle system puts up to 16 distinct images (shared by path) into one RGBA8 sRGB 2D array
with mips, sized to the largest image (power of two, at most 2048; every image is resampled to it,
so non-square atlases keep their grid); an emitter's record carries its layer and grid. Changing the set waits for the GPU once
(scene upload / hot reload only). The session's
asset watcher reloads every effect that uses a changed image.

### Per-effect GPU time (2026-12-10)

Overlay "GPU time per effect" (`Settings::particle_profile`) or `ENGINE_PARTICLE_PROFILE=1`
(logged every 600 frames). Instances take turns of 12 frames (`kProfileWindow`): the measured
instance's draws go into a render pass of their own after the others ("Particles (probe)",
timing slot +30; the remaining work +31), so its time is exclusive. The first frames of a turn
are skipped (timings return frames-in-flight later), then one calibration turn per round times
the probe pass empty and that overhead is subtracted. The simulation is one set of dispatches
for all particles: each instance gets the measured simulation time x its share of the alive
particles (per-slot GPU counts). Averaged per effect name (exponential). Cost of the table:
about 0.03 ms (examples/effects, 1440p, M4 Pro). Measured there: campfire 0.092 ms draw,
spark_fountain 0.018 draw / 0.032 sim, statue_aura 0.012 / 0.012, fox_embers 0.007 / 0.013.

### Measurements (2026-12-10, M4 Pro, Release, headless 2560x1440, unpaced, frames 300-900)

examples/effects, same binary: old scene particles 0.261 ms, particle sim 0.033 ms, frame
interval 5.77 ms; new scene (statue aura with the rune flipbook, fox embers on the walking Fox,
spark fountain bouncing off crates) particles 0.270 ms, particle sim 0.068 ms, interval 5.83 ms.

### Not done

Mesh and model colliders are not exported (boxes, spheres, capsules only); a particle collides
with one shape per frame; mesh emitters use LOD 0 only; reactive mask for MetalFX; warm-up does
not draw a particle (pipelines are created at init, but their first GPU use is in the loop).

## Virtual geometry (2026-12-15, Phase A)

Dense static models drawn by cluster: the GPU picks, per frame and per view, the level of detail
of every 128-triangle cluster so that its error projects below `vgeo_pixel_error` pixels (0.75 by
default, the medium render quality; 1 before 2026-12-15), culls clusters by frustum and occlusion, and draws them with vertex pulling. The models'
vertex buffers and level-0 ranges are untouched (clusters are an extra index buffer over the same
vertices), so ray tracing, lightmaps (`uv2` by vertex id), physics, mesh particles and the classic
LODs keep working; the classic path remains the fallback for passes the clusters do not draw.

Files: `engine/assets/ClusterLod.h/.cpp` (the build and the cache),
`third_party/meshoptimizer_clusterlod/clusterlod.h` (meshoptimizer 1.3, MIT),
`VirtualGeometry.h/.cpp` (scene buffers, per-frame lists, the cull dispatches, statistics),
`shaders/vgeo_cull.slang`, `include/vgeo_common.slang`, `include/instance_data.slang`, and the
`vertexCluster` entry points of `pbr.slang` and `shadow.slang`. Tests:
`tests/assets/ClusterLodTests.cpp` (`[assets][clusters]`) and
`tests/rendering/VirtualGeometryGpuTests.cpp` (`[rendering][vgeo][gpu]`).

**Build (load time, CPU).** A primitive is eligible when it has no skin and no morph targets, is
OPAQUE or MASK and has at least 8192 triangles. `clodBuild` makes the cluster DAG (128 triangles,
64 vertices per cluster; normals and UVs weighted as in `MeshLod.cpp`); every cluster keeps its
bounds, its own error and its group's error (terminal clusters: 1e30). A hierarchy of nodes (one
tree per DAG level) bounds the groups. The result is cached in
`<game>/baked/clusters/<model>.vgeo` (magic, builder version, geometry hash, options): a mismatch
rebuilds it on the asset workers. On a 1.3 M-triangle rock the cache cuts the load from about
11 s to about 6 s (Debug).

**Cut and culling (GPU, `vgeo_cull.slang`).** A cluster is drawn when its projected error is
at most the threshold and its group's is above it, so neighbouring levels always meet without
cracks. The traversal is breadth first: a seed dispatch turns visible objects into root nodes,
then node and cluster dispatches run on persistent groups (256 x 64 threads) with a shared queue
in a work buffer; allocations are aggregated per wave and every dispatch is followed by a buffer
barrier. Outputs are (instance, cluster) pairs binned per (model, item) = one material, with the
`draw_indirect` arguments (384 vertices per cluster) written by atomics. Several traversals
share one frame, each starting with a clear of its counters:

- Traversal 0, the camera: phase 1 tests clusters against the Hi-Z of the previous frame
  ("Hi-Z (history)", built after the depth prepass phase 2 with the culling Hi-Z pipeline);
  rejected clusters go to a retry list that phase 2 ("Virtual geometry culling (phase 2)") tests
  against the current frame's culling Hi-Z, drawn in the prepass phase 2 and in the forward pass.
  Local light views are cut from the camera's error, frustum only.
- Traversal 1 + c, shadow cascade c: frustum only, and the error is
  `min(camera projected, world error / (0.5 * cascade texel))`: no more detail than the cascade's
  texels can show (with the camera's cut, the cascades drew about 4 M triangles more and the
  virtual path was slower than the classic one). Objects that cast no shadows are skipped.

Draw sets: 0 main phase 1, 1 main phase 2, 2 + c cascades, 6 + v local views. Storage slots of
the cluster pipelines: 8 instances, 9 the (instance, cluster) pairs, 11 `uv2`, 12 the model's
vertex buffer, 13 the scene's clusters, 14 the model's cluster indices. The prepass and the
forward pass use the same vertex function, so the forward `Equal` depth test holds.

**Per frame.** The work, argument, entry and readback buffers exist once per frame in flight; the
counters (64 uints) are read back in `begin_frame` and a list grows when entries were dropped. The
capacities start at 128 K queue entries and leaves, 512 K visible and 128 K retried clusters.

**Switches.** `render.virtual_geometry` (overlay checkbox "Virtual geometry", default on),
`vgeo_pixel_error` (slider, 0.25..8 px), `ENGINE_VIRTUAL_GEOMETRY=0|1` and
`ENGINE_VGEO_PIXEL_ERROR=x`. Per entity, `mesh_renderer.virtual_geometry: "auto" | true | false`
picks the drawing path (false keeps an eligible model on the classic LODs); it does not force a
build of a model below the triangle threshold. Skinned and morphed models always draw classically.
Debug view 19 ("Virtual geometry clusters") colours every cluster. The overlay line "Clusters"
shows clusters drawn / total, triangles drawn (camera and shadows) and retried clusters; the pass
group "vgeo cull" times the dispatches (`ENGINE_FRAME_LOG` column `vgeo_cull`).

**Vulkan.** Same shaders through SPIR-V; the only RHI addition is `CommandList::draw_indirect`
(non-indexed; `drawPrimitives:indirectBuffer:` on Metal, `vkCmdDrawIndirect` on Vulkan).
MoltenVK with `ENGINE_GPU_VALIDATION=1`: no validation messages, same image.

### Measurements (2026-12-15, M4 Pro, Release, headless 2560x1440, `examples/virtual_geometry/scenes/flythrough.json`)

The scene: 665 dense instances (rocks of 0.33 M and 1.3 M triangles, columns of 1 M), about
235 M triangles instanced.

| | virtual | classic LODs |
|---|---|---|
| GPU busy, 3 frames in flight | 7.88 ms | 7.91 ms |
| GPU busy, 1 frame in flight | 8.40 ms | 11.38 ms |
| Depth prepass | 0.40 ms | 1.21 ms |
| Triangles drawn, camera | 0.94 M | about 11 M |
| Clusters drawn / total | 7,998 / 96,095 (1,262 retried) | |

Both ran at 127 fps with 3 frames in flight. With 3 frames in flight the frame overlap hides
the classic path's extra geometry; with one frame in flight the virtual path is 26 % faster. The
cull dispatches take about 0.25 ms in total. Debug, 1280x720, same frame: 0.49 M against
11.35 M triangles, 6.5 against 12.9 ms. Image difference against the classic path: 0.70 levels
mean, 0.7 % of the pixels above 16 levels (the LOD choice differs at silhouettes); the GPU test's
icosphere: 0.15.

### Measurements (2026-12-15, M4 Pro, Release, headless 2560x1440, `examples/scan_cove/scenes/flythrough.json`, frames 300-1200)

36 instances of four Poly Haven scans (about 49 M triangles instanced, 4.6 M unique), ocean,
clouds and fog. Frame rate unpaced; GPU time with one frame in flight (with three, the pass
times absorb the waits between overlapping frames and are not comparable).

| | virtual | classic LODs |
|---|---|---|
| Frames per second, 3 frames in flight | 97 | 80 |
| Frames per second, 1 frame in flight | 85 | 75 |
| GPU, 1 frame in flight (median / p95) | 11.27 / 12.59 ms | 12.82 / 13.71 ms |
| Shadows, 1 frame in flight | 0.30 ms | 1.88 ms |
| Depth prepass, 1 frame in flight | 0.81 ms | 1.40 ms |
| Virtual geometry culling | 0.84 ms | |

The forward pass is about 1.2 ms slower on the virtual path (3.43 against 2.21 ms): the clusters
are drawn with vertex pulling from storage buffers and keep more detail near the camera than the
classic LODs. At 1920x1080 the overlay shows 7,090 of 66,043 clusters drawn (0.82 M triangles,
1.85 M in the shadows); the image differs from the classic path by 0.32 levels mean.

### Visibility buffer (2026-12-15, Phase B)

The camera's clusters are rasterized once into a visibility buffer and shaded per material in
the forward pass; the classic draws keep their depth prepass and forward `Equal` test in the same
passes. Files: `shaders/vgeo_raster.slang` (software rasterizer), `vgeo_merge.slang`,
`vgeo_tiles.slang`, the `vertexClusterVisibility`, `fragmentVisibility*`, `vertexResolveTile`
and `fragmentResolve*` entry points of `pbr.slang`; the RHI gained `Format::R32Uint` (Metal
`MTLPixelFormatR32Uint`, Vulkan `VK_FORMAT_R32_UINT`).

- **Visibility id**: `((entry << 7) | triangle) + 1` in an `R32Uint` target ("Visibility
  buffer"), 0 = empty; an entry is (instance, cluster, batch), 3 uints.
- **Hardware raster**: "Virtual geometry raster" (phase 1 clusters, clears the target) after the
  depth prepass, "Virtual geometry raster (phase 2)" after the phase 2 cull; depth and id, MASK
  materials alpha-tested in the fragment shader (they always take this path).
- **Software raster** (optional, off by default): the cull sends a cluster of an opaque object to
  draw sets 18/19 when its bounding sphere projects under `vgeo_software_pixels` across. Three
  compute kernels, one 128-thread group per cluster: clear, `InterlockedMax` of the depth bits
  (reverse Z) in a screen-sized buffer, then `InterlockedMax` of the id where the depth matches:
  deterministic, no 64-bit atomics. "Virtual geometry merge" writes the result into the scene
  depth (`SV_Depth`, `GreaterEqual`) and the visibility buffer, so SSAO, SSR, fog, contact
  shadows and the Hi-Z see it.
- **Material resolve**: 8x8 tiles classified in compute (the distinct batches of each tile, at
  most 4096 batches), one `draw_indirect` of tile quads per batch inside "Forward (HDR)". The
  fragment rebuilds the triangle by vertex pulling, computes perspective-correct barycentrics
  from the homogeneous clip positions and the UV gradients from one-pixel differences
  (`SampleGrad`), and runs the same lighting as the forward path (`sampleMaterialGrad` +
  `shadeSample`); HDR, motion vectors and the SSR targets as usual.
- **Switches**: overlay checkboxes "Visibility buffer" (default on) and "Software raster"
  (default off) with the slider "Software below" (4..96 px, default 32); `ENGINE_VGEO_VISIBILITY`,
  `ENGINE_VGEO_SOFTWARE`, `ENGINE_VGEO_SOFTWARE_PIXELS`. Pass groups `vgeo_raster`,
  `vgeo_software` (raster and merge) and `vgeo_tiles`; overlay line "Visibility buffer: N
  clusters (M tri) in software".
- **Vulkan** (MoltenVK, `ENGINE_GPU_VALIDATION=1`): same image as Metal (0.010 levels); MoltenVK
  warns "Blending is enabled for attachment with format VK_FORMAT_R32_UINT" for the visibility
  pipelines and the merge although `blendEnable` is 0: a false positive, no validation errors.
- **Not done**: `RG32Uint` and a `supports_int64_atomics()` query (a 64-bit depth+id software
  raster in one pass); the software rasterizer does no alpha test.

Test: `[vgeo]` "visibility buffer: the same image with and without the software rasterizer"
(software against hardware raster, and the visibility buffer against Phase A's forward draws).

### Measurements (2026-12-15, M4 Pro, Release, headless 2560x1440, flythroughs, frames 300-1200)

Median GPU time, one frame in flight (ms):

| | classic LODs | Phase A | visibility buffer | + software 8 px | 16 px | 32 px | 64 px |
|---|---|---|---|---|---|---|---|
| `virtual_geometry` | 10.50 | 8.33 | **7.17** | 7.40 | 7.32 | 7.32 | 7.50 |
| `scan_cove` | 12.33 | 11.31 | **8.75** | 9.04 | 9.01 | 9.03 | 9.16 |

On `scan_cove` the forward pass falls from 3.46 ms (Phase A) to 0.91 ms (resolve included; the
hardware raster takes 0.95 ms, the tiles 0.24 ms) and the frame rate rises from 84 to 108 fps
(3 frames in flight: 96 to 111 fps; classic 80). The software rasterizer moves work from
"vgeo_raster" to "vgeo_software" (at 32 px 0.31 + 0.52 ms against 0.95 ms) but the frame is
0.1-0.4 ms slower at every threshold, repeated on a second run: it stays off by default.

## Render quality (2026-12-15)

One choice that sets the settings trading image quality for GPU time (`RenderQuality.h/.cpp`):
main.json `"render": { "quality": "low" | "medium" | "high" }` (default medium),
`ENGINE_RENDER_QUALITY`, and the overlay's "Quality" combo, which re-applies a whole preset.
Order at start-up: the preset, then the game's explicit `render` values (`lod_bias`,
`taa_render_scale`, `lod_crossfade`), then the `ENGINE_*` overrides. The `RenderSettings`
defaults are the medium preset (a test keeps them equal). Scene-derived values (shadow distance,
fog, SSAO radius) and the scenes' own `quality` of clouds and ocean are not touched.

| setting | low | medium (default) | high |
|---|---|---|---|
| `taa_render_scale` | 0.75 | 1 | 1 |
| SSR, contact shadows | off | on | on |
| `shadow_resolution` (per cascade) | 1024² | 4096² | 4096² |
| `vgeo_pixel_error` | 2 px | 0.75 px | 0.5 px |
| `lod_bias` | +0.5 | -0.5 | -1 |
| `lod_crossfade` | off | on | on |
| `grass_shadow_scale` | 0.5 | 1 | 1.5 |
| `local_shadow_lights` | 4 | 8 | 8 |
| `probe_budget_scale` | 0.5 | 1 | 2 |
| `fluid_resolution` | half | the scene's | full |

**Medium is sized for 60 fps**: the worst example stays under about 12 ms of GPU time at the
95th percentile at 2560x1440 (16.6 ms is a 60 Hz frame). Before the presets the defaults were
lighter (2048² shadows, 1 px clusters, LOD bias 0, no cross-fade): every example then had at least
6 ms to spare, which medium now spends on detail. The shadow map is recreated when its size
changes (wait for idle, every cascade re-rendered; the size is part of the graph key).

### Measurements (2026-12-15, M4 Pro, Release, headless 2560x1440 TAA, one frame in flight, frames 300-900)

GPU time, 95th percentile (ms); "before" = the defaults before the presets.

| example | low | before | **medium** | high |
|---|---|---|---|---|
| `scan_cove` (flythrough) | 6.30 | 9.83 | **11.65** | 13.55 |
| `virtual_geometry` (flythrough) | 6.41 | 7.86 | **9.89** | 11.82 |
| `vegetation` | 6.29 | 8.55 | **9.03** | 9.30 |
| `sponza` (`Sponza.gltf`, no lightmaps) | 6.55 | 7.12 | **7.84** | 8.01 |
| `terrain`, `ocean`, `fluid` | 6.3-6.6 | 6.2-6.5 | **6.2-6.5** | 6.2-6.3 |

Each step from "before" measured alone (worst scene, p95): cross-fade and LOD bias -0.5 about
free; 0.75 px clusters +0.65 ms; 4096² shadows +2.1 ms (scan_cove; +1.1 virtual_geometry, +1.0
vegetation); 0.5 px clusters +2.35 ms (high only). The light scenes stay at 5-7 ms on every level:
paced at 120 Hz, the GPU lowers its clock to fit, so their time does not show the cost.

## Shaders

Slang only, compiled ahead of time by `engine_add_shaders()` into `<build>/engine/shaders/`
(`.metallib`, `.metal`, `.spv`). `Device::load_shader_library("pbr")` loads `pbr.metallib`;
if it is missing (no Metal toolchain installed), the Metal backend compiles `pbr.metal` at
startup with a warning. Add new shaders to `ENGINE_SHADER_SOURCES` in `engine/CMakeLists.txt`,
and shared include files to `ENGINE_SHADER_INCLUDES` (every shader output depends on them).

## Hitch study (2026-11-30)

Reported from play sessions of examples/effects (Debug, 2560x1440, native TAA, 120 Hz,
vsync): 20-67 ms frames in a third to half of all seconds, six frames of ~1002 ms in one
session, and a 32 ms frame on the first U press. Measured with Tracy (`tracy-capture`,
`tracy-csvexport -u -p`; each loop interval >20 ms split into frame-slot wait, drawable wait,
event pump and the rest of the main thread) in quiet background windows (`--frames N`).

**Caveat on background measurements.** A quiet window sits behind other windows, and its
frames are never shown: every `presentedTime` is 0. Its loop runs at the GPU's throughput,
not at the display's cadence, and `presentDrawable:afterMinimumDuration:` has no visible
effect there. On-screen cadence and judder cannot be measured this way; only a visible
window can measure them.

Causes found:

1. **1 s frames: `nextDrawable` blocking at window ordering transitions.** When the window
   leaves the screen and comes back (a focus or app switch; reproduced by ordering the window
   out and back in from a test hook), macOS hands out no drawable for about 1 s, and
   `nextDrawable` blocked for its full timeout (1008.8 ms frame). The occlusion state does
   not predict this: the quiet window is reported occluded for its whole run and still gets
   drawables. Fix (Metal backend): `nextDrawable` runs on a dedicated thread (user-interactive
   QoS). The main thread waits at most 100 ms for it; past that the frame is not presented,
   and `Device::swapchain_visible()` returns false while the request is still pending.
   `Renderer::render` then records nothing, sleeps to a 60 Hz tick so the simulation keeps a sane
   rate (dt about 16.7 ms; the application's 100 ms dt clamp covers the one long frame), and
   invalidates the TAA, fog and SSR histories for when frames resume. The same scenario now
   gives one 109-111 ms frame, then 60 Hz idle frames until drawables come back, with no
   frame over 1 s. Vulkan: `vkAcquireNextImageKHR` with a finite timeout gives the same
   behaviour without a thread (`VK_TIMEOUT` / `VK_NOT_READY` -> skip the frame).
2. **First frames after the scene is shown:** first-use GPU costs; 3 warm-up frames (see
   "Pacing at startup").
3. **First U press:** the 16 MB debug line buffer is now created at init (see "Physics debug
   lines (U)").
4. **Recurring 25-30 ms loop intervals: GPU-bound at 120 Hz.** Steady-state GPU work is about
   9.7 ms per frame (loop interval average 9.4-9.9 ms; per-pass times add up to 12.5-13.4 ms
   because consecutive command buffers overlap), above the 8.33 ms period at 120 Hz. Debug
   and Release do not differ: the GPU work is the same, and in Release the CPU work per frame
   is 1-2 ms. Most long intervals are 7-9 ms in the frame-slot wait plus 17-18 ms (two
   refresh periods) waiting for a drawable. On a visible display this means frames held for
   one or two vsyncs irregularly (8.3 / 16.7 ms), plus these longer gaps. Not fixed. Either
   the GPU frame must fit 8.3 ms (shadows 3.5-3.8 ms and SSR 2.0-2.4 ms are the largest
   passes), or the renderer must present at a steady 60 Hz when the GPU cannot hold the
   display rate (`presentDrawable:afterMinimumDuration:`; Vulkan: present timing or
   CPU-side pacing). The second option can only be verified in a visible window.
   Addressed 2026-12-01: see "Present rate" (steady divisor rate) and "TAA upsampling"
   (`taa_render_scale` 0.8 fits 120 Hz).
5. **Main-thread stalls outside the engine's control.** Zones that normally take 0.3-1 ms
   (culling, particle update, UI build) took 11-25 ms, with no engine thread busy at the
   time. Thread CPU time against wall time over the record phase: 1-2.5 ms of CPU in 4-18 ms
   of wall time, so the main thread was off the CPU. The main thread already runs at
   user-interactive QoS. Holding an `NSActivityLatencyCritical` activity (no App Nap) did not
   change the rate. Page faults during the record phase stayed low (0-1 major per 500
   frames). These stalls came and went with machine load: load average 7-38, with
   `mediaanalysisd`, a virtual machine and Docker busy, and 7.6 of 8 GB of swap in use.
   Event-pump stalls of 90-190 ms are in AppKit and the window server: deactivation
   re-applies relative mouse mode (`SLSAssociateMouseAndMouseCursorPosition`), and the Dock
   sends display-configuration callbacks. Those belong to the platform layer.

The GPU time readout is also fixed. `last_gpu_frame_ms()` could stay frozen at an old value
when the loop ran in phase with the GPU: the command buffer was not yet marked completed
when its slot was reused. Such a buffer is now read one frame later.

Numbers (Debug, quiet window, 1500 frames, examples/effects; frames over 20 ms / over 25 ms,
worst):

| Runs | Frames >20 ms | >25 ms | Worst | Worst of first 12 | Avg |
|---|---|---|---|---|---|
| Before (1 warm-up frame; six Tracy runs) | 5, 2, 6, 3, 1, 6 | 5, 1, 5, 1, 1, 6 | 111.7 / 36.1 / 45.8 / 28.3 / 28.1 / 40.4 ms | 36.0 / 12.3 / 24.7 / 19.2 / 40.4 ms | 9.8-11.4 ms |
| After (three Tracy runs) | 1, 1, 5 | 1, 0, 3 | 25.1 / 20.6 / 42.9 ms | 9.3 / 15.6 / 13.0 ms | 9.4-9.6 ms |
| Window ordered out and back in | 1008.8 ms frame | | | | |
| ... after | 109-111 ms frame, then 60 Hz idle frames | | | | |

The steady-state hitches that remain (causes 4 and 5) vary more between runs than between
builds: 0 to 22 frames over 20 ms in identical runs.

## Frame loop rules

- `Renderer::render()` does not allocate and does not create pipelines or shaders. ImGui and
  uniform data go into preallocated per-frame regions. Exceptions, outside steady state: a
  resize, or a change of anti-aliasing mode or render scale in the overlay, recreates the
  scene targets and the upscaler; a screenshot allocates its readback buffer and PNG data; in
  debug builds a shader hot reload swaps in pipelines a worker thread created; a frame with
  more instances or draws than any before grows the instance ring or a draw list (x2, with a
  warning in the log). Checked on the stress scene (Phase 4 measurements) with an allocation
  counter over 300 vs 600 frames: no growth in renderer code; the per-frame allocations are
  in Metal calls (below) and in Lua / JSON for `scene.spawn` (scene runtime).
- Metal itself creates a command buffer, encoders and a drawable object each frame, and the
  pass-timing resolve returns an `NSData`; these are framework objects drawn from Metal's own
  pools, wrapped in `@autoreleasepool` per call.
- Debug labels are cached `NSString`s keyed by the string literal, so labelling does not allocate.

## Debug overlay and screenshots

The overlay (Dear ImGui, fed from engine `Input`, not from SDL) shows backend and GPU, output
and internal resolution, triangles and draws (main view and shadows, after culling), model,
environment, GPU memory and the texture path, FPS, CPU frame time average/worst over 240
frames, GPU time, per-pass GPU times and a frame-time graph with a 16.6 ms line. The
collapsible "Rendering" window has exposure, AgX look, IBL and sun intensity, sun direction
offsets, shadow toggles and parameters, cascade visualization, anti-aliasing mode, render
scale presets, sharpening and TAA weights, camera motion test, bloom and SSAO toggles and
strengths, debug views (base color, normals, roughness/metallic, material AO, sun shadow,
SSAO, combined AO, motion vectors), frustum culling and the NaN check.
The orbit camera (no scene camera, or F2 in debug builds): left drag orbits, right/middle
drag pans, the wheel zooms, W/A/S/D/Q/E move, F frames the scene. F1 hides the overlay.

Per-pass GPU times are a moving average over ~0.5 s. "-" means the pass was not measured:
Metal samples timestamps at vertex/fragment stage boundaries, so a render pass with no draws
(an empty scene's depth prepass, an empty cascade) has none, and its clear and store are
charged to the next timed pass. (This was the "depth -1.00" seen in an empty scene.)

Reading the numbers: per-pass times scale with the GPU clock, which macOS lowers when the
GPU is lightly loaded. A light scene (one bottle) therefore shows *higher* times for its
fixed-cost full-screen passes (TAA, bloom, tone mapping, SSAO) than Sponza does. Measured on
the hello scene, Release, 1440p, paced at 120 Hz: TAA 1.68 ms, bloom 0.53, output 0.51 ms;
the same frame with 600 extra bottles hidden inside the visible one (identical image, mean
difference 0.05 levels; the extra work is only in the depth and forward passes) shows TAA
1.03, bloom 0.45, output 0.35 ms. The TAA shader costs ~1.0-1.2 ms at 1440p at high clocks,
as measured in Phase 3b; the "TAA 4.22 ms" of an engine-systems screenshot was a single-frame
value of a debug build of that light scene at low clocks. Compare passes only between runs
with similar total GPU load. Windowed macOS presents at most at the display rate even
without vsync, so `ENGINE_VSYNC=0` no longer gives an uncapped, GPU-saturated run (the
output pass then absorbs the wait for a drawable).

`engine <game> --frames N --screenshot out.png` saves the last frame, including the overlay, as
PNG. The swapchain is then created readable (`framebufferOnly = NO`).

**Headless runs.** `engine <game> --headless --frames N [--size WxH] --screenshot out.png`
opens no window. `Renderer::init_headless()` creates the swapchain with
`SwapchainDesc::native_surface = nullptr`: an *offscreen swapchain*, one render target of the
requested size (default 2560x1440; the application sets the scale to width / 1280, so the
overlay and HUD lay out as in a 1280x720-point window, scale 2 as on a Retina display) per frame in flight. `acquire_swapchain_texture()` returns the
frame slot's texture and `end_frame()` presents nothing; the frame graph, the passes and the
screenshot readback are the same as with a window. Nothing waits for a display, so frames run
as fast as the GPU allows, at most 3 frames in flight (`begin_frame()` still waits for the
slot). Metal: private `MTLTexture`s. Vulkan (planned): `VkImage`s with `COLOR_ATTACHMENT |
TRANSFER_SRC` usage, no surface or present queue; the `Present` state becomes
`COLOR_ATTACHMENT_OPTIMAL`. Simulation time advances a fixed 1/60 s per frame (`--fixed-dt`), so
results are repeatable. Headless frame times say nothing about pacing on a display: measure
pacing (Tracy, the per-second frame log) with a window.

## Scene input (Phase 4)

The renderer does not read main.json keys for content. `GameSession` (engine/runtime) builds
the input from the scene (see `RenderWorld.h`):

- `Renderer::init(desc)` starts without scene content (built-in sky). A `SceneRenderAssets`
  arrives through `begin_scene_upload()` when a scene has loaded or an asset was
  hot-reloaded (see "Asynchronous scene upload"). The renderer reads no files: models arrive
  as decoded `ModelData` and the environment as `EnvironmentData` (decoded, rotated, sun
  extracted), prepared by the asset pipeline on worker threads (`engine/assets/AssetManager.h`).
  A null data pointer means "you already hold this": a model is kept while its (path,
  version) is unchanged, the environment while (hdri, rotation, version) is; version 0 means
  the file failed to load.
- `Renderer::texture_transcode_target()`: what the asset pipeline transcodes KTX2 to.
- `Renderer::render(world, ...)`: each frame's `RenderWorld`.

### Models and instances

Every model in `SceneRenderAssets::models` is a `GpuModel` (its own vertex, index and
material buffers, textures, primitives sorted by pipeline and material). `model_slot_` maps
the `RenderModelId` of a `RenderMeshInstance` to it. Per frame (`resolve_instances`), each
instance becomes a `FrameInstance`: model, mesh selection, world and previous-world matrix,
world bounds. Unknown model ids and bad meshes are logged a few times and skipped.

- **Per-instance data**: `gpu::InstanceData` (model, previous model, normal matrix, skinning
  word; 208 bytes) in one 256-byte slot of the *instance ring* (a `UniformRing` of its own, one region
  per frame in flight), bound at `b2` in `pbr.slang` and `shadow.slang`. One slot per instance
  that some view sees, shared by the shadow, prepass and forward draws; nothing else is
  per-draw. The vertex shaders read `instance.model`, `instance.prevModel` (motion vectors
  from each instance's own previous transform, so spinning objects get correct TAA
  reprojection) and `instance.normalModel`. A degenerate matrix (scale 0) gets a finite
  normal matrix (`pack_instance`), so shrinking an object away cannot put NaN into the TAA
  history. `FrameData` has no model matrices any more.
- **Culling** (`build_draw_lists`, `DrawCulling.h`): each instance's world box is tested
  against the main view (6 planes; the far plane only when finite) and each shadow cascade
  (`cascade_overlaps`). Models with several primitives (Sponza) are culled per primitive as
  well. Instances with `casts_shadows = false` are left out of the cascades.
- **Draw lists**: `main_draws_` (prepass and forward) and one list per cascade, sorted by
  `draw_sort_key` = pipeline (pass kind), model, material, instance. Recording rebinds vertex
  and index buffers only when the model changes, material bindings when the material changes,
  and the instance slot when the instance changes. No GPU instancing: at this scale (tens to
  a few hundred instances) draw submission is not the bottleneck (see measurements).
- **No allocation**: the instance list and draw lists keep their capacity (reserved at init
  and at scene load for the scene's models); the instance ring holds 512 instances per frame.
  If a frame needs more, the list or ring grows geometrically (x2) and a warning is logged;
  the ring's old buffer is released by the device when the frames that use it complete.
- **`mesh_index` / `mesh_name`**: draws one glTF mesh: the primitives of the first node of
  the default scene that instances it, with that node's transform removed (`inverse(node
  world)` multiplied into the instance matrix), so the mesh sits at the entity's origin. A
  mesh whose first node mirrors (negative determinant) is drawn where the file puts it (its
  winding was flipped at load), with a warning. `mesh_name` is matched against the glTF
  mesh names when `mesh_index` is -1.

### Camera

- When the scene has an active camera, it drives the view every frame (position, rotation,
  `fov`, `near`, `far`), whether or not a script moves it. The orbit camera is only used
  when the scene has no camera (it frames the instances' bounds on the first frame), and in
  **debug builds** F2 toggles it over a scene camera (it starts from the scene camera's view;
  F2 again returns to the scene camera). A script that reads the mouse and W/A/S/D therefore
  never fights the orbit controls.
- `far` > `near` gives a finite reverse-Z projection (depth 1 at near, 0 at far);
  `far` = 0 keeps the infinite far plane. With a finite far plane the frustum gets a far
  plane, the shadow cascades end at `far`, and the SSAO linearization uses
  `z = near / (depth * (1 - near / far) + near / far)` (`SsaoParams::depth.x = near / far`).

### Lights and exposure

- The first directional light of the scene replaces the sun (the environment's, or a glTF
  directional light of the first model that has one). Its `casts_shadows = false` turns the
  sun's shadows off. Point and spot lights: scene lights first, then each instance's glTF
  punctual lights (transformed by the instance), 8 in total; more are dropped with one warning.
  Only the sun casts shadows; `casts_shadows` on point and spot lights has no effect yet.
- **Units and calibration** (`calibrate_scene`, once on the first frame after a scene load).
  The environment map is in relative units. The sun in use sets the absolute scale: the
  environment counts as `sun lux / environment sun` lux per unit, which keeps the
  photographed sun-to-sky ratio. Without a scene directional light (or glTF sun) the
  environment's units count as lux. Rendering stays in environment units: the sun and the
  point/spot lights are multiplied by `1 / scale` when the frame data is written, so HDR
  values stay in the same range as before (a 100000 lux sun would otherwise push specular
  highlights past the RGBA16F limit of 65504). The automatic base exposure maps a white
  Lambertian surface lit by that sun and the sky to ~1. Result: the image depends on the
  sun's direction and color, not on its absolute lux value; candela values of point and spot
  lights are relative to it (a 200 cd lamp is invisible next to a 100000 lux sun, as in
  reality). Emissive materials stay in environment units. The scene's `exposure` is added on
  top. Changing the sun's intensity during play makes it brighter or darker against that
  fixed calibration; a hot reload recalibrates. Verified: Sponza with an explicit
  `"intensity": 100000` sun along the environment's sun direction matches the Phase 3 image
  (mean 37.45 vs 37.43 levels, mean absolute difference 0.67, which is TAA jitter noise).
- The calibration also fixes the shadow distance (the instances' bounds, 1-200 m) and the AO
  radius (2% of the scene) for the scene. The cascades' depth range is the union of the
  instances' bounds since load (only grows, so it stays put while objects move).

### HUD and overlay

- `RenderWorld::overlay_text` (Lua `hud.text`) is the **simulation HUD**: large text (the overlay's
  font baked at 26 points, crisp at any density) centred at the top of the window on a subtle
  rounded panel, drawn whether or not the debug overlay is visible. With the debug overlay
  visible and too wide, it moves below the stats window so they never overlap.
- **F1** toggles the debug overlay (stats and "Rendering" windows). `RendererDesc::
  show_debug_overlay` sets the start state (default visible); `ENGINE_DEBUG_OVERLAY=0|1`
  overrides it. Screenshots show what is on screen, so `ENGINE_DEBUG_OVERLAY=0` gives a clean
  simulation image.

## Available includes

`<glm/glm.hpp>` (clip-space depth 0..1 via `GLM_FORCE_DEPTH_ZERO_TO_ONE`), `<fastgltf/core.hpp>`,
`<stb_image.h>`, `<imgui.h>`, `<ktx.h>`, `<mikktspace.h>`, and `<core/Profiler.h>` for Tracy.
`imgui_impl_sdl3` and `imgui_impl_metal` are built but unused: the overlay has its own RHI
renderer (Slang shader, preallocated buffers) and gets input from the engine, which keeps SDL
inside `platform/`.
