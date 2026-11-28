# rendering

Rendering code. Status: Phase 2 (RHI, Metal backend, overlay, screenshots) and the first half
of Phase 3 (materials, PBR lighting, image-based lighting, HDR + tone mapping, cascaded
shadow maps, KTX2 textures, GPU pass timing). Build wiring is in `engine/CMakeLists.txt`.

## Layout

| Path | What |
|---|---|
| `rhi/Types.h` | Handles, formats, resource/pipeline/pass descriptors, resource states. Portable. |
| `rhi/Device.h` | `rhi::Device` (resources, swapchain, frames, load-time work) and `rhi::CommandList`. Portable. |
| `rhi/HandlePool.h` | Slot pool behind the handles, for backends only. |
| `metal/MetalDevice.mm` | Metal backend (Objective-C++, ARC). The only place Metal types appear. |
| `Renderer.h/.cpp` | The frame: shadow, forward (HDR) and output passes; scene, materials, lights, overlay, screenshots. |
| `ShaderTypes.h` | C++ mirrors of the shader uniform structs. |
| `GltfLoader.h/.cpp` | fastgltf loader: meshes with tangents (MikkTSpace fallback), PBR materials, KTX2 textures, punctual lights. |
| `TextureLoader.h/.cpp` | PNG/JPEG (stb) and KTX2/Basis Universal (libktx) decoding to GPU-ready mips. |
| `Environment.h/.cpp` | Equirectangular HDR -> IBL maps on the GPU at load time; sun extraction; environment rotation. |
| `ShadowCascades.h/.cpp` | Stable cascade splits and light matrices (pure math, unit tested). |
| `Camera.h/.cpp` | Reverse-Z projection and orbit camera (glm). |
| `Image.h/.cpp` | stb_image decode (LDR and HDR), sRGB-correct mip generation, PNG writing. The only stb implementation TU. |
| `UniformRing.h/.cpp` | Per-frame linear allocator for uniform data. |
| `DebugOverlay.h/.cpp` | Dear ImGui overlay: frame stats, per-pass GPU times, memory, "Rendering" settings window. |
| `shaders/*.slang` | `pbr`, `shadow`, `sky`, `tonemap`, `ibl_equirect`, `ibl_convolve`, `ibl_brdf_lut`, `imgui`, `triangle`. |
| `shaders/include/common.slang` | Shared BRDF, sampling, direction mappings and the frame uniform layout (`#include`d). |

## The frame

```
 shadow pass x4 ──> forward pass (HDR) ─────────────> output pass ─> present
 D16 2048² array     opaque, masked, sky               tone map + overlay
 one layer each      RGBA16F color + D32F depth         sRGB swapchain
                     at the internal resolution         at the output resolution
```

| Target | Format | Size | Usage | Notes |
|---|---|---|---|---|
| Shadow map | D16Unorm, 2D array of 4 | 2048² | depth + sampled | one view per layer as attachment |
| Scene color | RGBA16Float | internal | color + sampled | linear, scene-referred radiance |
| Scene depth | D32Float | internal | depth + sampled, stored | reverse Z; readable for SSAO/TAA |
| Output | BGRA8Srgb | swapchain | color | hardware sRGB encode |

The internal resolution is `RendererDesc::render_scale` x the swapchain (1.0 today); the
tone mapper samples the HDR target by UV, so the two may differ. Uniforms come from the
per-frame `UniformRing`; per-material data lives in one GPU buffer created at load time.

**Where Phase 3b plugs in** (the frame was laid out for it):

- *Motion vectors*: add an `RG16Float` target at the internal resolution as color
  attachment 1 of the forward pass (pipelines get `color_count = 2`), and the previous
  frame's view-projection in `FrameData`. Vertices are static (baked transforms), so camera
  motion alone gives the vectors until Phase 4 brings moving objects.
- *TAA / MetalFX*: sub-pixel jitter goes into `FrameData::proj` (and the motion vectors must
  exclude it). MetalFX temporal upscaling reads scene color, depth and motion at the
  internal resolution and writes an output-resolution color target; the tone mapper then
  reads that instead of `hdr_color_` (or tone mapping moves before the upscaler, whichever
  measures better). The scene depth is already stored and sampleable for this.
- *SSAO*: a compute or fullscreen pass between the forward pass's depth and the lighting,
  either as a depth prepass + AO before forward shading, or applied to the indirect term.
  The PBR shader already separates direct, indirect (`* ao`) and specular occlusion.
- *Bloom*: a downsample/upsample chain from the HDR target before tone mapping.
- Pass timing slots: 0..3 shadows, 4 forward, 5 output; give new passes their own slots.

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
`submit_immediate()` submits it and waits. Used for IBL precomputation and the renderer's
warm-up frame. Vulkan: a dedicated command pool and a fence.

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
Formats include `RGBA16Float`, `RG16Float`, `R16Float`, `D16Unorm`, and the sampled-only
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

The Vulkan backend should implement this with one descriptor set layout per pipeline and push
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

**Coordinate conventions.** Right-handed world, +Y up. Clip space +Y up, depth 0..1
(`GLM_FORCE_DEPTH_ZERO_TO_ONE`). The Vulkan backend must flip Y with a negative viewport height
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
  mip `roughness * (mips - 1)` times `(F0 * A + B)` from the LUT.

Units: the environment map's radiance defines the scale (Poly Haven HDRIs are relative). The
sun extracted from it is in the same units, so sun and sky stay balanced. glTF punctual
intensities are used as given; scenes mixing them with an HDRI may need exposure tuning.

## Image-based lighting (load time, GPU compute)

`Environment::init()` runs once in an immediate command list (Sponza's 2k HDRI: 60-80 ms GPU):

1. Equirectangular `.hdr` (stb_image) -> RGBA16F texture (CPU half conversion, clamped to
   65000) -> environment cube (`ibl_equirect.slang`), face size = image width / 4 (512 for a
   2k map), then `generate_mips`.
2. Irradiance cube 32² (cosine convolution, 512 samples) and prefiltered specular cube
   (min(face, 512)², 6 mips, GGX, 1024 samples), both with filtered importance sampling: each
   sample reads the environment mip whose texel solid angle matches the sample's pdf, which
   avoids fireflies and noise (`ibl_convolve.slang`).
3. BRDF LUT 256² RGBA16F (`ibl_brdf_lut.slang`; RG16F is not a Metal tier-2 read-write format).

The equirect source, views, pipelines and parameters are released afterwards; the four
results stay (32.6 MB for a 2k map). The background is the environment cube's mip 0, drawn by
`sky.slang` after opaque geometry where depth is still 0.

**Sun extraction.** A clear-sky HDRI holds most of its energy in a few sun pixels. Left in
the IBL, that light would reach shadowed areas (IBL has no shadows) and the sun would cause
fireflies in prefiltering. `extract_sun()` finds the peak (if > 50x the mean), clamps the
pixels within 6° of it to the mean luminance of the 6-12° ring, and turns the removed energy
into a directional light (direction = energy-weighted centroid, RGB illuminance = removed
radiance x solid angle). `rotate_environment()` rotates the map about +Y first
(`environment_rotation` in game.json) so a scene can place the sun. Equirect convention
(shared by C++ and `common.slang`): u = 0.5 looks toward -Z, u = 0.75 toward +X, v = 0 is +Y.
Prefer HDRIs with real ground: "pure sky" variants have a black lower hemisphere, which leaves
downward-facing surfaces without sky or bounce light (in Sponza the arch undersides went flat
and dark; with the ground-included map they pick up warm ground bounce).

## Shadows

Four cascades of a 2048² `D16Unorm` array (16-bit is enough for linear orthographic depth:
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

## Tone mapping and exposure

`tonemap.slang`: AgX (Troy Sobotka's, with Benjamin Wrensch's polynomial fit of the base
contrast curve) plus its optional "punchy" look (on by default). Chosen over ACES-fitted
because AgX desaturates very bright, saturated light toward white instead of skewing hues
(ACES turns bright blues purple and bright oranges yellow), which matters with a strong sun
and HDR skies. Exposure = automatic base from the environment (a white Lambertian surface lit
by sun + sky maps to 1) + an EV offset (`camera.exposure` in game.json, overlay slider). The
"NaN check" overlay toggle paints NaN/Inf pixels magenta.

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

## Shaders

Slang only, compiled ahead of time by `engine_add_shaders()` into `<build>/engine/shaders/`
(`.metallib`, `.metal`, `.spv`). `Device::load_shader_library("pbr")` loads `pbr.metallib`;
if it is missing (no Metal toolchain installed), the Metal backend compiles `pbr.metal` at
startup with a warning. Add new shaders to `ENGINE_SHADER_SOURCES` in `engine/CMakeLists.txt`,
and shared include files to `ENGINE_SHADER_INCLUDES` (every shader output depends on them).

## Frame loop rules

- `Renderer::render()` does not allocate and does not create pipelines or shaders. ImGui and
  uniform data go into preallocated per-frame regions. Exceptions, outside steady state: a
  resize recreates the scene targets; a screenshot allocates its readback buffer and PNG data.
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
offsets, shadow toggles and parameters, cascade visualization, debug views (base color,
normals, roughness/metallic, occlusion, sun shadow), frustum culling and the NaN check.
Left drag orbits, right/middle drag pans, the wheel zooms, W/A/S/D/Q/E move, F frames the model.

`engine <game> --frames N --screenshot out.png` saves the last frame, including the overlay, as
PNG. The swapchain is then created readable (`framebufferOnly = NO`).

## Temporary game.json keys

Until Phase 4 brings scenes: `preview_model`, `environment`, `environment_rotation` and
`camera` (`position`, `target`, `exposure`); see `engine/core/GameConfig.h` and
`examples/README.md`. They will be removed when scenes exist.

## Available includes

`<glm/glm.hpp>` (clip-space depth 0..1 via `GLM_FORCE_DEPTH_ZERO_TO_ONE`), `<fastgltf/core.hpp>`,
`<stb_image.h>`, `<imgui.h>`, `<ktx.h>`, `<mikktspace.h>`, and `<core/Profiler.h>` for Tracy.
`imgui_impl_sdl3` and `imgui_impl_metal` are built but unused: the overlay has its own RHI
renderer (Slang shader, preallocated buffers) and gets input from the engine, which keeps SDL
inside `platform/`.
