# rendering

Rendering code. Phase 2 status: RHI, Metal backend, Phase 2 renderer (glTF preview model or
test triangle), Dear ImGui debug overlay, screenshots. Build wiring is in `engine/CMakeLists.txt`.

## Layout

| Path | What |
|---|---|
| `rhi/Types.h` | Handles, formats, resource/pipeline/pass descriptors, resource states. Portable. |
| `rhi/Device.h` | `rhi::Device` (resources, swapchain, frames) and `rhi::CommandList` (recording). Portable. |
| `rhi/HandlePool.h` | Slot pool behind the handles, for backends only. |
| `metal/MetalDevice.mm` | Metal backend (Objective-C++, ARC). The only place Metal types appear. |
| `Renderer.h/.cpp` | Phase 2 renderer: device, swapchain, depth, pipelines, preview model, camera, overlay, screenshot. |
| `Camera.h/.cpp` | Reverse-Z projection and orbit camera (glm). |
| `GltfLoader.h/.cpp` | Minimal fastgltf loader: positions, normals, UV0, indices, base color texture. |
| `Image.h/.cpp` | stb_image decode, sRGB-correct mip generation, PNG writing. The only stb implementation TU. |
| `UniformRing.h/.cpp` | Per-frame linear allocator for uniform data. |
| `DebugOverlay.h/.cpp` | Dear ImGui overlay drawn through the RHI (frame stats, frame-time graph, GPU time). |
| `shaders/*.slang` | `triangle` (test), `mesh` (Phase 2 lit textured mesh), `imgui` (overlay). |

## RHI design

The RHI is a thin, explicit layer shaped so that both Metal and Vulkan map onto it without
emulation. It contains only what Phases 2 and 3 need.

**Objects and lifetime.** One `rhi::Device` (abstract class, chosen by `rhi::create_device()`).
Resources are small value handles (`index + generation`) into backend pools: `BufferHandle`,
`TextureHandle`, `SamplerHandle`, `ShaderLibraryHandle`, `GraphicsPipelineHandle`. Stale handles
are rejected by the generation check. `destroy()` may be called at any time; the backend keeps
the object alive while frames in flight use it (Metal: command buffers retain resources; Vulkan
must queue deletions per frame slot).

**Creation is load time only.** `create_*` and `load_shader_library` may allocate and block
(initial data is uploaded synchronously through a staging buffer). Nothing in the frame loop
creates a resource, a shader or a pipeline.

**Memory types.** `GpuOnly` (device local, private storage on Metal), `Upload` (persistently
mapped, CPU writes, GPU reads; write-combined on Metal), `Readback` (persistently mapped, GPU
writes). Per-frame CPU-written data lives in `Upload` buffers partitioned per frame in flight
(`UniformRing`, the overlay's vertex/index regions).

**Frames in flight.** `begin_frame()` waits until the GPU finished the frame that last used the
slot (3 frames in flight by default), then returns that frame's `CommandList`.
`acquire_swapchain_texture()` is called as late as possible; `end_frame()` submits and presents.
Metal: a `MTLSharedEvent` signalled with the frame number. Vulkan: one `VkFence` + command pool
per slot, binary semaphores for acquire/present.

**Pacing.** The swapchain presents with vsync (`CAMetalLayer.displaySyncEnabled`, 3 drawables;
Vulkan: FIFO). The application's sleep-based frame limiter is turned off when the renderer
paces frames.

**Pipelines.** `GraphicsPipelineDesc` is fully baked: shaders (library + entry point), vertex
layout, topology, raster, depth and blend state, and attachment formats. No render pass objects:
Vulkan uses dynamic rendering (1.3), Metal has none. Changing any state means another pipeline,
created at load time.

**Binding model.** Slot-based, per resource kind, visible to all stages of the current pipeline:
`set_uniform_buffer(slot, buffer, offset)`, `set_texture(slot, tex)`, `set_sampler(slot, s)`.
Slang declares each binding for both targets explicitly:

| Kind | Slang | Metal | Vulkan (set 0) |
|---|---|---|---|
| uniform buffer N | `register(bN)`, `[[vk::binding(N)]]` | `[[buffer(N)]]` | binding N |
| texture N | `register(tN)`, `[[vk::binding(16 + N)]]` | `[[texture(N)]]` | binding 16 + N |
| sampler N | `register(sN)`, `[[vk::binding(32 + N)]]` | `[[sampler(N)]]` | binding 32 + N |
| vertex buffer N | stage input | `[[buffer(30 - N)]]` | vertex binding N |

The Vulkan backend should implement this with one descriptor set layout per pipeline and push
descriptors (`VK_KHR_push_descriptor`, core in 1.4), which needs no descriptor pool management
in the frame loop. Bindless (argument buffers / descriptor indexing) is a Phase 6 addition for
GPU-driven rendering, not a replacement of this model.

**Resource states.** Textures move between `ResourceState`s with explicit
`CommandList::barrier(texture, before, after)` calls, outside render passes. Vulkan turns these
into image layout transitions (`vkCmdPipelineBarrier2`); Metal tracks hazards automatically and
ignores them. Renderer code must still issue them: attachments in `RenderTarget`/`DepthWrite`
when a pass begins, the swapchain texture in `Present` when the frame ends, `CopySrc` for copies.
A render graph (Phase 3+) can generate these calls later.

**Render passes.** `begin_render_pass(desc)` with load/store ops and clear values; draw state is
reset at the start of each pass, and the viewport/scissor default to the full target.
`TextureUsage::Transient` marks attachments that never leave tile memory (Metal memoryless,
Vulkan lazily allocated) - the Phase 2 depth buffer is one.

**Coordinate conventions.** Right-handed world, +Y up. Clip space +Y up, depth 0..1
(`GLM_FORCE_DEPTH_ZERO_TO_ONE`). The Vulkan backend must flip Y with a negative viewport height
(core since 1.1) so the same matrices and the counter-clockwise front face work on both APIs.
Viewport and scissor rectangles are in pixels, origin top-left. Texture UV (0,0) is the top-left
of the first row in memory, matching glTF and stb_image, so images are never flipped. Reverse Z
with an infinite far plane: depth clears to 0, tests use `GreaterEqual`.

**Color.** The swapchain is `BGRA8Srgb` (CAMetalLayer colorspace sRGB); shaders output linear
color and the hardware encodes. Color textures are `RGBA8Srgb`, so sampling returns linear
values; their mips are generated on the CPU in linear space. Phase 3 adds an HDR target and tone
mapping in front of the swapchain.

**Matrices.** glm matrices are column-major; Slang uses `mul(M, v)` with its default layout, and
the generated MSL and SPIR-V read them column-major. Uniform structs use only `float4x4` and
`float4` so the C++ (glm), Metal and std140 layouts agree.

## Shaders

Slang only, compiled ahead of time by `engine_add_shaders()` into `<build>/engine/shaders/`
(`.metallib`, `.metal`, `.spv`). `Device::load_shader_library("mesh")` loads `mesh.metallib`;
if it is missing (no Metal toolchain installed), the Metal backend compiles `mesh.metal` at
startup with a warning. Add new shaders to the `engine_add_shaders(...)` call in
`engine/CMakeLists.txt`.

## Frame loop rules

- `Renderer::render()` does not allocate and does not create pipelines or shaders. ImGui and
  uniform data go into preallocated per-frame regions. Exceptions, outside steady state: a
  resize recreates the depth buffer; a screenshot allocates its readback buffer and PNG data.
- Metal itself creates a command buffer, encoders and a drawable object each frame; these are
  framework objects drawn from Metal's own pools, wrapped in `@autoreleasepool` per call.
- Debug labels are cached `NSString`s keyed by the string literal, so labelling does not allocate.

## Debug overlay and screenshots

The overlay (Dear ImGui, fed from engine `Input`, not from SDL) shows backend and GPU name,
resolution, triangle count, FPS, CPU frame time average/worst over the last 240 frames, GPU time
(from `MTLCommandBuffer.GPUStartTime/GPUEndTime`) and a frame-time graph with a 16.6 ms line.
Left drag orbits, right/middle drag pans, the wheel zooms, W/A/S/D/Q/E move, F frames the model.

`engine <game> --frames N --screenshot out.png` saves the last frame, including the overlay, as
PNG. The swapchain is then created readable (`framebufferOnly = NO`).

## Preview model (temporary)

Until Phase 4 brings scenes, `game.json` may name a glTF file with `"preview_model"` (relative to
the game folder). Without it the renderer draws the test triangle. This key will be removed when
scenes exist.

## Available includes

`<glm/glm.hpp>` (clip-space depth 0..1 via `GLM_FORCE_DEPTH_ZERO_TO_ONE`), `<fastgltf/core.hpp>`,
`<stb_image.h>`, `<imgui.h>`, and `<core/Profiler.h>` for Tracy. `imgui_impl_sdl3` and
`imgui_impl_metal` are built but unused: the overlay has its own RHI renderer (Slang shader,
preallocated buffers) and gets input from the engine, which keeps SDL inside `platform/`.
