#pragma once

// C++ mirrors of the uniform structs in shaders/include/common.slang, pbr.slang,
// shadow.slang, tonemap.slang and the ibl_*.slang files. Only float4x4, float4 and uint4
// members, so the glm, Metal and std140 layouts agree (see engine/rendering/README.md).

#include <array>
#include <cstdint>

#include <glm/glm.hpp>

namespace engine::gpu {

inline constexpr std::uint32_t kMaxLights = 8;
inline constexpr std::uint32_t kRainOcclusionSize = 48;  // cells per side (RenderRainOcclusion)
inline constexpr std::uint32_t kCascadeCount = 4;

struct Light {
    glm::vec4 position_range;  // xyz world position, w range (0 = infinite)
    glm::vec4 color;           // rgb color * intensity
    glm::vec4 direction_type;  // xyz direction the light travels, w type: 0 point, 1 spot
    glm::vec4 spot;            // x cone scale, y cone offset
};

struct FrameData {
    glm::mat4 view;
    glm::mat4 proj;           // jittered
    glm::mat4 view_proj;      // jittered
    glm::mat4 inv_view_proj;  // jittered
    glm::mat4 unjittered_view_proj;
    glm::mat4 prev_unjittered_view_proj;
    glm::vec4 camera_position;
    glm::vec4 sun_direction;
    glm::vec4 sun_color;
    glm::mat4 cascade_view_proj[kCascadeCount];
    glm::vec4 cascade_splits;
    glm::vec4 cascade_texel_size;
    glm::vec4 shadow_params;  // x normal offset (texels), y blend fraction, z map size, w enabled
    glm::vec4 ibl_params;     // x IBL scale, y prefiltered mip count - 1, z background intensity
    glm::uvec4 debug;         // x debug view, y cascade visualization, z light count
    glm::vec4 render_size;    // xy internal resolution, zw reciprocal
    glm::vec4 jitter;         // xy NDC jitter this frame, zw previous frame
    glm::vec4 ao_params;      // x SSAO on, y strength, zw AO texture size
    glm::vec4 fog_params;     // x volumetric fog on, y first slice depth, z last, w 1 / log(z / y)
    glm::vec4 fog_grid;       // xyz froxel grid size
    glm::vec4 ssr_params;     // x SSR on, y contact shadows on (t12 of the forward pass is valid),
                              // z material texture mip bias (log2 of the render scale), w unused
    glm::vec4 cloud_shadow;   // xy cloud shadow map corner (world x z), z 1 / extent (m), w strength (0 = off)
    glm::vec4 cloud_shadow2;  // x the map's plane height (m), y transmittance outside the map
    glm::vec4 weather;        // x wetness, y snow cover, z lightning flash, w clouds drawn in the sky (0/1)
    Light lights[kMaxLights];
    // Rain occlusion (README "Weather"; pbr_lighting.slang rainExposure): xy grid corner (world
    // x z), z 1 / cell size (0 = off), w the heights' base (m); the heights as half floats, two
    // per uint, row-major (x fastest), -inf = open sky.
    glm::vec4 grass_trail{0.0f};  // grass interaction (GrassTrail.h): xy corner (world x z), z 1 / extent, w on
    glm::vec4 rain_occlusion{0.0f};
    glm::uvec4 rain_heights[kRainOcclusionSize * kRainOcclusionSize / 8];
};

// Per drawn instance (shaders/include/instancing.slang): one entry of the instance ring per
// instance per frame, shared by the shadow, prepass and forward draws.
struct InstanceData {
    glm::mat4 model;         // model to world
    glm::mat4 prev_model;    // previous frame's model to world (motion vectors)
    glm::mat4 normal_model;  // inverse transpose of model's upper 3x3 (normals)
    // GPU skinning (README "Skinning"): x = this instance's first vertex in the skinned vertex
    // buffer minus `y` (wraps: unsigned), y..z = the model's skinned vertex range [first, end),
    // w = 1 when the vertex shader reads skinned vertices; all 0 for an unskinned instance.
    glm::uvec4 skin{0u};
    // Baked lightmaps (Phase 10b; README "Baked lightmaps"): lightmap UV = uv2 * xy + zw; info x page
    // + 1 (0 = not lightmapped), y flags (1 full mode, 2 directional), z intensity (float bits),
    // w page size in texels.
    glm::vec4 lightmap{0.0f};
    glm::uvec4 lightmap_info{0u};
};

// GPU skinning (skinning.slang, skinVertices): one skinned instance of a dispatch.
struct SkinJob {
    std::uint32_t output_first = 0;    // first vertex in the skinned vertex buffer (this frame's region)
    std::uint32_t palette_offset = 0;  // first matrix in the palettes (SkinningFrame offsets)
    std::uint32_t palette_count = 0;   // palette entries (joint indices are clamped below it)
    std::uint32_t morph_offset = ~0u;  // first morph weight (SkinningFrame offsets); ~0 = no morph targets
};

// Uniforms of one skinning dispatch: up to kSkinJobsPerDispatch instances of one model.
inline constexpr std::uint32_t kSkinJobsPerDispatch = 64;
struct SkinDispatch {
    // x job count, y matrices in this frame's palette (the previous palette follows them in
    // the same buffer), z model's first skinned vertex, w skinned vertex count
    glm::uvec4 counts{0u};
    // Morph targets: x 1 = the model has them, y weights in this frame's array (last frame's
    // follow them), z the model's weight count (weight indices at or past it are not read).
    glm::uvec4 morph{0u};
    SkinJob jobs[kSkinJobsPerDispatch];
};

struct MaterialData {
    glm::vec4 base_color_factor;
    glm::vec4 emissive_factor;  // rgb, w = alpha cutoff
    glm::vec4 params;           // x metallic, y roughness, z normal scale, w occlusion strength
};

struct ShadowPassData {
    glm::mat4 light_view_proj;
};

struct TonemapParams {
    glm::vec4 values;  // x exposure scale, y look (0 base, 1 punchy), z NaN check, w sharpen amount
    glm::vec4 bloom;   // x intensity (mix), y 1 / summed levels, z bloom enabled, w automatic exposure
    glm::vec4 texel;   // xy 1 / source size, zw 1 / output size
};

// Depth-prepass derived inputs of the SSAO passes (ssao_*.slang).
struct SsaoParams {
    glm::vec4 proj;     // x 1 / proj[0][0], y 1 / proj[1][1], z near plane, w radius (m)
    glm::vec4 size;     // xy AO resolution, zw 1 / AO resolution
    glm::vec4 params;   // x falloff fraction, y max radius (AO texels), z slice count, w steps per side
    glm::uvec4 frame;   // x frame index, y unused
    glm::vec4 depth;    // x near / far (0 = infinite far plane), for depth linearization
};

struct TaaParams {
    glm::vec4 jitter;   // xy this frame's jitter in pixels (x right, y down), z history valid, w min current weight
    glm::vec4 size;     // xy render size, zw 1 / render size
    glm::vec4 params;   // x max current weight, y clip gamma, z anti-flicker strength, w exposure
    glm::vec4 output;   // xy output (history) size, zw 1 / output size; = size at native resolution
    glm::vec4 exposure{0.0f};  // x automatic exposure (1: params.w x 2^state; README "Automatic exposure")
};

struct BloomParams {
    glm::vec4 texel;    // xy 1 / source size, z filter radius (source texels), w Karis average (first downsample)
};

struct IblParams {
    glm::uvec4 sizes;  // x output size, y source size, z sample count, w source mip count
    glm::vec4 values;  // x roughness
    glm::uvec4 region;  // cube passes: x face, y first row
};

// shaders/include/atmosphere.slang
struct AtmosphereData {
    glm::vec4 radii;            // x bottom radius, y top radius (km), z camera altitude (km), w world units -> km
    glm::vec4 rayleigh;         // rgb scattering (1/km), w -1 / scale height
    glm::vec4 mie;              // x scattering, y extinction, z -1 / scale height, w phase g
    glm::vec4 ozone;            // rgb absorption, w centre altitude (km)
    glm::vec4 ozone_albedo;     // x half width (km), yzw ground albedo
    glm::vec4 sun_direction;    // xyz toward the sun, w cos of the sun's angular radius
    glm::vec4 sun_illuminance;  // rgb at the top of the atmosphere, w sun disk on
    glm::vec4 camera;           // xyz camera in atmosphere space (km)
    glm::vec4 lut;              // xy sky-view LUT size, z unused, w unused
    glm::vec4 hdri;             // x HDRI blend weight, y HDRI scale, z background scale
    glm::mat4 inv_view_proj;    // unjittered
};

// shaders/fog_inject.slang and fog_integrate.slang
struct FogData {
    glm::mat4 inv_view_proj;       // unjittered, this frame
    glm::mat4 prev_view_proj;      // unjittered, previous frame (reprojection)
    glm::mat4 view;                // this frame (view depth of a froxel)
    glm::mat4 prev_view;           // previous frame
    glm::vec4 grid;                // xyz froxel grid, w frame index
    glm::vec4 depth;               // x first slice depth, y last, z log(y / x), w history weight (0 = no history)
    glm::vec4 medium;              // x density (1/m), y anisotropy g, z height falloff (1/m), w base height (m)
    glm::vec4 albedo;              // rgb scattering albedo, w ambient scale
    glm::vec4 jitter;              // xyz sample offset within the froxel this frame, w atmosphere medium on
    glm::vec4 atmosphere;          // rgb atmosphere scattering at the ground (1/m), w its extinction
};

// shaders/include/clouds_common.slang (README "Volumetric clouds")
struct CloudData {
    glm::vec4 layer;           // x bottom (m), y top (m), z planet radius (m), w 1 / (top - bottom)
    glm::vec4 shape;           // x coverage, y extinction per metre at density 1, z type, w darkness
    glm::vec4 scale;           // x 1 / weather tile, y 1 / base tile, z 1 / detail tile (1/m), w detail erosion
    glm::vec4 offset;          // xy offset of the weather map (m, x z), zw of the details (x z)
    glm::vec4 detail_offset;   // x vertical offset of the details (m), y details on, zw offset of the base shapes
    glm::vec4 sun_color;       // rgb sun illuminance reaching the clouds
    glm::vec4 sun_direction;   // xyz toward the sun
    glm::vec4 ambient_top;     // rgb sky radiance from above, w multiple-scattering strength
    glm::vec4 ambient_bottom;  // rgb light from below
    glm::vec4 march;           // x min steps, y max steps, z max distance (m), w light steps
    glm::vec4 camera;          // xyz camera (world), w camera altitude for the shell (m)
    glm::vec4 lightning;       // xyz flash position (world), w flash radiance
    glm::vec4 shadow;          // xy shadow map corner (world x z), z 1 / extent, w on
    glm::vec4 shadow2;         // x plane height (m), y strength, z resolution, w steps
    glm::vec4 frame;           // x frame index, y history weight, z history valid, w haze distance (m)
    glm::vec4 size;            // xy march target size, zw reciprocal
    glm::vec4 motion;          // xyz drift since last frame (m)
    glm::vec4 sky;             // rgb mean horizon sky radiance
    glm::mat4 inv_view_proj;   // unjittered
    glm::mat4 prev_view_proj;  // unjittered, last frame
};

// GPU culling (gpu_cull.slang, README "GPU-driven rendering").
struct CullData {
    glm::mat4 view_proj;  // unjittered
    glm::vec4 planes[6];  // frustum planes (inside: dot >= 0)
    glm::mat4 cascade_view_proj[kCascadeCount];
    glm::uvec4 counts;  // x objects, y batch count, z flags (1 frustum, 2 occlusion, 4 shadows), w cascade mask
    glm::vec4 hiz;      // xy depth buffer size (pixels), z Hi-Z level count
};

// One cull object (an instance's draw item) for the GPU: world bounds, its visible-list
// entry (instance | lod << 24 | casts shadows << 31) and batch word (pack_cull_batch()).
struct CullObject {
    glm::vec3 bounds_min;
    std::uint32_t entry;
    glm::vec3 bounds_max;
    std::uint32_t batch;
};

// Virtual geometry culling (vgeo_cull.slang, README "Virtual geometry"; VirtualGeometry.h).
struct VgCullData {
    glm::mat4 view_proj;          // main view, unjittered
    glm::mat4 history_view_proj;  // last frame's (the history Hi-Z's)
    glm::vec4 planes[6];          // main view frustum, normalized
    glm::mat4 cascade_view_proj[kCascadeCount];
    glm::vec4 camera;   // xyz world, w lodScale (pixels per unit error at distance 1 / threshold)
    glm::vec4 hiz;      // xy depth size (pixels), z this frame's Hi-Z levels, w history levels
    glm::uvec4 counts;  // x objects, y batches, z flags (1 frustum, 2 occlusion, 4 history, 8 shadows), w cascade mask
    glm::uvec4 layout0;  // x bin counts, y cursors, z queue (uint offsets), w queue capacity per half
    glm::uvec4 layout1;  // x leaves, y leaf capacity, z visible list, w visible capacity
    glm::uvec4 layout2;  // x retry list, y retry capacity, z first local set, w local views
    glm::vec4 cascade_lod;  // per cascade: 1 / (texel fraction * texel world size)
    // Visibility buffer (Phase B): the jittered view-projection the rasterizers use, and x pixels
    // per world unit at distance 1 (render height / (2 tan(fov / 2))), y largest projected cluster
    // diameter (pixels) the software rasterizer takes, z 1 = software rasterizer on, w unused.
    glm::mat4 raster_view_proj;
    glm::vec4 raster;
};
struct VgStep {
    glm::uvec4 step;  // x node level, y phase (1, 2), z first bin, w bin count
};
// Visibility buffer resolve tiles (vgeo_tiles.slang VgTileData).
struct VgTileData {
    glm::uvec4 size;    // x width, y height, z tiles across, w batches
    glm::uvec4 layout;  // x pairs (uint offset), y tile list, z capacity, w 0
};
// Software raster merge (vgeo_merge.slang VgMergeData).
struct VgMergeData {
    glm::uvec4 size;  // x width, y height, z width x height
};
// One (instance, virtual draw item) this frame (vgeo_common.slang VgObject).
struct VgObject {
    std::uint32_t instance = 0;
    std::uint32_t cluster_base = 0;
    std::uint32_t node_base = 0;
    std::uint32_t root_first = 0;
    std::uint32_t root_count = 0;
    std::uint32_t batch = 0;
    std::uint32_t flags = 0;  // bit 0 casts shadows, 1 alpha-tested, 2 double-sided
    float scale = 1.0f;
};

struct ContactShadowParams {
    glm::vec4 params;  // x ray length (m), y thickness (m), z steps, w frame index
    glm::vec4 size;    // xy internal resolution, zw reciprocal
};

// ---- Particles (Phase 6c; shaders/include/particle_common.slang, README "Particles") ---------
// One emitter description in the persistent table (ParticleSystem::set_effects), 16 float4.
struct ParticleEmitterDesc {
    glm::vec4 shape;       // x type (fx::EmitterShape), y radius, z thickness, w cone half angle (rad)
    glm::vec4 box;         // xyz box half extents, w local space (0/1)
    glm::vec4 offset;      // xyz local shape offset, w inherit velocity
    glm::vec4 velocity;    // xyz local start velocity, w unused
    glm::vec4 speed_life;  // x speed min, y speed max, z lifetime min, w lifetime max
    glm::vec4 size_rot;    // x size min, y size max, z rotation min (rad), w rotation max
    glm::vec4 motion;      // x spin min (rad/s), y spin max, z gravity (m/s^2 down), w drag (1/s)
    glm::vec4 accel;       // xyz acceleration (world), w wind influence
    glm::vec4 turbulence;  // x strength, y frequency, z speed, w color variation
    glm::vec4 render;      // x mode, y blend, z texture (fx::BuiltinTexture), w soft fade (m)
    glm::vec4 flipbook;    // x columns, y rows, z frame count, w frame rate (0 = over lifetime)
    glm::vec4 flipbook2;   // x random start, y blend frames, z stretch (s), w camera fade (m)
    glm::vec4 lighting;    // x lit, y wrap, z translucency, w emissive intensity
    glm::vec4 collision;   // x mode, y bounce, z friction, w kill on hit
    glm::vec4 volume;      // xyz camera volume half extents (0 = no volume), w height offset
    glm::vec4 misc;        // x distortion, y texture rgb holds normals, z ribbon width, w ribbon lifetime
};

// One emitter instance this frame (per-frame ring, indexed by emitter slot).
// `world` is column-major as glm stores it: in Slang, mul(world, v) is world * v and the
// origin is the fourth column (emitterOrigin), not world[3] (a row there).
struct ParticleEmitter {
    glm::mat4 world;
    // Local-space follow (fx::local_space_follow) as the rows of a 3x4 affine matrix: last
    // frame's world position -> this frame's. Identity for world-space emitters.
    std::array<glm::vec4, 3> follow;
    glm::vec4 follow_size;  // x size ratio (fx::LocalFollow::size_ratio), yzw unused
    glm::vec4 previous;   // xyz last frame's origin, w size scale (largest axis scale of world)
    glm::vec4 velocity;   // xyz emitter velocity (m/s), w intensity
    glm::vec4 tint;       // rgb color multiplier, a opacity multiplier
    glm::uvec4 info;      // x description slot, y particles to spawn, z spawn sequence base, w draw-list offset
    glm::uvec4 info2;     // x budget, y splash target slot (~0 = none), z splash count, w flags
};

// Simulation parameters (b1 of particle_sim.slang).
struct ParticleSimParams {
    glm::mat4 occlusion_view_proj;  // top-down occlusion map (height map collision, roofs)
    glm::vec4 camera;      // xyz camera position, w dt (s)
    glm::vec4 wind;        // xyz wind (m/s), w time (s, wrapped to an hour)
    glm::uvec4 counts;     // x pool size, y alive list read this frame (0/1), z emitter slots, w sort count
    glm::uvec4 counts2;    // x ribbon count, y spawn list count, z frame index, w flags (1 occlusion map valid)
    glm::vec4 depth;       // xy render size, z proj[2][2], w proj[3][2] (view depth = w / (d + z))
    glm::vec4 occlusion;   // x map bottom (m), y map top (m), z resolution, w unused
    glm::vec4 forward;     // xyz camera forward, w sort distance range (m)
};

// Rendering parameters (b1 of particle_render.slang).
struct ParticleRenderParams {
    glm::vec4 depth;       // xy render size, z proj[2][2], w proj[3][2]
    glm::vec4 camera_right;  // xyz (world), w near plane
    glm::vec4 camera_up;     // xyz (world), w distortion on
    glm::vec4 camera_forward;  // xyz (world), w time (s)
};

static_assert(sizeof(ParticleEmitterDesc) == 256);
static_assert(sizeof(ParticleEmitter) == 208);
static_assert(sizeof(ParticleSimParams) % 16 == 0);

static_assert(sizeof(CullObject) == 32);
static_assert(sizeof(VgObject) == 32);
static_assert(sizeof(VgCullData) % 16 == 0);
static_assert(sizeof(CullData) % 16 == 0);
static_assert(sizeof(FrameData) % 16 == 0);
static_assert(sizeof(AtmosphereData) % 16 == 0);
static_assert(sizeof(FogData) % 16 == 0);
static_assert(sizeof(CloudData) % 16 == 0);
static_assert(sizeof(Light) == 64);
static_assert(sizeof(InstanceData) == 240);
static_assert(sizeof(SkinJob) == 16);
static_assert(sizeof(SkinDispatch) == 32 + 16 * kSkinJobsPerDispatch);

// ---- Light probes (Phase 10a; shaders/include/probe_common.slang, probe_*.slang) --------------
inline constexpr std::uint32_t kMaxReflectionProbes = 8;
inline constexpr std::uint32_t kMaxProbeVolumes = 4;  // irradiance volumes per scene (one shared atlas)

struct ProbeVolume {
    glm::vec4 origin;      // xyz world position of probe (0, 0, 0), w 1 = sample the volume
    glm::vec4 spacing;     // xyz metres between probes, w smallest spacing
    glm::uvec4 counts;     // xyz probes per axis, w total
    glm::uvec4 atlas;      // x tile columns, y first distance-tile row, z first data row, w atlas width
    glm::vec4 atlas_size;  // xy 1 / atlas size, z intensity, w volume edge fade (m)
    glm::vec4 params;      // x self-shadow bias, y max distance (moments), z hysteresis, w unused
    glm::uvec4 base;       // x first probe of this volume in the shared atlas, yzw scroll (a volume that follows)
};

struct ReflectionProbe {
    glm::vec4 box_min;  // xyz, w influence fade (m)
    glm::vec4 box_max;  // xyz, w intensity
    glm::vec4 capture;  // xyz capture position, w cube index
    glm::vec4 params;   // x parallax, y captured
};

// Bound to every lit pass (b5) and the probe passes (b2).
struct ProbeLightingData {
    ProbeVolume volume;
    glm::uvec4 reflection;  // x probes (blend order), y prefiltered mip count
    ReflectionProbe probes[kMaxReflectionProbes];
    // Every volume, in blend order (higher priority, then the smaller box, first); `volume` above is
    // the one a probe pass updates or draws.
    ProbeVolume volumes[kMaxProbeVolumes];
    glm::uvec4 volume_info;  // x volumes
};

struct ProbeTraceParams {
    glm::vec4 rotation0;  // rows of the ray rotation
    glm::vec4 rotation1;
    glm::vec4 rotation2;
    glm::uvec4 range;     // x first probe, y probes this update, z rays per probe, w probes in the volume
    glm::vec4 params;     // x max ray distance, y sky scale, z sky mip for probe rays, w bounce
    glm::uvec4 flags;     // x punctual lights, y frame, z albedo mip, w capture: first face; blend: bits relocate, classify, relearn
    glm::vec4 capture;    // xyz capture position, w face size
    glm::uvec4 slab;      // x axis + 1 of a slab of entering layers (0 = round robin from range.x), y its first logical layer
};

struct ProbeMaterialBuild {
    glm::uvec4 info;       // x material (layer), y layer size, z masked
    glm::vec4 base_color;  // factor
    glm::vec4 emissive;    // rgb factor, w alpha cutoff
    glm::vec4 params;      // x metallic factor
};

struct ProbeDebugParams {
    glm::vec4 params;  // x sphere radius (m), y mode
};

}  // namespace engine::gpu
