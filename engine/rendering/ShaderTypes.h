#pragma once

// C++ mirrors of the uniform structs in shaders/include/common.slang, pbr.slang,
// shadow.slang, tonemap.slang and the ibl_*.slang files. Only float4x4, float4 and uint4
// members, so the glm, Metal and std140 layouts agree (see engine/rendering/README.md).

#include <cstdint>

#include <glm/glm.hpp>

namespace engine::gpu {

inline constexpr std::uint32_t kMaxLights = 8;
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
    Light lights[kMaxLights];
};

// Per drawn instance (b2 in pbr.slang and shadow.slang): one 256-byte slot of the instance
// ring per visible instance per frame, shared by the shadow, prepass and forward draws.
struct InstanceData {
    glm::mat4 model;         // model to world
    glm::mat4 prev_model;    // previous frame's model to world (motion vectors)
    glm::mat4 normal_model;  // inverse transpose of model's upper 3x3 (normals)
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
    glm::vec4 bloom;   // x intensity (mix), y 1 / summed levels, z bloom enabled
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
};

struct BloomParams {
    glm::vec4 texel;    // xy 1 / source size, z filter radius (source texels), w Karis average (first downsample)
};

struct IblParams {
    glm::uvec4 sizes;  // x output size, y source size, z sample count, w source mip count
    glm::vec4 values;  // x roughness
    glm::uvec4 region;  // cube passes: x face, y first row
};

static_assert(sizeof(FrameData) % 16 == 0);
static_assert(sizeof(Light) == 64);
static_assert(sizeof(InstanceData) == 192);

}  // namespace engine::gpu
