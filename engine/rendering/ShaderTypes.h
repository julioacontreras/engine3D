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
    glm::mat4 proj;
    glm::mat4 view_proj;
    glm::mat4 inv_view_proj;
    glm::vec4 camera_position;
    glm::vec4 sun_direction;
    glm::vec4 sun_color;
    glm::mat4 cascade_view_proj[kCascadeCount];
    glm::vec4 cascade_splits;
    glm::vec4 cascade_texel_size;
    glm::vec4 shadow_params;  // x normal offset (texels), y blend fraction, z map size, w enabled
    glm::vec4 ibl_params;     // x IBL scale, y prefiltered mip count - 1, z background intensity
    glm::uvec4 debug;         // x debug view, y cascade visualization, z light count
    Light lights[kMaxLights];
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
    glm::vec4 values;  // x exposure scale, y look (0 base, 1 punchy), z NaN check
};

struct IblParams {
    glm::uvec4 sizes;  // x output size, y source size, z sample count, w source mip count
    glm::vec4 values;  // x roughness
};

static_assert(sizeof(FrameData) % 16 == 0);
static_assert(sizeof(Light) == 64);

}  // namespace engine::gpu
