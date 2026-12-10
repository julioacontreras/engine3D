#pragma once

// Baked lightmaps (Phase 10b; engine/rendering/README.md "Baked lightmaps"): what a scene asks for
// (the `lightmaps` component) and what a bake produced (LightmapBundle, read from the game folder by
// assets/LightmapFile.h). Plain data shared by the scene format, the session, the bake and the
// renderer; no GPU types.

#include <cstdint>
#include <string>
#include <vector>

#include <glm/glm.hpp>

namespace engine::lightmap {

// What the lightmap holds (docs/scene-format.md "lightmaps").
enum class Mode : std::uint8_t {
    // Sky light and every light's bounces. The sun and the lamps stay real time (shadow maps,
    // specular): the sun may move (its bounce stays as baked). The default.
    Indirect,
    // Also the direct light of the sun and the lamps on static surfaces, with soft ray-traced
    // shadows (lamps get shadows they have no other way to cast). Static surfaces then take only
    // the lights' specular from the real-time path; dynamic objects still get everything, but
    // their shadows on static surfaces show only in the specular. For scenes whose lights never move.
    Full,
};

enum class Quality : std::uint8_t { Low, Medium, High };

// Settings a quality level gives (bake time vs noise and detail); scene keys override them.
struct BakeSettings {
    float texels_per_unit = 12.0f; // lightmap texels per metre on a scale-1 model
    std::uint32_t samples = 256;   // paths per texel
    std::uint32_t bounces = 3;
    std::uint32_t max_size = 2048; // atlas page size (texels)
    float terrain_texels_per_unit = 1.0f;  // the terrain's lightmap (at most a page minus its border)
};
inline BakeSettings bake_settings(Quality q) {
    switch (q) {
        case Quality::Low: return {6.0f, 64, 2, 2048, 0.5f};
        case Quality::Medium: return {12.0f, 256, 3, 2048, 1.0f};
        case Quality::High: return {20.0f, 1024, 4, 4096, 2.0f};
    }
    return {};
}

// The `lightmaps` scene component.
struct LightmapSettings {
    bool enabled = true;           // use the bake when the files exist
    std::string path;              // folder in the game for the bake; empty = "baked/<scene file name>"
    Mode mode = Mode::Indirect;
    float intensity = 1.0f;        // multiplies the lightmap
    bool directional = true;       // dominant light direction per texel (normal maps read)
    bool bake_probes = true;       // the bake also stores the light probe volume: frozen at run time
    // 0 = the bake quality's value (BakeSettings).
    float texels_per_unit = 0.0f;
    float terrain_texels_per_unit = 0.0f;
    std::uint32_t samples = 0;
    std::uint32_t bounces = 0;
    friend bool operator==(const LightmapSettings&, const LightmapSettings&) = default;
};

// Run-time control (Lua lightmaps.*; the renderer reads it every frame).
struct LightmapControl {
    bool enabled = true;
    float intensity = 1.0f;  // multiplies the scene's intensity
};

inline const char* mode_name(Mode m) { return m == Mode::Full ? "full" : "indirect"; }

// One lightmapped instance of a bake: a scene entity's model (or the glTF mesh its mesh_renderer
// selects) at the transform it was baked at.
struct InstanceRecord {
    std::string entity;              // scene entity id
    std::string model;               // game-relative model path
    // mesh_renderer.mesh as the scene had it (README "Baked lightmaps", mesh parts): -1 and no
    // name = the whole model. The bake's rect covers that mesh's part of the model's lightmap UVs.
    std::int32_t mesh_index = -1;
    std::string mesh_name;
    std::uint64_t geometry_hash = 0; // the model it was baked for (ModelData::geometry_hash)
    glm::mat4 world{1.0f};
    std::uint32_t layer = 0;         // page (texture array layer)
    glm::vec4 scale_offset{1.0f, 1.0f, 0.0f, 0.0f};  // lightmap UV = uv2 * xy + zw
};

// The scene's main terrain in a bake (README "Baked lightmaps", terrain): one rect of a page over
// the whole heightfield, terrain UV (local x, z / size, in [0, 1]) -> page UV = uv * xy + zw. Used
// while the terrain's placement and heights are the ones baked (`signature`:
// lightmap::terrain_signature of the heights).
struct TerrainRecord {
    std::string entity;               // the terrain entity's id
    glm::vec3 origin{0.0f};           // world position of local (0, 0, 0)
    float size = 0.0f;                // metres per side
    std::uint32_t samples = 0;        // height samples per side
    std::uint64_t signature = 0;
    std::uint32_t layer = 0;
    glm::vec4 scale_offset{1.0f, 1.0f, 0.0f, 0.0f};
};

// The probe volume's state after a bake (the DDGI atlas, RGBA16F), for the grid it was baked on.
struct BakedProbes {
    bool valid = false;
    glm::uvec3 counts{0u};
    glm::vec3 origin{0.0f};
    glm::vec3 spacing{0.0f};
    std::uint32_t width = 0, height = 0;
    std::vector<std::uint16_t> texels;  // RGBA16F, width x height
    // The scene's further volumes, in commit order (their probes follow the first volume's in the
    // atlas): a bake is used only when every grid matches.
    struct Grid {
        glm::uvec3 counts{0u};
        glm::vec3 origin{0.0f};
        glm::vec3 spacing{0.0f};
    };
    std::vector<Grid> more;
};

// The reflection probes' prefiltered cubes after a bake (RGBA16F, `mips` levels from `size`), in the
// renderer's blend order, with each probe's box: GPUs without ray tracing load them instead of
// capturing (README "Light probes", "Without ray tracing"). Texels: for each mip, for each probe,
// for each face (+X, -X, +Y, -Y, +Z, -Z), (size >> mip)^2 RGBA16F texels.
struct BakedReflections {
    struct Probe {
        glm::vec3 position{0.0f};
        glm::vec3 size{0.0f};
    };
    bool valid = false;
    std::uint32_t size = 0, mips = 0;
    std::vector<Probe> probes;
    std::vector<std::uint16_t> texels;
};

// A loaded bake: pages of irradiance (BC6H or RGB9E5, E / pi) and dominant direction (RGBA8:
// direction x directionality, * 0.5 + 0.5), the instances and the probes.
struct LightmapBundle {
    Mode mode = Mode::Indirect;
    std::uint32_t size = 0;    // page width and height (texels, a multiple of 4)
    std::uint32_t layers = 0;  // pages
    // Irradiance: BC6H blocks (`irradiance_bc6h`, bc6h::encoded_size(size, size) bytes per page) when
    // `bc6h`, else RGB9E5 texels (`irradiance`, size * size * layers). The loader decodes BC6H into
    // RGB9E5 on GPUs without BC texture compression (assets/LightmapFile.h).
    bool bc6h = false;
    std::vector<std::uint8_t> irradiance_bc6h;
    std::vector<std::uint32_t> irradiance;
    std::vector<std::uint32_t> direction;   // size * size * layers RGBA8 texels
    std::vector<InstanceRecord> instances;
    std::vector<TerrainRecord> terrains;  // at most one (the main terrain)
    BakedProbes probes;
    BakedReflections reflections;
    std::string folder;        // game-relative, for messages
};

}  // namespace engine::lightmap
