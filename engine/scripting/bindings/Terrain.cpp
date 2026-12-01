// Terrain queries (Phase 9a). World coordinates in metres; the scene's `terrain` component
// (docs/scene-format.md). The heights are the CPU copy that physics uses: terrain.height is
// the ground a character stands on.
//
// terrain.*:
//   terrain.exists() -> bool                 the scene has a terrain (and it built)
//   terrain.height(x, z) -> number or nil    world height of the ground at (x, z); nil outside
//                                            the terrain's square (or without a terrain)
//   terrain.normal(x, z) -> vec3 or nil      smooth surface normal (unit, up) at (x, z); nil outside
//   terrain.contains(x, z) -> bool           (x, z) lies on the terrain's square
//   terrain.size() -> number                 side of the square in metres (0 without a terrain)
//   terrain.center() -> vec3 or nil          world position of the square's centre at height 0

#include <cmath>
#include <format>
#include <optional>

#include "scripting/bindings/Bindings.h"
#include "simulation/TerrainHeightfield.h"

namespace engine::bindings {
namespace {

float finite_arg(double v, const char* fn, const char* name) {
    if (!std::isfinite(v)) throw sol::error(std::format("{}: {} must be a finite number", fn, name));
    return static_cast<float>(v);
}

}  // namespace

void bind_terrain(ScriptHost::Impl& host) {
    ScriptHost::Impl* h = &host;
    sol::table terrain = host.lua.create_named_table("terrain");
    terrain["exists"] = [h]() { return h->context.terrain != nullptr; };
    terrain["contains"] = [h](double x, double z) {
        const terrain::TerrainHeightfield* t = h->context.terrain;
        if (t == nullptr) return false;
        const glm::vec3 o = h->context.terrain_origin;
        return t->contains(finite_arg(x, "terrain.contains(x, z)", "x") - o.x,
                           finite_arg(z, "terrain.contains(x, z)", "z") - o.z);
    };
    terrain["height"] = [h](double x, double z) -> std::optional<float> {
        const terrain::TerrainHeightfield* t = h->context.terrain;
        if (t == nullptr) return std::nullopt;
        const glm::vec3 o = h->context.terrain_origin;
        const float lx = finite_arg(x, "terrain.height(x, z)", "x") - o.x;
        const float lz = finite_arg(z, "terrain.height(x, z)", "z") - o.z;
        if (!t->contains(lx, lz)) return std::nullopt;
        return o.y + t->height_at(lx, lz);
    };
    terrain["normal"] = [h](double x, double z) -> std::optional<glm::vec3> {
        const terrain::TerrainHeightfield* t = h->context.terrain;
        if (t == nullptr) return std::nullopt;
        const glm::vec3 o = h->context.terrain_origin;
        const float lx = finite_arg(x, "terrain.normal(x, z)", "x") - o.x;
        const float lz = finite_arg(z, "terrain.normal(x, z)", "z") - o.z;
        if (!t->contains(lx, lz)) return std::nullopt;
        return t->normal_at(lx, lz);
    };
    terrain["size"] = [h]() { return h->context.terrain != nullptr ? h->context.terrain->size : 0.0f; };
    terrain["center"] = [h]() -> std::optional<glm::vec3> {
        const terrain::TerrainHeightfield* t = h->context.terrain;
        if (t == nullptr) return std::nullopt;
        return h->context.terrain_origin + glm::vec3(0.5f * t->size, 0.0f, 0.5f * t->size);
    };
}

}  // namespace engine::bindings
