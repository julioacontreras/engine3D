// Terrain queries (Phase 9a). World coordinates in metres; the scene's `terrain` components
// (docs/scene-format.md). The heights are the CPU copy that physics uses: terrain.height is
// the ground a character stands on.
//
// Several terrains (README "Several terrains"): every query looks at all of the scene's
// terrains; an optional last argument, the terrain entity's id, asks one of them only.
// Holes (README "Terrain holes"): a point on a removed triangle has no ground on that terrain.
//
// terrain.*:
//   terrain.exists([id]) -> bool                 the scene has a terrain (and it built)
//   terrain.count() -> integer                   terrains in the scene
//   terrain.ids() -> {string}                    their entity ids, in file order
//   terrain.height(x, z [, id]) -> number or nil world height of the ground at (x, z): the highest
//                                                terrain there that has no hole at the point;
//                                                nil outside every terrain's square
//   terrain.normal(x, z [, id]) -> vec3 or nil   smooth surface normal (unit, up) of that ground
//   terrain.at(x, z) -> string or nil            id of the terrain whose ground terrain.height gives
//   terrain.hole(x, z [, id]) -> bool            (x, z) lies on a hole of a terrain (and on no
//                                                other terrain's ground)
//   terrain.contains(x, z [, id]) -> bool        (x, z) lies on a terrain's square
//   terrain.size([id]) -> number                 side of the (first or named) square in metres
//   terrain.center([id]) -> vec3 or nil          world position of the square's centre at height 0

#include <cmath>
#include <format>
#include <optional>
#include <string>

#include "scripting/bindings/Bindings.h"
#include "simulation/TerrainHeightfield.h"

namespace engine::bindings {
namespace {

using TerrainRef = ScriptContext::TerrainRef;

float finite_arg(double v, const char* fn, const char* name) {
    if (!std::isfinite(v)) throw sol::error(std::format("{}: {} must be a finite number", fn, name));
    return static_cast<float>(v);
}

// The terrains a query looks at: all, or the one named (an unknown id is an error).
template <typename Fn>
void each_terrain(const ScriptHost::Impl& h, const sol::optional<std::string>& id, const char* fn, Fn&& visit) {
    bool found = false;
    for (const TerrainRef& t : h.context.terrains) {
        if (t.heights == nullptr) continue;
        if (id && t.id != *id) continue;
        found = true;
        if (!visit(t)) return;
    }
    if (id && !found) throw sol::error(std::format("{}: no terrain with the entity id \"{}\"", fn, *id));
}

struct Ground {
    const TerrainRef* terrain = nullptr;
    float height = 0.0f;
    glm::vec2 local{0.0f};
    bool hole = false;  // the point is on a hole of some terrain
};

Ground ground_at(const ScriptHost::Impl& h, double x, double z, const sol::optional<std::string>& id, const char* fn) {
    const float wx = finite_arg(x, fn, "x"), wz = finite_arg(z, fn, "z");
    Ground g;
    each_terrain(h, id, fn, [&](const TerrainRef& t) {
        const float lx = wx - t.origin.x, lz = wz - t.origin.z;
        if (!t.heights->contains(lx, lz)) return true;
        if (t.heights->hole_at(lx, lz)) {
            g.hole = true;
            return true;
        }
        const float height = t.origin.y + t.heights->height_at(lx, lz);
        if (g.terrain == nullptr || height > g.height) {
            g.terrain = &t;
            g.height = height;
            g.local = glm::vec2(lx, lz);
        }
        return true;
    });
    return g;
}

const TerrainRef* first_or_named(const ScriptHost::Impl& h, const sol::optional<std::string>& id, const char* fn) {
    const TerrainRef* out = nullptr;
    each_terrain(h, id, fn, [&](const TerrainRef& t) {
        out = &t;
        return false;
    });
    return out;
}

}  // namespace

void bind_terrain(ScriptHost::Impl& host) {
    ScriptHost::Impl* h = &host;
    sol::table terrain = host.lua.create_named_table("terrain");
    terrain["exists"] = [h](sol::optional<std::string> id) {
        if (!id) return h->context.terrains[0].heights != nullptr;
        for (const TerrainRef& t : h->context.terrains) {
            if (t.heights != nullptr && t.id == *id) return true;
        }
        return false;
    };
    terrain["count"] = [h]() {
        int n = 0;
        for (const TerrainRef& t : h->context.terrains) n += t.heights != nullptr ? 1 : 0;
        return n;
    };
    terrain["ids"] = [h](sol::this_state s) {
        sol::state_view lua(s);
        sol::table out = lua.create_table();
        int i = 1;
        for (const TerrainRef& t : h->context.terrains) {
            if (t.heights != nullptr) out[i++] = t.id;
        }
        return out;
    };
    terrain["contains"] = [h](double x, double z, sol::optional<std::string> id) {
        const char* fn = "terrain.contains(x, z)";
        const float wx = finite_arg(x, fn, "x"), wz = finite_arg(z, fn, "z");
        bool inside = false;
        each_terrain(*h, id, fn, [&](const TerrainRef& t) {
            inside = t.heights->contains(wx - t.origin.x, wz - t.origin.z);
            return !inside;
        });
        return inside;
    };
    terrain["height"] = [h](double x, double z, sol::optional<std::string> id) -> std::optional<float> {
        const Ground g = ground_at(*h, x, z, id, "terrain.height(x, z)");
        if (g.terrain == nullptr) return std::nullopt;
        return g.height;
    };
    terrain["normal"] = [h](double x, double z, sol::optional<std::string> id) -> std::optional<glm::vec3> {
        const Ground g = ground_at(*h, x, z, id, "terrain.normal(x, z)");
        if (g.terrain == nullptr) return std::nullopt;
        return g.terrain->heights->normal_at(g.local.x, g.local.y);
    };
    terrain["at"] = [h](double x, double z) -> std::optional<std::string> {
        const Ground g = ground_at(*h, x, z, sol::nullopt, "terrain.at(x, z)");
        if (g.terrain == nullptr) return std::nullopt;
        return g.terrain->id;
    };
    terrain["hole"] = [h](double x, double z, sol::optional<std::string> id) {
        const Ground g = ground_at(*h, x, z, id, "terrain.hole(x, z)");
        return g.hole && g.terrain == nullptr;
    };
    terrain["size"] = [h](sol::optional<std::string> id) {
        const TerrainRef* t = first_or_named(*h, id, "terrain.size()");
        return t != nullptr ? t->heights->size : 0.0f;
    };
    terrain["center"] = [h](sol::optional<std::string> id) -> std::optional<glm::vec3> {
        const TerrainRef* t = first_or_named(*h, id, "terrain.center()");
        if (t == nullptr) return std::nullopt;
        return t->origin + glm::vec3(0.5f * t->heights->size, 0.0f, 0.5f * t->heights->size);
    };
    // Run-time erosion (README "Run-time erosion").
    terrain["erode"] = [h](double x, double z, double radius, sol::optional<sol::table> options,
                           sol::optional<std::string> id) -> std::uint64_t {
        const char* fn = "terrain.erode(x, z, radius)";
        if (!h->context.terrain_erode) throw sol::error(std::format("{}: run-time erosion is not available here", fn));
        ScriptContext::TerrainErode r;
        r.center = glm::vec2(finite_arg(x, fn, "x"), finite_arg(z, fn, "z"));
        r.radius = finite_arg(radius, fn, "radius");
        // The terrain: the named one, else the first whose square holds the centre.
        bool found = false;
        for (std::size_t k = 0; k < h->context.terrains.size() && !found; ++k) {
            const TerrainRef& t = h->context.terrains[k];
            if (t.heights == nullptr) continue;
            if (id ? t.id == *id : t.heights->contains(r.center.x - t.origin.x, r.center.y - t.origin.z)) {
                r.index = k;
                found = true;
            }
        }
        if (!found) {
            if (id) throw sol::error(std::format("{}: no terrain with the entity id \"{}\"", fn, *id));
            return 0;  // off every terrain: nothing to erode
        }
        r.droplets = 2000;
        if (options) {
            const sol::table& o = *options;
            auto num = [&](const char* key, double lo, double hi, double fallback) {
                const sol::object v = o[key];
                if (!v.valid() || v.get_type() == sol::type::lua_nil) return fallback;
                if (v.get_type() != sol::type::number) throw sol::error(std::format("{}: {} must be a number", fn, key));
                const double d = v.as<double>();
                if (!std::isfinite(d) || d < lo || d > hi) {
                    throw sol::error(std::format("{}: {} must be between {} and {}", fn, key, lo, hi));
                }
                return d;
            };
            terrain::TerrainErosion& e = r.params;
            r.droplets = static_cast<std::uint32_t>(num("droplets", 0, 1.0e6, r.droplets));
            e.thermal_iterations = static_cast<std::uint32_t>(num("thermal", 0, 200, 0));
            e.strength = static_cast<float>(num("strength", 0, 4, e.strength));
            e.steps = static_cast<std::uint32_t>(num("steps", 8, 256, e.steps));
            e.inertia = static_cast<float>(num("inertia", 0, 0.95, e.inertia));
            e.capacity = static_cast<float>(num("capacity", 0, 64, e.capacity));
            e.erode = static_cast<float>(num("erode", 0, 1, e.erode));
            e.deposit = static_cast<float>(num("deposit", 0, 1, e.deposit));
            e.evaporate = static_cast<float>(num("evaporate", 0, 0.5, e.evaporate));
            e.radius = static_cast<float>(num("brush", 1, 8, e.radius));
            e.talus = static_cast<float>(num("talus", 1, 89, e.talus));
            e.thermal_rate = static_cast<float>(num("thermal_rate", 0, 1, e.thermal_rate));
            r.seed = static_cast<std::uint32_t>(num("seed", 0, 4294967295.0, 0));
        }
        std::string error;
        const std::uint64_t request = h->context.terrain_erode(r, error);
        if (request == 0) throw sol::error(std::format("{}: {}", fn, error));
        return request;
    };
    terrain["erosion_pending"] = [h]() -> std::size_t {
        return h->context.terrain_erosion_pending ? h->context.terrain_erosion_pending() : 0;
    };
}

}  // namespace engine::bindings
