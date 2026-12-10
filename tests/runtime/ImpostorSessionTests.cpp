// mesh_renderer entities with an impostor (README "Impostors", "mesh_renderer entities"): they
// become static vegetation layers (no terrain needed), their instances reproduce the entities'
// poses, and the render world leaves them out of the regular meshes.

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <string>
#include <utility>

#include <glm/glm.hpp>

#include "TempGameFolder.h"
#include "runtime/GameSession.h"

using namespace engine;

namespace {

constexpr double kStep = 1.0 / 60.0;

// A one-triangle glTF (positions and 16-bit indices in a data URI), 2 m tall.
constexpr const char* kTriangle = R"({ "asset": { "version": "2.0" }, "scene": 0, "scenes": [ { "nodes": [0] } ],
    "nodes": [ { "mesh": 0 } ], "meshes": [ { "primitives": [ { "attributes": { "POSITION": 0 }, "indices": 1 } ] } ],
    "accessors": [
      { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 2, 0] },
      { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" } ],
    "bufferViews": [ { "buffer": 0, "byteOffset": 0, "byteLength": 36 }, { "buffer": 0, "byteOffset": 36, "byteLength": 6 } ],
    "buffers": [ { "byteLength": 44,
      "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAAEAAAAAAAAABAAIAAAA=" } ] })";

// vegetation_common.slang vegRotate (yaw about +Y, then the tilt of +Y to the up axis).
glm::vec3 veg_rotate(const vegetation::Instance& in, const glm::vec3& v) {
    const float s = std::sin(in.yaw), c = std::cos(in.yaw);
    const glm::vec3 r(c * v.x + s * v.z, v.y, -s * v.x + c * v.z);
    const glm::vec3 u = glm::normalize(glm::vec3(in.tilt_x, 1.0f, in.tilt_z));
    const glm::vec3 k(u.z, 0.0f, -u.x);
    return r * u.y + glm::cross(k, r) + k * (glm::dot(k, r) / (1.0f + u.y));
}

}  // namespace

TEST_CASE("mesh_renderer impostors: static vegetation layers without a terrain, left out of the meshes",
          "[vegetation][session][impostor]") {
    test::TempGameFolder game;
    game.write("assets/rock.gltf", kTriangle);
    game.write("assets/hut.gltf", kTriangle);
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "cam", "camera": {}, "transform": { "position": [0, 2, 10] } },
        { "id": "r1", "transform": { "position": [5, 0, 1], "rotation": [10, 40, -5], "scale": 2 },
          "mesh_renderer": { "model": "assets/rock.gltf", "impostor": true } },
        { "id": "r2", "transform": { "position": [-3, 1, 4], "rotation": [0, -120, 0] },
          "mesh_renderer": { "model": "assets/rock.gltf", "impostor": true } },
        { "id": "r3", "transform": { "position": [8, 0, 8] },
          "mesh_renderer": { "model": "assets/rock.gltf", "impostor": { "distance": 60, "frames": 6 } } },
        { "id": "hut", "transform": { "position": [0, 0, 0] }, "mesh_renderer": { "model": "assets/hut.gltf" } },
        { "id": "lying", "transform": { "position": [2, 0, 0], "rotation": [90, 0, 0] },
          "mesh_renderer": { "model": "assets/rock.gltf", "impostor": true } },
        { "id": "crate", "transform": { "position": [0, 5, 0] }, "rigid_body": { "type": "dynamic" },
          "collider": { "shape": "box" }, "mesh_renderer": { "model": "assets/rock.gltf", "impostor": true } }
    ] })");
    GameSession s;
    GameSessionDesc d;
    d.game_folder = game.path();
    d.start_scene = "scenes/main.json";
    d.hot_reload = false;
    REQUIRE(s.init(d));
    s.fixed_update(kStep);
    s.update(kStep, 1.0);

    // Two static layers (different impostor settings), no terrain needed.
    const SceneRenderAssets a = s.render_assets();
    CHECK_FALSE(a.terrain.enabled);
    REQUIRE(a.vegetation.enabled);
    CHECK_FALSE(a.vegetation.grass.enabled);
    REQUIRE(a.vegetation.layers.size() == 2);
    const RenderVegetationLayer& l0 = a.vegetation.layers[0];
    CHECK(l0.desc.model == "assets/rock.gltf");
    CHECK(l0.desc.impostor.enabled);
    CHECK(l0.desc.sway == 0.0f);
    CHECK(l0.model != kInvalidRenderModel);
    REQUIRE(l0.instances);
    REQUIRE(l0.instances->size() == 2);  // r1, r2 (the lying rock and the dynamic crate stay meshes)
    REQUIRE(a.vegetation.layers[1].instances);
    CHECK(a.vegetation.layers[1].instances->size() == 1);
    CHECK(a.vegetation.layers[1].desc.impostor.frames == 6);

    // The instance reproduces the entity's pose: model axes and origin.
    const auto& reg = s.scene().registry();
    for (const auto& [id, index] : {std::pair{"r1", 0}, std::pair{"r2", 1}}) {
        const glm::mat4 w = reg.get<Transform>(s.scene().find(id)).world();
        const vegetation::Instance& in = (*l0.instances)[static_cast<std::size_t>(index)];
        CHECK(glm::length(in.position - glm::vec3(w[3])) < 1e-4f);
        for (int axis = 0; axis < 3; ++axis) {
            glm::vec3 unit(0.0f);
            unit[axis] = 1.0f;
            const glm::vec3 got = veg_rotate(in, unit) * in.scale;
            INFO(id << " axis " << axis);
            CHECK(glm::length(got - glm::vec3(w[axis])) < 1e-3f);
        }
    }

    // The render world draws the hut, the lying rock and the crate as meshes, not the impostors.
    RenderWorld w;
    s.build_render_world(w);
    CHECK(w.meshes.size() == 3);
}
