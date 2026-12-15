#include <catch2/catch_test_macros.hpp>

#include <algorithm>

#include "ecs/TransformSystem.h"
#include "scene/SceneSerializer.h"

using namespace engine;

namespace {

constexpr const char* kFullScene = R"({
  "format_version": 1,
  "name": "Test",
  "entities": [
    { "id": "sky", "environment": { "hdri": "assets/sky.hdr", "rotation": 90, "exposure": -0.5 } },
    { "id": "child", "parent": "table", "transform": { "position": [0, 1, 0] } },
    { "id": "table", "name": "Table", "tags": ["furniture", "solid", "solid"],
      "transform": { "position": [1, 2, 3], "rotation": [10, 20, 30], "scale": 2 },
      "mesh_renderer": { "model": "assets/Table/Table.glb", "mesh": 1, "casts_shadows": false, "virtual_geometry": false } },
    { "id": "cam", "transform": { "position": [0, 1, 5] }, "camera": { "fov": 60, "near": 0.1, "far": 500, "active": true } },
    { "id": "sun", "transform": { "rotation": [-45, 30, 0] },
      "light": { "type": "directional", "color": [1, 0.9, 0.8], "intensity": 5 } },
    { "id": "lamp", "transform": { "position": [0, 3, 0], "scale": [1, 2, 3] },
      "light": { "type": "spot", "intensity": 100, "range": 10, "inner_cone": 10, "outer_cone": 30, "casts_shadows": false, "enabled": false } },
    { "id": 42, "name": "Spinner",
      "script": { "path": "scripts/spin.lua", "properties": { "speed": 1.5, "axis": [0, 1, 0], "label": "x", "on": true, "nested": { "a": 1 } } } }
  ]
})";

bool has_message(const std::vector<std::string>& messages, std::string_view needle) {
    return std::any_of(messages.begin(), messages.end(),
                       [&](const std::string& m) { return m.find(needle) != std::string::npos; });
}

bool near(const glm::vec3& a, const glm::vec3& b) { return glm::all(glm::lessThan(glm::abs(a - b), glm::vec3(1e-4f))); }

// Semantic comparison of two scenes (ids, hierarchy, components; floats with tolerance).
void require_same(const Scene& a, const Scene& b) {
    REQUIRE(a.name == b.name);
    REQUIRE(a.entity_count() == b.entity_count());
    for (auto [e, id] : a.registry().view<const EntityId>().each()) {
        const entt::entity f = b.find(id.value);
        INFO(id.value);
        REQUIRE(f != entt::null);
        REQUIRE(a.id_of(a.parent(e)) == b.id_of(b.parent(f)));
        const auto& ta = a.registry().get<Transform>(e);
        const auto& tb = b.registry().get<Transform>(f);
        REQUIRE(near(ta.position(), tb.position()));
        REQUIRE(near(ta.scale(), tb.scale()));
        REQUIRE(std::abs(glm::dot(ta.rotation(), tb.rotation())) > 0.99999f);
        const auto* na = a.registry().try_get<Name>(e);
        const auto* nb = b.registry().try_get<Name>(f);
        REQUIRE((na == nullptr) == (nb == nullptr));
        if (na) REQUIRE(na->value == nb->value);
        const auto* ma = a.registry().try_get<MeshRenderer>(e);
        const auto* mb = b.registry().try_get<MeshRenderer>(f);
        REQUIRE((ma == nullptr) == (mb == nullptr));
        if (ma) {
            REQUIRE(ma->model == mb->model);
            REQUIRE(ma->mesh_index == mb->mesh_index);
            REQUIRE(ma->casts_shadows == mb->casts_shadows);
            REQUIRE(ma->virtual_geometry == mb->virtual_geometry);
        }
        const auto* ga = a.registry().try_get<Tags>(e);
        const auto* gb = b.registry().try_get<Tags>(f);
        REQUIRE((ga == nullptr) == (gb == nullptr));
        if (ga) REQUIRE(ga->values == gb->values);
        const auto* ca = a.registry().try_get<Camera>(e);
        const auto* cb = b.registry().try_get<Camera>(f);
        REQUIRE((ca == nullptr) == (cb == nullptr));
        if (ca) REQUIRE((ca->fov_y_degrees == cb->fov_y_degrees && ca->far_plane == cb->far_plane));
        const auto* la = a.registry().try_get<Light>(e);
        const auto* lb = b.registry().try_get<Light>(f);
        REQUIRE((la == nullptr) == (lb == nullptr));
        if (la) {
            REQUIRE(la->type == lb->type);
            REQUIRE(near(la->color, lb->color));
            REQUIRE(la->intensity == lb->intensity);
            REQUIRE(la->outer_cone_degrees == lb->outer_cone_degrees);
            REQUIRE(la->casts_shadows == lb->casts_shadows);
            REQUIRE(la->enabled == lb->enabled);
        }
        const auto* ea = a.registry().try_get<EnvironmentSettings>(e);
        const auto* eb = b.registry().try_get<EnvironmentSettings>(f);
        REQUIRE((ea == nullptr) == (eb == nullptr));
        if (ea) REQUIRE((ea->hdri == eb->hdri && ea->rotation_degrees == eb->rotation_degrees));
        const auto* sa = a.registry().try_get<Script>(e);
        const auto* sb = b.registry().try_get<Script>(f);
        REQUIRE((sa == nullptr) == (sb == nullptr));
        if (sa) REQUIRE((sa->path == sb->path && sa->properties == sb->properties));
    }
}

}  // namespace

TEST_CASE("A full scene loads every component", "[scene][json]") {
    const SceneLoadResult r = parse_scene(kFullScene, "scenes/test.json");
    INFO((r.errors.empty() ? std::string() : r.errors.front()));
    REQUIRE(r.clean());
    REQUIRE(r.warnings.empty());
    const Scene& s = *r.scene;
    REQUIRE(s.name == "Test");
    REQUIRE(s.entity_count() == 7);

    const auto table = s.find("table");
    const auto child = s.find("child");
    REQUIRE(s.parent(child) == table);  // parent declared after the child
    REQUIRE(near(s.registry().get<Transform>(child).world_position(), glm::vec3(1, 2, 3) +
                 quat_from_euler_degrees({10, 20, 30}) * glm::vec3(0, 2, 0)));
    const auto& m = s.registry().get<MeshRenderer>(table);
    REQUIRE(m.model == "assets/Table/Table.glb");
    REQUIRE(m.mesh_index == 1);
    REQUIRE_FALSE(m.casts_shadows);
    REQUIRE_FALSE(m.virtual_geometry);
    REQUIRE(s.registry().get<Name>(table).value == "Table");
    REQUIRE(s.registry().get<Camera>(s.find("cam")).fov_y_degrees == 60.0f);
    const auto& tags = s.registry().get<Tags>(table).values;
    REQUIRE(tags == std::vector<std::string>{"furniture", "solid"});  // duplicates removed
    REQUIRE_FALSE(s.registry().all_of<Tags>(child));
    REQUIRE_FALSE(s.registry().get<Light>(s.find("lamp")).enabled);
    REQUIRE(s.registry().get<Light>(s.find("sun")).enabled);
    REQUIRE(s.registry().get<Light>(s.find("lamp")).type == LightType::Spot);
    REQUIRE(s.registry().get<EnvironmentSettings>(s.find("sky")).exposure_ev == -0.5f);
    const auto& script = s.registry().get<Script>(s.find("42"));  // integer id
    REQUIRE(script.path == "scripts/spin.lua");
    REQUIRE(*script.properties.find("speed")->as_number() == 1.5);
    REQUIRE(script.properties.find("axis")->as_array()->size() == 3);
    REQUIRE(*script.properties.find("nested")->find("a")->as_number() == 1.0);
}

TEST_CASE("Load -> save -> load gives the same scene; save is stable", "[scene][json]") {
    const SceneLoadResult first = parse_scene(kFullScene, "a.json");
    REQUIRE(first.clean());
    const std::string saved = serialize_scene(*first.scene);
    const SceneLoadResult second = parse_scene(saved, "b.json");
    INFO(saved);
    REQUIRE(second.clean());
    REQUIRE(second.warnings.empty());
    require_same(*first.scene, *second.scene);
    REQUIRE(serialize_scene(*second.scene) == saved);  // a second round trip changes nothing
    // Readable output: tidy floats, ids, parents, Euler degrees.
    REQUIRE(saved.find("\"format_version\": 1") != std::string::npos);
    REQUIRE(saved.find("\"parent\": \"table\"") != std::string::npos);
    REQUIRE(saved.find("\"tags\": [") != std::string::npos);
    REQUIRE(saved.find("0.9,") != std::string::npos);
    REQUIRE(saved.find("0.899999") == std::string::npos);
}

TEST_CASE("Fatal problems: no scene, a message that says where and what", "[scene][json]") {
    auto r = parse_scene("{\n  \"entities\": [,]\n}", "scenes/bad.json");
    REQUIRE_FALSE(r.ok());
    REQUIRE(r.errors.size() == 1);
    REQUIRE(r.errors[0].starts_with("scenes/bad.json: line 2, column"));

    r = parse_scene("[]", "s.json");
    REQUIRE_FALSE(r.ok());
    REQUIRE(has_message(r.errors, "top level must be an object"));

    r = parse_scene(R"({ "format_version": 2, "entities": [] })", "s.json");
    REQUIRE_FALSE(r.ok());
    REQUIRE(has_message(r.errors, "s.json: format_version: 2 is newer than this engine supports"));

    r = parse_scene(R"({ "format_version": 1, "entities": {} })", "s.json");
    REQUIRE_FALSE(r.ok());
    REQUIRE(has_message(r.errors, "s.json: entities: expected an array"));
}

TEST_CASE("Value errors name the key path and the entity; the rest still loads", "[scene][json]") {
    const auto r = parse_scene(R"({
      "format_version": 1,
      "entities": [
        { "id": "a", "transform": { "position": "1,2,3" } },
        { "id": "b", "transform": { "position": [1, 2] }, "camera": { "fov": 500 } },
        { "id": "a" },
        { "name": "no id" },
        { "id": "c", "parent": "ghost", "mesh_renderer": { "mesh": 0 } },
        { "id": "d", "light": { "type": "laser" }, "script": { "path": "/etc/passwd.lua" } },
        { "id": "e", "script": { "path": "scripts/x.txt" } },
        { "id": "f", "mesh_renderer": { "model": "C:\\x.glb" } }
      ]
    })",
                              "scenes/main.json");
    REQUIRE(r.ok());
    const auto& e = r.errors;
    REQUIRE(has_message(e, "scenes/main.json: entities[0] (id \"a\").transform.position: expected an array of 3 "
                           "numbers such as [0, 1, 0], got the string \"1,2,3\""));
    REQUIRE(has_message(e, "entities[1] (id \"b\").transform.position: expected an array of 3 numbers such as [0, 1, "
                           "0], got an array of 2 values"));
    REQUIRE(has_message(e, "entities[1] (id \"b\").camera.fov: expected a number in [1, 179] of degrees, got 500"));
    REQUIRE(has_message(e, "entities[2].id: \"a\" is already used by another entity"));
    REQUIRE(has_message(e, "entities[3]: missing \"id\""));
    REQUIRE(has_message(e, "entities[4] (id \"c\").parent: no entity has the id \"ghost\""));
    REQUIRE(has_message(e, "entities[4] (id \"c\").mesh_renderer.model: missing"));
    REQUIRE(has_message(e, "entities[5] (id \"d\").light.type: expected \"directional\", \"point\" or \"spot\""));
    REQUIRE(has_message(e, "entities[5] (id \"d\").script.path: \"/etc/passwd.lua\" is an absolute path"));
    REQUIRE(has_message(e, "entities[6] (id \"e\").script.path: \"scripts/x.txt\" is not a Lua file"));
    REQUIRE(has_message(e, "entities[7] (id \"f\").mesh_renderer.model"));
    const Scene& s = *r.scene;
    REQUIRE(s.entity_count() == 6);  // a, b, c, d, e, f
    REQUIRE(s.parent(s.find("c")) == entt::null);
    REQUIRE_FALSE(s.registry().all_of<MeshRenderer>(s.find("c")));
    REQUIRE(s.registry().get<Camera>(s.find("b")).fov_y_degrees == 45.0f);  // default kept
}

TEST_CASE("Warnings: unknown keys (typos), missing version, second environment", "[scene][json]") {
    const auto r = parse_scene(R"({
      "entitis": [],
      "entities": [
        { "id": "a", "tranform": {}, "transform": { "postion": [0, 0, 0] } },
        { "id": "e1", "environment": {} },
        { "id": "e2", "environment": {} }
      ]
    })",
                              "s.json");
    REQUIRE(r.clean());
    const auto& w = r.warnings;
    REQUIRE(has_message(w, "s.json: format_version: missing; assuming 1"));
    REQUIRE(has_message(w, "s.json: entitis: unknown key, ignored (known keys: format_version, name, preload_effects, preload_sounds, entities)"));
    REQUIRE(has_message(w, "entities[0] (id \"a\").tranform: unknown key"));
    REQUIRE(has_message(w, "entities[0] (id \"a\").transform.postion: unknown key, ignored (known keys: position, "
                           "rotation, scale)"));
    REQUIRE(has_message(w, "entities[2] (id \"e2\").environment: a scene has one environment"));
}

TEST_CASE("Parent cycles are reported, not followed", "[scene][json]") {
    const auto r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "a", "parent": "b" }, { "id": "b", "parent": "a" } ] })",
                              "s.json");
    REQUIRE(r.ok());
    REQUIRE(has_message(r.errors, "cycle"));
}

TEST_CASE("Bad tags are reported and skipped", "[scene][json]") {
    const auto r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "a", "tags": "coin" },
        { "id": "b", "tags": ["ok", 3, ""] }
    ] })",
                              "scenes/main.json");
    REQUIRE(r.ok());
    REQUIRE(has_message(r.errors, "entities[0] (id \"a\").tags: expected an array of strings"));
    REQUIRE(has_message(r.errors, "entities[1] (id \"b\").tags[1]: expected a non-empty string"));
    REQUIRE(has_message(r.errors, "entities[1] (id \"b\").tags[2]: expected a non-empty string"));
    REQUIRE_FALSE(r.scene->registry().all_of<Tags>(r.scene->find("a")));
    REQUIRE(r.scene->registry().get<Tags>(r.scene->find("b")).values == std::vector<std::string>{"ok"});
}
