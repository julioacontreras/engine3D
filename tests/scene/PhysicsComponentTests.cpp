#include <catch2/catch_test_macros.hpp>

#include <algorithm>

#include "scene/SceneSerializer.h"

using namespace engine;

namespace {

constexpr const char* kPhysicsScene = R"({
  "format_version": 1,
  "entities": [
    { "id": "level", "mesh_renderer": { "model": "assets/Level.glb" }, "collider": { "mesh": true } },
    { "id": "rock", "mesh_renderer": { "model": "assets/Rock.glb" },
      "rigid_body": { "type": "dynamic", "mass": 40 }, "collider": { "shape": "convex_hull", "mesh": true } },
    { "id": "crate", "transform": { "position": [0, 3, 0] },
      "rigid_body": { "type": "dynamic", "mass": 12.5, "velocity": [1, 0, 0], "angular_velocity": [0, 90, 0],
                      "linear_damping": 0.1, "angular_damping": 0.2, "gravity_scale": 0.5,
                      "lock_position": ["z"], "lock_rotation": ["x", "z"], "continuous": true },
      "collider": { "shape": "box", "size": [1, 2, 3], "offset": [0, 0.5, 0], "rotation": [0, 45, 0],
                    "material": { "friction": 0.8, "restitution": 0.3 }, "layer": "debris",
                    "collides_with": ["static", "default"] } },
    { "id": "ball", "rigid_body": {}, "collider": { "shape": "sphere", "radius": 0.25 } },
    { "id": "pill", "rigid_body": { "type": "kinematic" }, "collider": { "shape": "capsule", "radius": 0.3, "height": 2 } },
    { "id": "hull", "collider": { "shape": "convex_hull", "points": [[0,0,0],[1,0,0],[0,1,0],[0,0,1]] } },
    { "id": "zone", "collider": { "shape": "box", "size": [4, 2, 4], "is_trigger": true } },
    { "id": "player", "character": { "radius": 0.35, "height": 1.75, "step_height": 0.4, "max_slope": 45, "mass": 80,
                                     "collides_with": ["static", "trigger"] } }
  ]
})";

bool has_message(const std::vector<std::string>& messages, std::string_view needle) {
    return std::any_of(messages.begin(), messages.end(),
                       [&](const std::string& m) { return m.find(needle) != std::string::npos; });
}

template <typename T>
const T& get(const Scene& s, std::string_view id) {
    const T* c = s.registry().try_get<T>(s.find(id));
    REQUIRE(c != nullptr);
    return *c;
}

void require_same_physics(const Scene& a, const Scene& b) {
    for (auto [e, id] : a.registry().view<const EntityId>().each()) {
        const entt::entity f = b.find(id.value);
        REQUIRE(f != entt::null);
        const auto& ra = a.registry();
        const auto& rb = b.registry();
        REQUIRE(ra.all_of<RigidBody>(e) == rb.all_of<RigidBody>(f));
        REQUIRE(ra.all_of<Collider>(e) == rb.all_of<Collider>(f));
        REQUIRE(ra.all_of<CharacterController>(e) == rb.all_of<CharacterController>(f));
        if (const RigidBody* x = ra.try_get<RigidBody>(e)) {
            const RigidBody& y = rb.get<RigidBody>(f);
            REQUIRE(x->type == y.type);
            REQUIRE(x->mass == y.mass);
            REQUIRE(x->velocity == y.velocity);
            REQUIRE(x->angular_velocity == y.angular_velocity);
            REQUIRE(x->linear_damping == y.linear_damping);
            REQUIRE(x->angular_damping == y.angular_damping);
            REQUIRE(x->gravity_scale == y.gravity_scale);
            REQUIRE(x->lock_position == y.lock_position);
            REQUIRE(x->lock_rotation == y.lock_rotation);
            REQUIRE(x->continuous == y.continuous);
        }
        if (const Collider* x = ra.try_get<Collider>(e)) {
            const Collider& y = rb.get<Collider>(f);
            REQUIRE(x->shape == y.shape);
            REQUIRE(x->from_model == y.from_model);
            REQUIRE(x->size == y.size);
            REQUIRE(x->radius == y.radius);
            REQUIRE(x->height == y.height);
            REQUIRE(x->points == y.points);
            REQUIRE(x->offset == y.offset);
            REQUIRE(x->rotation == y.rotation);
            REQUIRE(x->is_trigger == y.is_trigger);
            REQUIRE(x->friction == y.friction);
            REQUIRE(x->restitution == y.restitution);
            REQUIRE(x->layer == y.layer);
            REQUIRE(x->collides_with == y.collides_with);
        }
        if (const CharacterController* x = ra.try_get<CharacterController>(e)) {
            const CharacterController& y = rb.get<CharacterController>(f);
            REQUIRE(x->radius == y.radius);
            REQUIRE(x->height == y.height);
            REQUIRE(x->step_height == y.step_height);
            REQUIRE(x->max_slope == y.max_slope);
            REQUIRE(x->mass == y.mass);
            REQUIRE(x->layer == y.layer);
            REQUIRE(x->collides_with == y.collides_with);
        }
    }
}

}  // namespace

TEST_CASE("Physics components load with every key", "[scene][json][physics]") {
    const SceneLoadResult r = parse_scene(kPhysicsScene, "scenes/p.json");
    INFO((r.errors.empty() ? std::string() : r.errors.front()));
    REQUIRE(r.clean());
    REQUIRE(r.warnings.empty());
    const Scene& s = *r.scene;

    const Collider& level = get<Collider>(s, "level");
    REQUIRE(level.from_model);
    REQUIRE(level.shape == ColliderShape::Mesh);
    REQUIRE_FALSE(s.registry().all_of<RigidBody>(s.find("level")));  // static by default

    const Collider& rock = get<Collider>(s, "rock");
    REQUIRE(rock.from_model);
    REQUIRE(rock.shape == ColliderShape::ConvexHull);

    const RigidBody& crate = get<RigidBody>(s, "crate");
    REQUIRE(crate.type == RigidBodyType::Dynamic);
    REQUIRE(crate.mass == 12.5f);
    REQUIRE(crate.velocity == glm::vec3(1, 0, 0));
    REQUIRE(crate.angular_velocity == glm::vec3(0, 90, 0));
    REQUIRE(crate.gravity_scale == 0.5f);
    REQUIRE(crate.lock_position == glm::bvec3(false, false, true));
    REQUIRE(crate.lock_rotation == glm::bvec3(true, false, true));
    REQUIRE(crate.continuous);
    const Collider& crate_c = get<Collider>(s, "crate");
    REQUIRE(crate_c.shape == ColliderShape::Box);
    REQUIRE(crate_c.size == glm::vec3(1, 2, 3));
    REQUIRE(crate_c.offset == glm::vec3(0, 0.5f, 0));
    REQUIRE(crate_c.rotation == glm::vec3(0, 45, 0));
    REQUIRE(crate_c.friction == 0.8f);
    REQUIRE(crate_c.restitution == 0.3f);
    REQUIRE(crate_c.layer == 4);
    REQUIRE(crate_c.collides_with == ((1u << kLayerStatic) | (1u << kLayerDefault)));

    REQUIRE(get<RigidBody>(s, "ball").type == RigidBodyType::Dynamic);  // the default type
    REQUIRE(get<Collider>(s, "ball").radius == 0.25f);
    REQUIRE(get<RigidBody>(s, "pill").type == RigidBodyType::Kinematic);
    REQUIRE(get<Collider>(s, "pill").height == 2.0f);
    REQUIRE(get<Collider>(s, "hull").points.size() == 4);
    REQUIRE(get<Collider>(s, "zone").is_trigger);
    REQUIRE(get<Collider>(s, "zone").layer == kLayerUnset);

    const CharacterController& player = get<CharacterController>(s, "player");
    REQUIRE(player.radius == 0.35f);
    REQUIRE(player.height == 1.75f);
    REQUIRE(player.step_height == 0.4f);
    REQUIRE(player.max_slope == 45.0f);
    REQUIRE(player.mass == 80.0f);
    REQUIRE(player.layer == kLayerCharacter);
    REQUIRE(player.collides_with == ((1u << kLayerStatic) | (1u << kLayerTrigger)));
}

TEST_CASE("Physics components survive load -> save -> load; save is stable", "[scene][json][physics]") {
    const SceneLoadResult a = parse_scene(kPhysicsScene, "a.json");
    REQUIRE(a.clean());
    const std::string text = serialize_scene(*a.scene);
    const SceneLoadResult b = parse_scene(text, "b.json");
    INFO(text);
    REQUIRE(b.clean());
    REQUIRE(b.warnings.empty());
    require_same_physics(*a.scene, *b.scene);
    REQUIRE(serialize_scene(*b.scene) == text);
    // Defaults are left out.
    REQUIRE(text.find("\"linear_damping\": 0.05") == std::string::npos);
    REQUIRE(text.find("\"is_trigger\": false") == std::string::npos);
}

TEST_CASE("Physics component errors say where and what was done instead", "[scene][json][physics]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "a", "rigid_body": { "type": "floaty", "mass": -1 }, "collider": { "shape": "cube", "size": [1, 0, 1] } },
        { "id": "b", "rigid_body": { "type": "dynamic" } },
        { "id": "c", "collider": { "mesh": true } },
        { "id": "d", "character": { "radius": 0.5, "height": 0.6 }, "collider": { "shape": "sphere" } },
        { "id": "e", "collider": { "shape": "capsule", "radius": 1, "height": 1, "layer": "walls",
                                   "collides_with": ["static", 9], "material": { "bounce": 1 } } },
        { "id": "f", "collider": { "shape": "convex_hull", "points": [[0, 0, 0]] } },
        { "id": "g", "mesh_renderer": { "model": "assets/M.glb" }, "rigid_body": { "type": "dynamic" },
          "collider": { "mesh": true } },
        { "id": "h", "rigid_body": { "lock_position": ["x", "y", "z"], "lock_rotation": ["x", "y", "z", "w"] },
          "collider": {} }
    ] })", "scenes/bad.json");
    REQUIRE(r.ok());
    const auto& e = r.errors;
    INFO(e.size());
    REQUIRE(has_message(e, "entities[0] (id \"a\").rigid_body.type: expected \"dynamic\", \"kinematic\" or \"static\", "
                           "got the string \"floaty\"; using \"dynamic\""));
    REQUIRE(has_message(e, "entities[0] (id \"a\").rigid_body.mass: expected a number in"));
    REQUIRE(has_message(e, "entities[0] (id \"a\").collider.shape: expected \"box\", \"sphere\""));
    REQUIRE(has_message(e, "entities[0] (id \"a\").collider.size: every size must be more than 0"));
    REQUIRE(has_message(e, "entities[1] (id \"b\").rigid_body: a rigid_body needs a collider"));
    REQUIRE(has_message(e, "entities[2] (id \"c\").collider.mesh: a model collider uses the entity's mesh_renderer"));
    REQUIRE(has_message(e, "entities[3] (id \"d\").character.height: the height (0.6) includes both caps"));
    REQUIRE(has_message(e, "entities[3] (id \"d\").character: an entity with a character cannot also have"));
    REQUIRE(has_message(e, "entities[4] (id \"e\").collider.height: a capsule's height (1)"));
    REQUIRE(has_message(e, "entities[4] (id \"e\").collider.layer: expected a layer name (\"default\", \"static\""));
    REQUIRE(has_message(e, "entities[4] (id \"e\").collider.collides_with[1]: expected a layer name"));
    REQUIRE(has_message(e, "entities[5] (id \"f\").collider.points: a convex hull needs \"points\" (at least 4"));
    REQUIRE(has_message(e, "entities[6] (id \"g\").collider.shape: a triangle mesh cannot be dynamic"));
    REQUIRE(has_message(e, "entities[7] (id \"h\").rigid_body.lock_rotation[3]: expected \"x\", \"y\" or \"z\""));
    REQUIRE(has_message(e, "entities[7] (id \"h\").rigid_body.lock_rotation: every axis is locked"));
    REQUIRE(has_message(r.warnings, "entities[4] (id \"e\").collider.material.bounce: unknown key"));

    const Scene& s = *r.scene;
    REQUIRE(get<Collider>(s, "a").shape == ColliderShape::Box);  // defaults instead
    REQUIRE(get<Collider>(s, "a").size == glm::vec3(1.0f));
    REQUIRE_FALSE(s.registry().all_of<RigidBody>(s.find("b")));
    REQUIRE_FALSE(s.registry().all_of<Collider>(s.find("c")));
    REQUIRE(get<CharacterController>(s, "d").height == 1.0f);
    REQUIRE_FALSE(s.registry().all_of<Collider>(s.find("d")));
    REQUIRE(get<Collider>(s, "e").height == 2.0f);
    REQUIRE(get<Collider>(s, "e").collides_with == (1u << kLayerStatic));
    REQUIRE_FALSE(s.registry().all_of<Collider>(s.find("f")));
    REQUIRE(get<Collider>(s, "g").shape == ColliderShape::ConvexHull);
    REQUIRE_FALSE(glm::any(get<RigidBody>(s, "h").lock_position));
}
