#include <catch2/catch_test_macros.hpp>

#include <algorithm>

#include "scene/SceneSerializer.h"

using namespace engine;

namespace {

bool has_message(const std::vector<std::string>& messages, std::string_view needle) {
    return std::any_of(messages.begin(), messages.end(),
                       [&](const std::string& m) { return m.find(needle) != std::string::npos; });
}

constexpr const char* kScene = R"({
  "format_version": 1,
  "preload_effects": ["builtin:magic_impact", "effects/hit.json", "builtin:magic_impact"],
  "entities": [
    { "id": "sky", "environment": { "wind": [2, 0, -1] } },
    { "id": "fire", "transform": { "position": [1, 0, 2] },
      "particles": { "effect": "effects/campfire.json" } },
    { "id": "torch", "particles": { "effect": "builtin:fire", "play_on_start": false, "loop": false,
        "rate_scale": 0.5, "tint": [1, 0.5, 0.25, 0.75], "intensity": 2, "scale": 0.5, "offset": [0, 1.5, 0],
        "auto_destroy": true } }
  ]
})";

}  // namespace

TEST_CASE("Particles component: defaults and every field", "[scene][effects]") {
    SceneLoadResult r = parse_scene(kScene, "s.json");
    REQUIRE(r.clean());
    REQUIRE(r.warnings.empty());
    Scene& scene = *r.scene;

    const Particles& fire = scene.registry().get<Particles>(scene.find("fire"));
    REQUIRE(fire.effect == "effects/campfire.json");
    REQUIRE(fire.play_on_start);
    REQUIRE(fire.playing);
    REQUIRE(fire.loop == Particles::LoopOverride::Effect);
    REQUIRE(fire.rate_scale == 1.0f);
    REQUIRE(fire.tint == glm::vec4(1.0f));
    REQUIRE(fire.scale == 1.0f);
    REQUIRE_FALSE(fire.auto_destroy);

    const Particles& torch = scene.registry().get<Particles>(scene.find("torch"));
    REQUIRE(torch.effect == "builtin:fire");
    REQUIRE_FALSE(torch.play_on_start);
    REQUIRE_FALSE(torch.playing);
    REQUIRE(torch.loop == Particles::LoopOverride::Off);
    REQUIRE(torch.rate_scale == 0.5f);
    REQUIRE(torch.tint == glm::vec4(1.0f, 0.5f, 0.25f, 0.75f));
    REQUIRE(torch.intensity == 2.0f);
    REQUIRE(torch.scale == 0.5f);
    REQUIRE(torch.offset == glm::vec3(0, 1.5f, 0));
    REQUIRE(torch.auto_destroy);

    REQUIRE(scene.preload_effects == std::vector<std::string>{"builtin:magic_impact", "effects/hit.json"});
    const auto env = scene.registry().view<const EnvironmentSettings>().front();
    REQUIRE(scene.registry().get<EnvironmentSettings>(env).wind == glm::vec3(2, 0, -1));
}

TEST_CASE("Particles component: round trip through the serializer", "[scene][effects]") {
    SceneLoadResult a = parse_scene(kScene, "s.json");
    REQUIRE(a.clean());
    const std::string text = serialize_scene(*a.scene);
    SceneLoadResult b = parse_scene(text, "saved.json");
    REQUIRE(b.clean());
    REQUIRE(b.warnings.empty());
    REQUIRE(serialize_scene(*b.scene) == text);  // stable
    const Particles& torch = b.scene->registry().get<Particles>(b.scene->find("torch"));
    REQUIRE(torch.loop == Particles::LoopOverride::Off);
    REQUIRE(torch.tint == glm::vec4(1.0f, 0.5f, 0.25f, 0.75f));
    REQUIRE(torch.offset == glm::vec3(0, 1.5f, 0));
    REQUIRE_FALSE(torch.play_on_start);
    REQUIRE(b.scene->preload_effects == a.scene->preload_effects);
    // Defaults are not written.
    REQUIRE(text.find("\"rate_scale\": 1") == std::string::npos);
    const auto env = b.scene->registry().view<const EnvironmentSettings>().front();
    REQUIRE(b.scene->registry().get<EnvironmentSettings>(env).wind == glm::vec3(2, 0, -1));
}

TEST_CASE("Particles component: errors name the key and the expectation", "[scene][effects]") {
    SceneLoadResult r = parse_scene(R"({ "format_version": 1,
      "preload_effects": ["builtin:lava", 5],
      "entities": [
      { "id": "a", "particles": {} },
      { "id": "b", "particles": { "effect": "builtin:lava" } },
      { "id": "c", "particles": { "effect": "/abs/x.json" } },
      { "id": "d", "particles": { "effect": "effects/x.json", "tint": [1, 2], "scale": 0, "loop": "yes", "bogus": 1 } }
    ] })", "s.json");
    REQUIRE(r.ok());
    REQUIRE(has_message(r.errors, "s.json: entities[0] (id \"a\").particles: missing \"effect\""));
    REQUIRE(has_message(r.errors, "entities[1] (id \"b\").particles.effect: there is no built-in effect \"lava\"; expected \"builtin:\" and one of: fire, smoke"));
    REQUIRE(has_message(r.errors, "entities[2] (id \"c\").particles.effect: \"/abs/x.json\" is an absolute path"));
    REQUIRE(has_message(r.errors, "entities[3] (id \"d\").particles.tint: expected [r, g, b] or [r, g, b, opacity]"));
    REQUIRE(has_message(r.errors, "entities[3] (id \"d\").particles.scale: expected a number in [0.001, 1000]"));
    REQUIRE(has_message(r.errors, "entities[3] (id \"d\").particles.loop: expected true or false"));
    REQUIRE(has_message(r.errors, "preload_effects[0]: there is no built-in effect"));
    REQUIRE(has_message(r.errors, "preload_effects[1]: expected a non-empty string"));
    REQUIRE(has_message(r.warnings, "particles.bogus: unknown key, ignored"));
    Scene& scene = *r.scene;
    REQUIRE_FALSE(scene.registry().all_of<Particles>(scene.find("a")));
    REQUIRE(scene.registry().all_of<Particles>(scene.find("d")));  // the rest of the component loads
    REQUIRE(scene.preload_effects.empty());
}
