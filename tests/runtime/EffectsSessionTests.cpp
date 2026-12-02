#include <catch2/catch_test_macros.hpp>

#include <algorithm>

#include "TempGameFolder.h"
#include "rendering/ParticleLibrary.h"
#include "runtime/GameSession.h"

using namespace engine;

namespace {

void write_game(const test::TempGameFolder& game) {
    game.write("effects/campfire.json",
               R"({ "extends": "builtin:fire", "emitters": [ { "name": "flames", "spawn": { "rate": 99 } } ] })");
    game.write("scenes/a.json", R"({ "format_version": 1, "preload_effects": ["builtin:magic_impact", "builtin:sparks"],
      "entities": [
        { "id": "sky", "environment": { "wind": [3, 0, 0] } },
        { "id": "fire", "transform": { "position": [1, 0, 2] },
          "particles": { "effect": "effects/campfire.json", "scale": 2, "offset": [0, 1, 0], "tint": [1, 0, 0, 0.5] } },
        { "id": "rain", "particles": { "effect": "builtin:rain", "rate_scale": 0.25, "play_on_start": false } },
        { "id": "spawner", "script": { "path": "scripts/spawner.lua" } }
      ] })");
    game.write("scripts/spawner.lua", R"(
        function on_start(self) self.n = 0 end
        function on_update(self, dt)
          self.n = self.n + 1
          if self.n == 1 then
            self.fx = effects.spawn("builtin:magic_impact", vec3(5, 1, 0), { scale = 2, tint = vec3(0, 1, 0) })
          elseif self.n == 2 then
            self.fx2 = effects.spawn("builtin:sparks", scene.find("fire"), { offset = vec3(0, 2, 0), auto_destroy = false })
            self.fx2:emit(7)
          end
        end)");
}

struct Fixture {
    test::TempGameFolder game;
    GameSession session;
    Fixture() {
        write_game(game);
        GameSessionDesc desc;
        desc.game_folder = game.path();
        desc.start_scene = "scenes/a.json";
        desc.hot_reload = false;
        REQUIRE(session.init(desc));
    }
};

const RenderEffectInstance* find_instance(const RenderWorld& w, std::uint64_t id) {
    for (const auto& i : w.effects) {
        if (i.id == id) return &i;
    }
    return nullptr;
}

}  // namespace

TEST_CASE("Scene effects are registered with the upload", "[session][effects]") {
    Fixture f;
    const SceneRenderAssets assets = f.session.render_assets();
    // campfire + rain + the two preloaded; the loop variants only where they change something
    auto named = [&](std::string_view n) {
        return std::count_if(assets.effects.begin(), assets.effects.end(), [&](const auto& a) { return a.name == n; });
    };
    REQUIRE(named("effects/campfire.json") == 1);
    REQUIRE(named("builtin:rain") == 1);
    REQUIRE(named("builtin:magic_impact") == 1);
    REQUIRE(named("builtin:sparks") == 1);
    REQUIRE(named("builtin:magic_impact (loop on)") == 1);   // it is a one-shot: forcing a loop changes it
    REQUIRE(named("builtin:magic_impact (loop off)") == 0);  // it has no looping emitter: nothing to change
    REQUIRE(named("builtin:sparks (loop off)") == 1);
    REQUIRE(named("builtin:fire") == 0);  // extended, not used itself
    for (const auto& a : assets.effects) {
        REQUIRE(a.desc != nullptr);
        REQUIRE(a.version == 1);
    }
    std::vector<fx::EffectId> ids;
    for (const auto& a : assets.effects) ids.push_back(a.id);
    std::sort(ids.begin(), ids.end());
    REQUIRE(std::adjacent_find(ids.begin(), ids.end()) == ids.end());  // unique
    const auto camp = std::find_if(assets.effects.begin(), assets.effects.end(), [](const auto& a) { return a.name == "effects/campfire.json"; });
    REQUIRE(camp->desc->emitters[0].spawn.rate == 99.0f);
}

TEST_CASE("The render world has an instance per particles component", "[session][effects]") {
    Fixture f;
    f.session.update(1.0 / 60.0);
    RenderWorld w;
    f.session.build_render_world(w);
    REQUIRE(glm::length(w.wind - glm::vec3(3, 0, 0)) < 1e-5f);  // environment.wind: a steady wind field (Phase 9c)
    // the scene's two components and the script's one-shot (spawned in the first update, which already ran)
    REQUIRE(w.effects.size() == 3);

    const entt::entity fire = f.session.scene().find("fire");
    const auto& order = f.session.scene().registry().get<EntityId>(fire).order;
    const RenderEffectInstance* i = find_instance(w, order + 1);
    REQUIRE(i != nullptr);
    REQUIRE(i->playing);
    REQUIRE(i->tint == glm::vec4(1, 0, 0, 0.5f));
    // translated by the entity's position and the offset, scaled by the component
    REQUIRE(glm::vec3(i->world[3]) == glm::vec3(1, 1, 2));
    REQUIRE(i->world[0][0] == 2.0f);
    const auto rain_order = f.session.scene().registry().get<EntityId>(f.session.scene().find("rain")).order;
    const RenderEffectInstance* rain = find_instance(w, rain_order + 1);
    REQUIRE(rain != nullptr);
    REQUIRE_FALSE(rain->playing);
    REQUIRE(rain->rate_scale == 0.25f);
    REQUIRE(i->id != rain->id);
    REQUIRE(i->effect != rain->effect);

    // The ids are stable from frame to frame.
    f.session.update(1.0 / 60.0);
    RenderWorld w2;
    f.session.build_render_world(w2);
    REQUIRE(find_instance(w2, order + 1) != nullptr);
    REQUIRE(w2.effects.size() == 4);  // the second spawn: sparks attached to the fire
}

TEST_CASE("Emit counts are consumed by the frame, play restarts", "[session][effects]") {
    Fixture f;
    f.session.update(1.0 / 60.0);
    f.session.update(1.0 / 60.0);  // the script has spawned both effects
    const entt::entity sparks = f.session.scene().find("spawner");
    (void)sparks;
    RenderWorld w;
    f.session.build_render_world(w);
    std::uint32_t total_emit = 0;
    for (const auto& i : w.effects) total_emit += i.emit;
    REQUIRE(total_emit == 7);  // e:emit(7) in the second update
    f.session.build_render_world(w);
    total_emit = 0;
    for (const auto& i : w.effects) total_emit += i.emit;
    REQUIRE(total_emit == 0);  // consumed
}

TEST_CASE("One-shot effects spawned by scripts are removed when they are done", "[session][effects]") {
    Fixture f;
    f.session.update(1.0 / 60.0);  // spawns magic_impact
    const std::size_t with_effect = f.session.scene().entity_count();
    const float duration = fx::effect_total_duration(*fx::builtin_effect("magic_impact"));
    REQUIRE(duration > 0.5f);
    REQUIRE(duration < 5.0f);
    double t = 0;
    while (t < duration - 0.2) {
        f.session.update(0.1);
        t += 0.1;
    }
    RenderWorld w;
    f.session.build_render_world(w);
    const std::size_t instances_before = w.effects.size();
    REQUIRE(instances_before >= 3);
    while (t < duration + 0.5) {
        f.session.update(0.1);
        t += 0.1;
    }
    f.session.build_render_world(w);
    REQUIRE(w.effects.size() == instances_before - 1);  // the impact is gone; looping ones stay
    REQUIRE(f.session.scene().entity_count() < with_effect + 1);
}

TEST_CASE("Spawning an effect the scene did not load is a script error", "[session][effects]") {
    test::TempGameFolder game;
    game.write("scenes/a.json", R"({ "format_version": 1, "entities": [ { "id": "s", "script": { "path": "scripts/s.lua" } } ] })");
    game.write("scripts/s.lua", R"(
        function on_start(self)
          local ok, err = pcall(effects.spawn, "builtin:sparks", vec3(0, 0, 0))
          self.err = err
          scene.find("s"):add_tag(ok and "spawned" or "failed")
        end)");
    GameSession session;
    GameSessionDesc desc;
    desc.game_folder = game.path();
    desc.start_scene = "scenes/a.json";
    desc.hot_reload = false;
    REQUIRE(session.init(desc));
    session.update(0.016);
    const Tags* tags = session.scene().registry().try_get<Tags>(session.scene().find("s"));
    REQUIRE(tags != nullptr);
    REQUIRE(tags->values == std::vector<std::string>{"failed"});
}
