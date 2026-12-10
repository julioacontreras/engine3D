// Rain occlusion (README "Weather"; runtime/RainOcclusion.h) in a running session: the map of
// shelters around the camera is cast while it rains, a roof shelters, the terrain does not, and
// the renderer gets the heights.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <format>
#include <string>

#include <glm/gtc/packing.hpp>

#include "TempGameFolder.h"
#include "runtime/GameSession.h"

using namespace engine;
using Catch::Approx;

namespace {

constexpr double kStep = 1.0 / 60.0;

void frames(GameSession& s, int n) {
    for (int i = 0; i < n; ++i) {
        s.fixed_update(kStep);
        s.update(kStep, 1.0);
    }
}

// Cell of a world position in the map.
glm::uvec2 cell_of(const RainOcclusion& r, float x, float z) {
    return glm::uvec2(static_cast<unsigned>(static_cast<int>(std::floor(x / RainOcclusion::kCell)) - r.origin().x),
                      static_cast<unsigned>(static_cast<int>(std::floor(z / RainOcclusion::kCell)) - r.origin().y));
}

}  // namespace

TEST_CASE("Rain occlusion: a roof shelters, the terrain does not", "[weather][session]") {
    test::TempGameFolder game;
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "cam", "camera": {}, "transform": { "position": [0, 30, 0] } },
        { "id": "sky", "weather": { "state": "rain", "wetness": 1 } },
        { "id": "land", "terrain": { "size": 256, "resolution": 128, "height": 10, "seed": 3, "feature_size": 100 } },
        { "id": "roof", "transform": { "position": [10, 25, 10] }, "collider": { "shape": "box", "size": [6, 0.4, 6] } },
        { "id": "ramp", "transform": { "position": [-15, 22, 0], "rotation": [0, 0, 30] },
          "collider": { "shape": "box", "size": [8, 0.2, 8] } }
    ] })");
    GameSession s;
    GameSessionDesc d;
    d.game_folder = game.path();
    d.start_scene = "scenes/main.json";
    d.hot_reload = false;
    REQUIRE(s.init(d));
    frames(s, 2);
    const RainOcclusion& r = s.rain_occlusion();
    REQUIRE(r.active());
    frames(s, 10);  // 48 x 48 cells at 384 rays a frame
    CHECK(r.pending() == 0);
    const glm::uvec2 under = cell_of(r, 10.0f, 10.0f);
    CHECK(r.known(under.x, under.y));
    CHECK(r.height(under.x, under.y) == Approx(25.2f).margin(0.01f));  // the roof's top
    const glm::uvec2 open = cell_of(r, -5.0f, 20.0f);
    CHECK(r.height(open.x, open.y) == RainOcclusion::kOpen);  // only terrain below: open sky
    // A sloped surface is lowered by its slope across a cell, so it does not shelter itself.
    const glm::uvec2 ramp = cell_of(r, -15.0f, 0.0f);
    // (Its surface in that cell is no lower than 22.1 m; the stored height is a slope-cell lower.)
    CHECK(r.height(ramp.x, ramp.y) < 21.75f);

    RenderWorld w;
    s.build_render_world(w);
    REQUIRE(w.weather.rain_occlusion.enabled);
    const float base = w.weather.rain_occlusion.base;
    CHECK(base == Approx(30.0f));
    const std::uint16_t h = w.weather.rain_occlusion.heights[under.y * RainOcclusion::kSize + under.x];
    CHECK(glm::unpackHalf1x16(h) + base == Approx(25.2f).margin(0.02f));
    CHECK(w.weather.rain_occlusion.heights[open.y * RainOcclusion::kSize + open.x] == 0xFC00u);  // -inf

    // The camera moves by a few cells: the map scrolls and keeps the roof.
    s.scene().registry().get<Transform>(s.scene().find("cam")).set_position({4.6f, 30, 0});
    frames(s, 1);
    const glm::uvec2 moved = cell_of(r, 10.0f, 10.0f);
    CHECK(moved.x + 3 == under.x);
    CHECK(r.height(moved.x, moved.y) == Approx(25.2f).margin(0.01f));
    CHECK(r.pending() <= 3 * RainOcclusion::kSize);
}

TEST_CASE("Rain occlusion: nothing is cast in dry weather", "[weather][session]") {
    test::TempGameFolder game;
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "cam", "camera": {}, "transform": { "position": [0, 3, 0] } },
        { "id": "sky", "weather": { "state": "clear" } },
        { "id": "roof", "transform": { "position": [0, 5, 0] }, "collider": { "shape": "box", "size": [6, 0.4, 6] } }
    ] })");
    GameSession s;
    GameSessionDesc d;
    d.game_folder = game.path();
    d.start_scene = "scenes/main.json";
    d.hot_reload = false;
    REQUIRE(s.init(d));
    frames(s, 3);
    CHECK_FALSE(s.rain_occlusion().active());
    CHECK(s.rain_occlusion().rays_cast() == 0);
    RenderWorld w;
    s.build_render_world(w);
    CHECK_FALSE(w.weather.rain_occlusion.enabled);
}

TEST_CASE("Rain occlusion: a moving shelter is cast again where it was and where it is", "[weather][session]") {
    test::TempGameFolder game;
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "cam", "camera": {}, "transform": { "position": [0, 30, 0] } },
        { "id": "sky", "weather": { "state": "rain", "wetness": 1 } },
        { "id": "roof", "transform": { "position": [10, 25, 10] }, "collider": { "shape": "box", "size": [6, 0.4, 6] } },
        { "id": "cart", "transform": { "position": [-10, 5, -10] }, "rigid_body": { "type": "kinematic" },
          "collider": { "shape": "box", "size": [3, 0.2, 3] } }
    ] })");
    GameSession s;
    GameSessionDesc d;
    d.game_folder = game.path();
    d.start_scene = "scenes/main.json";
    d.hot_reload = false;
    REQUIRE(s.init(d));
    frames(s, 12);
    const RainOcclusion& r = s.rain_occlusion();
    REQUIRE(r.active());
    REQUIRE(r.pending() == 0);
    CHECK(r.stale() == 0);
    CHECK(r.tracked_bodies() == 2);
    const glm::uvec2 cart = cell_of(r, -10.0f, -10.0f);
    CHECK(r.height(cart.x, cart.y) == Approx(5.1f).margin(0.01f));
    const std::uint64_t before = r.recasts();
    frames(s, 5);
    CHECK(r.recasts() == before);  // nothing moved: nothing is cast again

    // Teleport the static roof (a script moving a static body) and move the kinematic cart.
    auto& reg = s.scene().registry();
    reg.get<Transform>(s.scene().find("roof")).set_position({-20, 20, 10});
    reg.get<Transform>(s.scene().find("cart")).set_position({-10, 5, 0});
    frames(s, 2);
    CHECK(r.recasts() > before);
    CHECK(r.stale() == 0);  // a few dozen cells: within one frame's budget
    const glm::uvec2 old_roof = cell_of(r, 10.0f, 10.0f);
    CHECK(r.height(old_roof.x, old_roof.y) == RainOcclusion::kOpen);
    const glm::uvec2 new_roof = cell_of(r, -20.0f, 10.0f);
    CHECK(r.height(new_roof.x, new_roof.y) == Approx(20.2f).margin(0.01f));
    CHECK(r.height(cart.x, cart.y) == RainOcclusion::kOpen);
    const glm::uvec2 cart_now = cell_of(r, -10.0f, 0.0f);
    CHECK(r.height(cart_now.x, cart_now.y) == Approx(5.1f).margin(0.01f));

    // A shelter that goes away opens its cells.
    s.scene().destroy(s.scene().find("roof"));
    frames(s, 2);
    CHECK(r.tracked_bodies() == 1);
    CHECK(r.height(new_roof.x, new_roof.y) == RainOcclusion::kOpen);
}

// Not run by default (hidden tag): the cost of tracking moving shelters. 400 dynamic boxes
// tumble onto a static floor around the camera, in rain and in dry weather (nothing tracked or cast);
// prints the session's mean update time of both. Run on a Release build:
//   engine_tests "[.rain-bench]" -s
TEST_CASE("Rain occlusion: cost of moving shelters (benchmark)", "[.rain-bench]") {
    double ms[2] = {0.0, 0.0};
    for (int wet = 0; wet < 2; ++wet) {
        std::string entities = R"({ "id": "cam", "camera": {}, "transform": { "position": [0, 30, 0] } },
            { "id": "floor", "transform": { "position": [0, -0.5, 0] }, "collider": { "shape": "box", "size": [80, 1, 80] } })";
        entities += wet ? R"(, { "id": "sky", "weather": { "state": "rain", "wetness": 1 } })"
                        : R"(, { "id": "sky", "weather": { "state": "clear" } })";
        for (int i = 0; i < 400; ++i) {
            const float x = static_cast<float>(i % 20) * 3.0f - 30.0f, z = static_cast<float>(i / 20) * 3.0f - 30.0f;
            entities += std::format(R"(, {{ "id": "box{}", "transform": {{ "position": [{}, {}, {}], "rotation": [{}, {}, 0] }},
                "rigid_body": {{ "type": "dynamic" }}, "collider": {{ "shape": "box", "size": [1, 1, 1] }} }})",
                                    i, x, 3.0f + static_cast<float>(i % 7), z, i * 13 % 90, i * 29 % 180);
        }
        test::TempGameFolder game;
        game.write("scenes/main.json", R"({ "format_version": 1, "entities": [)" + entities + "] }");
        GameSession s;
        GameSessionDesc d;
        d.game_folder = game.path();
        d.start_scene = "scenes/main.json";
        d.hot_reload = false;
        REQUIRE(s.init(d));
        frames(s, 10);
        const auto t0 = std::chrono::steady_clock::now();
        constexpr int kFrames = 240;
        frames(s, kFrames);
        ms[wet] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kFrames;
        if (wet) {
            const RainOcclusion& r = s.rain_occlusion();
            CHECK(r.tracked_bodies() == 401);  // and the floor
            std::printf("rain: %zu bodies tracked, %llu recasts in %d frames, %u stale\n", r.tracked_bodies(),
                        static_cast<unsigned long long>(r.recasts()), kFrames + 10, static_cast<unsigned>(r.stale()));
        }
    }
    std::printf("session frame (fixed_update + update): dry %.3f ms, rain %.3f ms\n", ms[0], ms[1]);
}
