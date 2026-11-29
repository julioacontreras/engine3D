#include <catch2/catch_test_macros.hpp>

#include "TempGameFolder.h"
#include "assets/AssetManager.h"

using namespace engine;

TEST_CASE("Game paths stay inside the game folder", "[assets]") {
    test::TempGameFolder game;
    game.write("assets/a.glb", "x");
    std::filesystem::path out;
    std::string error;
    REQUIRE(resolve_game_path(game.path(), "assets/a.glb", out, error));
    REQUIRE(resolve_game_path(game.path(), "assets/../assets/./a.glb", out, error));
    REQUIRE_FALSE(resolve_game_path(game.path(), "../outside.glb", out, error, false));
    REQUIRE(error.find("leaves the game folder") != std::string::npos);
    REQUIRE_FALSE(resolve_game_path(game.path(), "/etc/hosts", out, error, false));
    REQUIRE(error.find("absolute") != std::string::npos);
    REQUIRE_FALSE(resolve_game_path(game.path(), "assets/missing.glb", out, error));
    REQUIRE(error.find("file not found") != std::string::npos);
}

TEST_CASE("A model used by many entities is registered once; references are counted", "[assets]") {
    test::TempGameFolder game;
    game.write("assets/a.glb", "x");
    game.write("assets/b.gltf", "x");
    game.write("assets/c.png", "x");
    AssetManager am;
    am.set_game_folder(game.path());
    std::string error;
    const ModelHandle a1 = am.acquire_model("assets/a.glb", error);
    const ModelHandle a2 = am.acquire_model("assets/./a.glb", error);
    const ModelHandle b = am.acquire_model("assets/b.gltf", error);
    REQUIRE(a1.valid());
    REQUIRE(a1 == a2);
    REQUIRE_FALSE(a1 == b);
    REQUIRE(am.model(a1)->references == 2);
    REQUIRE(am.live_model_count() == 2);
    REQUIRE_FALSE(am.acquire_model("assets/c.png", error).valid());
    REQUIRE(error.find("not a glTF file") != std::string::npos);

    am.release_model(a1);
    am.release_model(a2);
    am.collect_unused();
    REQUIRE(am.model(a1) == nullptr);
    REQUIRE(am.live_model_count() == 1);
    // The freed slot is reused.
    REQUIRE(am.acquire_model("assets/a.glb", error).index == a1.index);
}
