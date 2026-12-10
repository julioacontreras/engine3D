#include <catch2/catch_test_macros.hpp>

#include <fstream>

#include "TempGameFolder.h"
#include "editor/ReferenceStore.h"

using namespace engine::editor;

TEST_CASE("ReferenceStore: rows persist in assets.json with name, prompt, images and resolved", "[editor][references]") {
    engine::test::TempGameFolder folder;
    const std::filesystem::path src = folder.path() / "shot.PNG";
    std::ofstream(src) << "png";
    {
        ReferenceStore store;
        store.load(folder.path());
        CHECK(store.rows().empty());
        store.add_row();
        store.rows()[0].name = "Castle";
        store.rows()[0].prompt = "A stone castle on a hill";
        store.rows()[0].resolved = true;
        CHECK(store.add_image(0, src).empty());
        CHECK(store.add_image(0, src).empty());  // same name again: a free name is picked
        CHECK_FALSE(store.add_image(0, folder.path() / "missing.png").empty());
        CHECK_FALSE(store.add_image(0, folder.path() / "game.json").empty());  // not an image
        CHECK(store.save());
    }
    CHECK(std::filesystem::exists(folder.path() / "assets.json"));
    ReferenceStore again;
    again.load(folder.path());
    REQUIRE(again.rows().size() == 1);
    const ReferenceRow& r = again.rows()[0];
    CHECK(r.name == "Castle");
    CHECK(r.prompt == "A stone castle on a hill");
    CHECK(r.resolved);
    REQUIRE(r.images.size() == 2);
    CHECK(r.images[0] == "assets/references/shot.png");
    CHECK(r.images[1] == "assets/references/shot-2.png");
    CHECK(std::filesystem::exists(folder.path() / r.images[1]));
}

TEST_CASE("ReferenceStore: removing images and rows deletes the copies, a broken file is empty", "[editor][references]") {
    engine::test::TempGameFolder folder;
    const std::filesystem::path src = folder.path() / "a.jpg";
    std::ofstream(src) << "jpg";
    ReferenceStore store;
    store.load(folder.path());
    store.add_row();
    store.add_row();
    REQUIRE(store.add_image(0, src).empty());
    REQUIRE(store.add_image(1, src).empty());
    const std::filesystem::path first = folder.path() / store.rows()[0].images[0];
    const std::filesystem::path second = folder.path() / store.rows()[1].images[0];
    store.remove_image(0, 0);
    CHECK_FALSE(std::filesystem::exists(first));
    store.remove_row(1);
    CHECK_FALSE(std::filesystem::exists(second));
    CHECK(store.rows().size() == 1);

    std::ofstream(folder.path() / "assets.json") << "{ not json";
    ReferenceStore broken;
    broken.load(folder.path());
    CHECK(broken.rows().empty());
}
