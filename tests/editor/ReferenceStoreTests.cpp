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
        CHECK_FALSE(store.add_image(0, folder.path() / "main.json").empty());  // not an image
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

TEST_CASE("ReferenceStore: the type persists, unknown or missing types read as Scene", "[editor][references]") {
    engine::test::TempGameFolder folder;
    {
        ReferenceStore store;
        store.load(folder.path());
        for (int k = 0; k < 4; ++k) store.add_row();
        CHECK(store.rows()[0].type == ReferenceType::Scene);  // default
        store.rows()[1].type = ReferenceType::Model3D;
        store.rows()[2].type = ReferenceType::UI;
        store.rows()[3].type = ReferenceType::Particles;
        CHECK(store.save());
    }
    ReferenceStore again;
    again.load(folder.path());
    REQUIRE(again.rows().size() == 4);
    CHECK(again.rows()[0].type == ReferenceType::Scene);
    CHECK(again.rows()[1].type == ReferenceType::Model3D);
    CHECK(again.rows()[2].type == ReferenceType::UI);
    CHECK(again.rows()[3].type == ReferenceType::Particles);

    std::ofstream(folder.path() / "assets.json")
        << R"({"assets":[{"name":"a","type":"weird"},{"name":"b"},{"name":"c","type":"PARTICLES"}]})";
    ReferenceStore legacy;
    legacy.load(folder.path());
    REQUIRE(legacy.rows().size() == 3);
    CHECK(legacy.rows()[0].type == ReferenceType::Scene);
    CHECK(legacy.rows()[1].type == ReferenceType::Scene);
    CHECK(legacy.rows()[2].type == ReferenceType::Particles);
}

TEST_CASE("ReferenceStore: asset and preview scene persist; slugs and preview paths", "[editor][references]") {
    engine::test::TempGameFolder folder;
    {
        ReferenceStore store;
        store.load(folder.path());
        store.add_row();
        store.rows()[0].asset = "assets/models/castle/castle.gltf";
        store.rows()[0].scene = "scenes/references/castle.json";
        CHECK(store.save());
    }
    ReferenceStore again;
    again.load(folder.path());
    REQUIRE(again.rows().size() == 1);
    CHECK(again.rows()[0].asset == "assets/models/castle/castle.gltf");
    CHECK(again.rows()[0].scene == "scenes/references/castle.json");

    ReferenceRow row;
    row.name = "  Castillo de Piedra! ";
    CHECK(reference_slug(row, 0) == "castillo-de-piedra");
    row.name = "Árbol";
    CHECK(reference_slug(row, 0) == "rbol");
    row.name = "???";
    CHECK(reference_slug(row, 2) == "reference-3");

    row.name = "Fire Pit";
    row.type = ReferenceType::Particles;
    CHECK(reference_preview_scene(row, 0) == "scenes/references/fire-pit.json");
    row.type = ReferenceType::Scene;
    CHECK(reference_preview_scene(row, 0) == "scenes/fire-pit.json");
    row.scene = "scenes/references/other.json";
    CHECK(reference_preview_scene(row, 0) == "scenes/references/other.json");
    row.scene = "../outside.json";  // not inside the game folder: the default path
    CHECK(reference_preview_scene(row, 0) == "scenes/fire-pit.json");
}

TEST_CASE("ReferenceStore: the Create/Update request names the asset, the preview scene and the row", "[editor][references]") {
    ReferenceRow row;
    row.type = ReferenceType::Model3D;
    row.name = "Castle";
    row.prompt = "A stone castle on a hill";
    row.images = {"assets/references/castle.png"};
    const std::string create = reference_build_prompt(row, 1, false);
    CHECK(create.find("A stone castle on a hill") != std::string::npos);
    CHECK(create.find("assets.json row 2") != std::string::npos);
    CHECK(create.find("assets/models/castle/") != std::string::npos);
    CHECK(create.find("scenes/references/castle.json") != std::string::npos);
    CHECK(create.find("attached images") != std::string::npos);
    row.asset = "assets/models/castle/castle.gltf";
    const std::string update = reference_build_prompt(row, 1, true);
    CHECK(update.find("Update") != std::string::npos);
    CHECK(update.find("assets/models/castle/castle.gltf") != std::string::npos);
}
