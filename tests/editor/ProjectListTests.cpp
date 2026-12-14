#include <catch2/catch_test_macros.hpp>

#include <fstream>

#include "TempGameFolder.h"
#include "editor/ProjectList.h"

using namespace engine::editor;

TEST_CASE("ProjectList: folder names from project names", "[editor][projects]") {
    CHECK(project_folder_name("My Game") == "My-Game");
    CHECK(project_folder_name("  space   race  ") == "space-race");
    CHECK(project_folder_name("Niño's ñandú!") == "Niños-ñandú");
    CHECK(project_folder_name("../../etc") == "etc");
    CHECK(project_folder_name("a/b:c") == "abc");
    CHECK(project_folder_name("...").empty());
    CHECK(project_folder_name("").empty());
    CHECK(project_folder_name(std::string(200, 'x')).size() == 64);
}

TEST_CASE("ProjectList: create, list newest first, refuse duplicates", "[editor][projects]") {
    engine::test::TempGameFolder root;
    CHECK(list_projects(root.path()).empty());

    std::string error;
    const auto a = create_project(root.path(), "  First Game ", &error);
    REQUIRE_FALSE(a.empty());
    CHECK(error.empty());
    CHECK(a.filename() == "First-Game");
    CHECK(std::filesystem::is_regular_file(a / "main.json"));
    CHECK(std::filesystem::is_regular_file(a / "scenes" / "main.json"));

    CHECK_FALSE(create_project(root.path(), "Second game!", &error).empty());
    CHECK(create_project(root.path(), "First  Game", &error).empty());  // same folder
    CHECK_FALSE(error.empty());
    CHECK(create_project(root.path(), "???", &error).empty());

    // A folder without main.json is not a project.
    root.write("notes/readme.txt", "hi");

    remember_project(root.path(), a, 5'000'000'000);  // opened last
    const auto list = list_projects(root.path());
    REQUIRE(list.size() == 2);
    CHECK(list[0].name == "First Game");  // the name in main.json, not the folder's
    CHECK(list[0].opened == 5'000'000'000);
    CHECK(list[1].name == "Second game!");
}

TEST_CASE("ProjectList: projects opened from elsewhere are remembered until they are gone", "[editor][projects]") {
    engine::test::TempGameFolder root;
    engine::test::TempGameFolder elsewhere;
    elsewhere.write("main.json", R"({"name": "Outside"})");
    remember_project(root.path(), elsewhere.path(), 100);
    auto list = list_projects(root.path());
    REQUIRE(list.size() == 1);
    CHECK(list[0].name == "Outside");
    CHECK(list[0].opened == 100);

    std::filesystem::remove(elsewhere.path() / "main.json");
    CHECK(list_projects(root.path()).empty());
    // A broken recent file is an empty list.
    root.write(".recent.json", "{ not json");
    CHECK(list_projects(root.path()).empty());
}

TEST_CASE("ProjectList: deleting removes a project of the projects folder, only forgets one from elsewhere", "[editor][projects]") {
    engine::test::TempGameFolder root;
    engine::test::TempGameFolder elsewhere;
    elsewhere.write("main.json", R"({"name": "Outside"})");
    const auto mine = create_project(root.path(), "Mine");
    REQUIRE_FALSE(mine.empty());
    remember_project(root.path(), elsewhere.path(), 100);
    CHECK(list_projects(root.path()).size() == 2);

    CHECK(project_in_root(root.path(), mine));
    CHECK_FALSE(project_in_root(root.path(), elsewhere.path()));
    CHECK_FALSE(project_in_root(root.path(), root.path()));

    CHECK(delete_project(root.path(), mine));
    CHECK_FALSE(std::filesystem::exists(mine));
    CHECK(list_projects(root.path()).size() == 1);

    CHECK(delete_project(root.path(), elsewhere.path()));
    CHECK(std::filesystem::is_regular_file(elsewhere.path() / "main.json"));  // its files stay
    CHECK(list_projects(root.path()).empty());
}
