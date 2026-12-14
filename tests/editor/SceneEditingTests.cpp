#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>

#include <glm/gtc/quaternion.hpp>

#include "TempGameFolder.h"
#include "editor/ChatController.h"
#include "editor/SceneEditing.h"
#include "scene/SceneSerializer.h"

using namespace engine;
using namespace engine::editor;

namespace {

// Hand-written layout (compact arrays, a key the loader does not know is not used: unknown keys
// would only warn). The tests check that everything outside the edited part stays byte for byte.
constexpr const char* kScene = R"({
  "format_version": 1,
  "name": "Test",
  "entities": [
    {
      "id": "sky",
      "environment": { "exposure": 1.5 }
    },
    {
      "id": "barrel",
      "name": "Barrel",
      "transform": { "position": [1, 0, 2] },
      "tags": ["prop"]
    },
    {
      "id": "crate",
      "transform": {
        "position": [0, 0, 0],
        "scale": 2
      }
    },
    {
      "id": "lid",
      "parent": "crate",
      "transform": { "position": [0, 1, 0] }
    },
    {
      "id": "knob",
      "parent": "lid"
    },
    {
      "id": "lamp"
    }
  ]
}
)";

std::string read(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

struct Fixture {
    test::TempGameFolder game;
    SceneDocument doc;
    std::string error;
    Fixture() {
        game.write("scenes/main.json", kScene);
        REQUIRE(doc.load(game.path(), "scenes/main.json", error));
    }
    std::string disk() const { return read(game.path() / "scenes/main.json"); }
    LocalTransform of(const std::string& id) const { return local_transform_of(*doc.scene(), doc.scene()->find(id)); }
};

}  // namespace

TEST_CASE("Scene editor: load builds the authoring copy", "[editor][scene-editor]") {
    Fixture f;
    REQUIRE(f.doc.loaded());
    CHECK(f.doc.scene()->entity_count() == 6);
    CHECK(f.doc.problems().empty());
    CHECK(f.of("crate").scale == glm::vec3(2.0f));

    SceneDocument missing;
    std::string error;
    CHECK_FALSE(missing.load(f.game.path(), "scenes/none.json", error));
    CHECK_FALSE(error.empty());
}

TEST_CASE("Scene editor: set_transform patches only that entity's transform", "[editor][scene-editor]") {
    Fixture f;
    LocalTransform t = f.of("barrel");
    t.position = glm::vec3(3.5f, 0.0f, -1.0f);
    t.rotation = glm::angleAxis(glm::radians(90.0f), glm::vec3(0, 1, 0));
    REQUIRE(f.doc.set_transform("barrel", t, f.error));

    const std::string disk = f.disk();
    CHECK(disk == f.doc.text());
    // Everything before and after the barrel's transform value is untouched.
    const std::string head = R"(      "transform": )";
    const std::size_t at = std::string(kScene).find(head + R"({ "position": [1, 0, 2] })");
    REQUIRE(at != std::string::npos);
    CHECK(disk.substr(0, at) == std::string(kScene).substr(0, at));
    const std::string tail = std::string(kScene).substr(std::string(kScene).find(",\n      \"tags\": [\"prop\"]"));
    CHECK(disk.ends_with(tail));
    // The new value, indented like its key, and read back the same.
    CHECK(disk.find("\n        \"position\": [\n          3.5,") != std::string::npos);
    const LocalTransform back = f.of("barrel");
    CHECK(back.position.x == Catch::Approx(3.5f));
    CHECK(back.position.z == Catch::Approx(-1.0f));
    CHECK(glm::abs(glm::dot(back.rotation, t.rotation)) == Catch::Approx(1.0f).margin(1e-5));

    // Reloading the file gives the same copy.
    SceneDocument again;
    REQUIRE(again.load(f.game.path(), "scenes/main.json", f.error));
    CHECK(local_transform_of(*again.scene(), again.scene()->find("barrel")).position.x == Catch::Approx(3.5f));
}

TEST_CASE("Scene editor: an entity without a transform gets one after its identifying keys", "[editor][scene-editor]") {
    Fixture f;
    LocalTransform t;
    t.position = glm::vec3(0, 3, 0);
    REQUIRE(f.doc.set_transform("lamp", t, f.error));
    CHECK(f.disk().find("\"id\": \"lamp\",\n      \"transform\": {") != std::string::npos);
    CHECK(f.of("lamp").position.y == Catch::Approx(3.0f));

    REQUIRE(f.doc.undo(f.error));
    CHECK(f.disk() == kScene);
}

TEST_CASE("Scene editor: an unchanged transform writes nothing and adds no undo step", "[editor][scene-editor]") {
    Fixture f;
    REQUIRE(f.doc.set_transform("crate", f.of("crate"), f.error));
    CHECK_FALSE(f.doc.can_undo());
    CHECK(f.disk() == kScene);
}

TEST_CASE("Scene editor: remove takes the descendants and undo restores the file exactly", "[editor][scene-editor]") {
    Fixture f;
    REQUIRE(f.doc.remove("crate", f.error));
    CHECK(f.doc.scene()->find("crate") == entt::null);
    CHECK(f.doc.scene()->find("lid") == entt::null);
    CHECK(f.doc.scene()->find("knob") == entt::null);
    CHECK(f.doc.scene()->entity_count() == 3);
    CHECK(f.disk().find("crate") == std::string::npos);
    CHECK(f.disk() == f.doc.text());

    REQUIRE(f.doc.undo(f.error));
    CHECK(f.disk() == kScene);
    CHECK(f.doc.scene()->entity_count() == 6);
    CHECK(f.doc.scene()->parent(f.doc.scene()->find("knob")) == f.doc.scene()->find("lid"));

    REQUIRE(f.doc.redo(f.error));
    CHECK(f.doc.scene()->find("lid") == entt::null);
}

TEST_CASE("Scene editor: removing the first and the last entity keeps valid JSON", "[editor][scene-editor]") {
    Fixture f;
    REQUIRE(f.doc.remove("sky", f.error));
    REQUIRE(f.doc.remove("lamp", f.error));
    CHECK(parse_scene(f.disk(), "x").clean());
    REQUIRE(f.doc.undo(f.error));
    REQUIRE(f.doc.undo(f.error));
    CHECK(f.disk() == kScene);
}

TEST_CASE("Scene editor: undo and redo of transforms", "[editor][scene-editor]") {
    Fixture f;
    LocalTransform t = f.of("crate");
    t.position.x = 5.0f;
    REQUIRE(f.doc.set_transform("crate", t, f.error));
    t.position.x = 7.0f;
    REQUIRE(f.doc.set_transform("crate", t, f.error));
    REQUIRE(f.doc.undo(f.error));
    CHECK(f.of("crate").position.x == Catch::Approx(5.0f));
    REQUIRE(f.doc.undo(f.error));
    CHECK(f.disk() == kScene);
    CHECK_FALSE(f.doc.can_undo());
    REQUIRE(f.doc.redo(f.error));
    REQUIRE(f.doc.redo(f.error));
    CHECK(f.of("crate").position.x == Catch::Approx(7.0f));
    // A new edit clears the redo history.
    REQUIRE(f.doc.undo(f.error));
    t.position.x = 1.0f;
    REQUIRE(f.doc.set_transform("crate", t, f.error));
    CHECK_FALSE(f.doc.can_redo());
}

TEST_CASE("Scene editor: changes on disk are picked up and undo still works by id", "[editor][scene-editor]") {
    Fixture f;
    LocalTransform t = f.of("barrel");
    t.position.y = 4.0f;
    REQUIRE(f.doc.set_transform("barrel", t, f.error));
    CHECK_FALSE(f.doc.poll(f.error));  // our own write is not a change

    // Claude Code renames the scene and adds an entity.
    std::string text = f.disk();
    text.replace(text.find("\"Test\""), 6, "\"Renamed\"");
    text.replace(text.find("    {\n      \"id\": \"lamp\""), 0, "    {\n      \"id\": \"new_one\"\n    },\n");
    f.game.write("scenes/main.json", text);
    std::filesystem::last_write_time(f.game.path() / "scenes/main.json",
                                     std::filesystem::file_time_type::clock::now() + std::chrono::seconds(2));
    REQUIRE(f.doc.poll(f.error));
    CHECK(f.doc.scene()->name == "Renamed");
    CHECK(f.doc.scene()->find("new_one") != entt::null);

    REQUIRE(f.doc.undo(f.error));
    CHECK(f.of("barrel").position.y == Catch::Approx(0.0f));
    CHECK(f.doc.scene()->name == "Renamed");  // Claude's change stays
    CHECK(f.doc.scene()->find("new_one") != entt::null);
}

TEST_CASE("Scene editor: undo fails cleanly when the entity is gone", "[editor][scene-editor]") {
    Fixture f;
    LocalTransform t = f.of("lamp");
    t.position.x = 2.0f;
    REQUIRE(f.doc.set_transform("lamp", t, f.error));
    // Claude Code deletes the lamp meanwhile.
    std::string text = f.disk();
    const std::size_t at = text.find(",\n    {\n      \"id\": \"lamp\"");
    REQUIRE(at != std::string::npos);
    text.erase(at, text.find("\n    }", at + 2) + 6 - at);
    f.game.write("scenes/main.json", text);
    std::filesystem::last_write_time(f.game.path() / "scenes/main.json",
                                     std::filesystem::file_time_type::clock::now() + std::chrono::seconds(2));
    REQUIRE(f.doc.poll(f.error));
    REQUIRE(f.doc.scene()->find("lamp") == entt::null);
    CHECK_FALSE(f.doc.undo(f.error));
    CHECK(f.error.find("lamp") != std::string::npos);
    CHECK_FALSE(f.doc.can_undo());  // the step is dropped
    CHECK(f.disk() == text);

    // Restoring a deleted entity whose id is in use again fails and leaves the file alone.
    Fixture g;
    REQUIRE(g.doc.remove("lamp", g.error));
    std::string taken = g.disk();
    taken.replace(taken.find("    {\n      \"id\": \"sky\""), 0, "    {\n      \"id\": \"lamp\"\n    },\n");
    g.game.write("scenes/main.json", taken);
    std::filesystem::last_write_time(g.game.path() / "scenes/main.json",
                                     std::filesystem::file_time_type::clock::now() + std::chrono::seconds(2));
    REQUIRE(g.doc.poll(g.error));
    CHECK_FALSE(g.doc.undo(g.error));
    CHECK(g.error.find("in use again") != std::string::npos);
    CHECK(g.disk() == taken);
}

TEST_CASE("Scene editor: a broken file on disk keeps the previous copy", "[editor][scene-editor]") {
    Fixture f;
    f.game.write("scenes/main.json", "{ not json");
    std::filesystem::last_write_time(f.game.path() / "scenes/main.json",
                                     std::filesystem::file_time_type::clock::now() + std::chrono::seconds(2));
    CHECK_FALSE(f.doc.poll(f.error));
    CHECK_FALSE(f.error.empty());
    CHECK(f.doc.scene()->find("barrel") != entt::null);
}

TEST_CASE("Scene editor: the chat note lists the manual changes once", "[editor][scene-editor]") {
    Fixture f;
    CHECK(f.doc.take_chat_note().empty());
    LocalTransform t = f.of("barrel");
    t.position.x = 9.0f;
    REQUIRE(f.doc.set_transform("barrel", t, f.error));
    t.position.x = 8.0f;
    REQUIRE(f.doc.set_transform("barrel", t, f.error));
    REQUIRE(f.doc.remove("crate", f.error));
    const std::string note = f.doc.take_chat_note();
    CHECK(note ==
          "In the scene editor the user moved `barrel` and deleted `crate` (with 2 children) in scenes/main.json. "
          "The file on disk has these changes.");
    CHECK(f.doc.take_chat_note().empty());
}

TEST_CASE("Scene editor: every example scene survives a transform edit and its undo", "[editor][scene-editor]") {
    const std::filesystem::path examples = std::filesystem::path(ENGINE_SOURCE_DIR) / "examples";
    REQUIRE(std::filesystem::exists(examples));
    int checked = 0;
    for (const auto& game : std::filesystem::directory_iterator(examples)) {
        if (!std::filesystem::is_directory(game.path() / "scenes")) continue;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(game.path() / "scenes")) {
            if (entry.path().extension() != ".json") continue;
            const std::string rel = std::filesystem::relative(entry.path(), game.path()).generic_string();
            INFO(game.path().filename().string() << "/" << rel);
            test::TempGameFolder copy;
            copy.write(rel, read(entry.path()));
            SceneDocument doc;
            std::string error;
            REQUIRE(doc.load(copy.path(), rel, error));
            const std::string original = doc.text();
            // The first entity with a transform component.
            std::string id;
            for (auto [e, eid] : doc.scene()->registry().view<const EntityId>().each()) {
                id = doc.scene()->id_of(e);
                break;
            }
            if (id.empty()) continue;
            LocalTransform t = local_transform_of(*doc.scene(), doc.scene()->find(id));
            t.position += glm::vec3(1.25f, 0.0f, 0.0f);
            REQUIRE(doc.set_transform(id, t, error));
            CHECK(local_transform_of(*doc.scene(), doc.scene()->find(id)).position.x == Catch::Approx(t.position.x));
            REQUIRE(doc.remove(id, error));
            REQUIRE(doc.undo(error));
            REQUIRE(doc.undo(error));
            CHECK(doc.text() == original);
            ++checked;
        }
    }
    CHECK(checked > 5);
}

TEST_CASE("Scene editor: picking by boxes", "[editor][scene-editor]") {
    using glm::vec3;
    CHECK(ray_box(vec3(0, 0, -5), vec3(0, 0, 1), vec3(-1), vec3(1)).value() == Catch::Approx(4.0f));
    CHECK_FALSE(ray_box(vec3(0, 3, -5), vec3(0, 0, 1), vec3(-1), vec3(1)).has_value());
    CHECK_FALSE(ray_box(vec3(0, 0, -5), vec3(0, 0, -1), vec3(-1), vec3(1)).has_value());  // behind
    CHECK(ray_box(vec3(0), vec3(0, 0, 1), vec3(-1), vec3(1)).value() == 0.0f);              // inside

    const std::vector<PickBox> boxes = {
        {"far", vec3(-1, -1, 10), vec3(1, 1, 12)},
        {"near", vec3(-1, -1, 4), vec3(1, 1, 6)},
        {"room", vec3(-50), vec3(50)},                       // around the camera
        {"table", vec3(-2, -2, 20), vec3(2, 2, 24)},
        {"cup", vec3(-0.2f, -0.2f, 20.0f), vec3(0.2f, 0.2f, 20.4f)},  // on the table's front face
    };
    const vec3 eye(0, 0, 0);
    CHECK(pick(eye, vec3(0, 0, 1), boxes) == "near");
    CHECK(pick(eye, vec3(0, 0, -1), boxes) == "room");  // nothing else that way
    CHECK(pick(vec3(0, 0, 15), vec3(0, 0, 1), boxes) == "cup");
    CHECK(pick(vec3(0, 0, 100), vec3(0, 0, 1), {}).empty());
}

TEST_CASE("Scene editor: undoing a delete after Claude changed the file puts the entities back", "[editor][scene-editor]") {
    Fixture f;
    REQUIRE(f.doc.remove("crate", f.error));
    std::string text = f.disk();
    text.replace(text.find("\"Test\""), 6, "\"Renamed\"");
    f.game.write("scenes/main.json", text);
    std::filesystem::last_write_time(f.game.path() / "scenes/main.json",
                                     std::filesystem::file_time_type::clock::now() + std::chrono::seconds(2));
    REQUIRE(f.doc.poll(f.error));
    REQUIRE(f.doc.undo(f.error));
    CHECK(f.doc.scene()->name == "Renamed");
    std::string expected = kScene;
    expected.replace(expected.find("\"Test\""), 6, "\"Renamed\"");
    CHECK(f.disk() == expected);  // same layout: the entities go back where they were
    CHECK(f.doc.scene()->parent(f.doc.scene()->find("knob")) == f.doc.scene()->find("lid"));
}

TEST_CASE("Scene editor: the chat gets the selection and the edit note as context", "[editor][scene-editor]") {
    ChatController chat;
    CHECK(chat.with_context("make it bigger") == "make it bigger");
    chat.set_selection_context("Selected in the scene editor: entity `barrel` in scenes/main.json.");
    chat.set_edit_notes("In the scene editor the user moved `crate` in scenes/main.json.");
    CHECK(chat.with_context("make it bigger") ==
          "make it bigger\n\n<editor-context>\n"
          "In the scene editor the user moved `crate` in scenes/main.json.\n"
          "Selected in the scene editor: entity `barrel` in scenes/main.json.\n"
          "</editor-context>");
}
