#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <entt/entity/entity.hpp>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "scene/Scene.h"

// The Scene tab's model (docs/scene-editor.md): the scene file being edited, kept as its text
// and as a Scene parsed from that text (the "authoring copy": what the file says, not what the
// running game turned it into). No ImGui: the tab calls it and it is tested headless.
//
// Edits patch the file's text in place: only the edited entity's "transform" value (or the
// deleted entity objects) change, the rest of the file stays byte for byte as Claude Code or the
// person left it. Every edit is written at once, so the file on disk is always the truth and a
// change Claude Code makes meanwhile is picked up by poll().
namespace engine::editor {

struct LocalTransform {
    glm::vec3 position{0.0f};
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 scale{1.0f};
};

class SceneDocument {
public:
    // Reads `game_dir / scene_rel` ("scenes/main.json"). False (with `error`) if the file cannot
    // be read or does not parse as a scene at all; the document is then empty.
    bool load(const std::filesystem::path& game_dir, const std::string& scene_rel, std::string& error);
    bool loaded() const { return scene_ != nullptr; }
    const std::string& scene_rel() const { return scene_rel_; }
    // The authoring copy, rebuilt after every edit and reload: keep selections by id, not entity.
    Scene* scene() { return scene_.get(); }
    const Scene* scene() const { return scene_.get(); }
    const std::string& text() const { return text_; }
    // The loader's errors and warnings for the current text (the copy may lack the bad parts).
    const std::vector<std::string>& problems() const { return problems_; }

    // Sets the entity's local transform and writes the file. False (with `error`) if there is no
    // entity with that id in the file or the file cannot be written.
    bool set_transform(const std::string& id, const LocalTransform& t, std::string& error);
    // Deletes the entity and its descendants (entities whose "parent" chain leads to it) and
    // writes the file.
    bool remove(const std::string& id, std::string& error);

    bool can_undo() const { return !undo_.empty(); }
    bool can_redo() const { return !redo_.empty(); }
    // Undo and redo work by id on the current file, so they still apply after Claude Code
    // changed other parts of it. False (with `error`, the step is dropped) when they no longer
    // can: the entity is gone, or a deleted id is in use again.
    bool undo(std::string& error);
    bool redo(std::string& error);

    // Checks the file on disk (mtime and size, then the text). Returns true when it changed
    // (someone else wrote it) and the document reloaded it; the undo history is kept.
    // `error` is set when the new text no longer parses (the previous copy stays).
    bool poll(std::string& error);

    // What the person changed by hand since the last call, as a sentence for Claude Code
    // ("In the scene editor the user moved `barrel` and deleted `crate_3` (with 2 children) in
    // scenes/main.json."), so it does not undo them with an old idea of the file. Empty if nothing.
    std::string take_chat_note();
    // The same without clearing it, and clearing it (the note was sent).
    std::string chat_note() const;
    void clear_chat_note() { notes_.clear(); }

private:
    struct Step {
        enum class Kind { Transform, Remove } kind = Kind::Transform;
        std::string id;
        // Transform: the "transform" value before and after (JSON text; empty = no key).
        std::string before, after;
        // Remove: the removed entity objects (JSON text) and their indices in "entities", ascending.
        std::vector<std::pair<std::size_t, std::string>> removed;
        // The whole file before and after the step: when nobody else changed the file since,
        // undo and redo put these back exactly (blank lines and layout around the edit included).
        std::string file_before, file_after;
    };

    bool apply_transform_text(const std::string& id, const std::string& value, std::string* previous, std::string& error);
    bool apply_remove(const std::string& id, Step& step, std::string& error);
    bool apply_insert(const Step& step, std::string& error);
    // Re-parses `text` into the copy and writes it to disk; on failure nothing changes.
    bool commit(std::string text, std::string& error);
    void note(const std::string& verb, const std::string& id);
    void remember_disk_state();

    std::filesystem::path file_;
    std::string scene_rel_;
    std::string text_;
    std::unique_ptr<Scene> scene_;
    std::vector<std::string> problems_;
    std::vector<Step> undo_, redo_;
    std::filesystem::file_time_type disk_time_{};
    std::uintmax_t disk_size_ = 0;
    // For take_chat_note(): (verb, id) in order, deduplicated.
    std::vector<std::pair<std::string, std::string>> notes_;
};

// ---- Plain helpers (tested on their own) ---------------------------------------------------------

// The local transform of a Transform component.
LocalTransform local_transform_of(const Scene& scene, entt::entity e);
// Applies a local transform to the entity with `id` in another scene (the running game), so an
// edit shows at once. False if that scene has no such entity.
bool sync_live(Scene& live, const std::string& id, const LocalTransform& t);

struct PickBox {
    std::string id;
    glm::vec3 min{0.0f}, max{0.0f};  // world space
};
// Distance along the ray to the box (0 when the origin is inside), or nothing on a miss.
// `dir` need not be normalized; the distance is in units of |dir|.
std::optional<float> ray_box(const glm::vec3& origin, const glm::vec3& dir, const glm::vec3& min, const glm::vec3& max);
// The box the ray hits first; on near ties (within 1% of the distance) the smaller box wins,
// so a small object in front of or inside a big one can still be clicked. Boxes the origin is
// inside (a room around the camera) only count when the ray hits nothing else. Empty on a miss.
std::string pick(const glm::vec3& origin, const glm::vec3& dir, const std::vector<PickBox>& boxes);

}  // namespace engine::editor
