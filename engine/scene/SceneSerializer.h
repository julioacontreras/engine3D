#pragma once

// Scene files (JSON, format version 1). The format is documented in docs/scene-format.md.
//
// Problems are reported in three tiers, each message prefixed with the file and the key
// path ("scenes/main.json: entities[1] (id \"bottle\").transform.position: expected ..."):
// - Fatal: not JSON, top level not an object, unsupported format_version, "entities"
//   not an array. No scene is produced (on hot reload the running scene stays).
// - Errors: a bad value, a duplicate id, a missing parent. The scene still loads; the
//   bad part (field, component or entity) is skipped or defaulted, as the message says.
// - Warnings: unknown keys (typos), a missing format_version, a second environment.

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "scene/Scene.h"

namespace engine {

inline constexpr int kSceneFormatVersion = 1;

struct SceneLoadResult {
    std::unique_ptr<Scene> scene;  // null on a fatal error
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
    bool ok() const { return scene != nullptr; }
    bool clean() const { return scene != nullptr && errors.empty(); }
};

// Parses scene JSON. `file` prefixes every message (use the game-relative path).
SceneLoadResult parse_scene(std::string_view text, std::string_view file);
// Reads and parses a scene file.
SceneLoadResult load_scene_file(const std::filesystem::path& path, std::string_view file);

// Writes the scene as format-version-1 JSON (2-space indent, entities in creation order,
// default values omitted where the format says they are optional).
std::string serialize_scene(const Scene& scene);
bool save_scene_file(const Scene& scene, const std::filesystem::path& path, std::string& error);

}  // namespace engine
