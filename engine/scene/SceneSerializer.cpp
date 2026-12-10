#include "scene/SceneSerializer.h"

#include <algorithm>
#include <format>
#include <fstream>

#include "audio/AudioJson.h"
#include "platform/FileSystem.h"
#include "scene/SceneJson.h"

namespace engine {
namespace {

void prefix(std::vector<std::string>& messages, std::string_view file) {
    if (file.empty()) return;
    for (auto& m : messages) m = std::format("{}: {}", file, m);
}

SceneLoadResult finish(SceneLoadResult r, json::Diagnostics& diag, std::string_view file) {
    r.errors = std::move(diag.errors);
    r.warnings = std::move(diag.warnings);
    prefix(r.errors, file);
    prefix(r.warnings, file);
    return r;
}

}  // namespace

SceneLoadResult parse_scene(std::string_view text, std::string_view file) {
    SceneLoadResult result;
    json::Diagnostics diag;
    json::ParseResult parsed = json::parse(text);
    if (!parsed.ok()) {
        diag.error("", std::format("{} (the file is not valid JSON)", parsed.error));
        return finish(std::move(result), diag, file);
    }
    const json::Value& root = parsed.value;
    if (!root.is_object()) {
        diag.error("", std::format("the top level must be an object {{ \"format_version\": 1, \"entities\": [...] }}, "
                                   "got {}",
                                   json::describe(root)));
        return finish(std::move(result), diag, file);
    }
    json::warn_unknown_keys(root, "", {"format_version", "name", "preload_effects", "preload_sounds", "entities"}, diag);

    if (const auto it = root.find("format_version"); it == root.end()) {
        diag.warn("format_version", std::format("missing; assuming {}. Add \"format_version\": {} at the top",
                                                kSceneFormatVersion, kSceneFormatVersion));
    } else if (!it->is_number_integer()) {
        diag.error("format_version", std::format("expected the integer {}, got {}", kSceneFormatVersion,
                                                 json::describe(*it)));
        return finish(std::move(result), diag, file);
    } else if (const auto version = it->get<std::int64_t>(); version != kSceneFormatVersion) {
        diag.error("format_version",
                   version > kSceneFormatVersion
                       ? std::format("{} is newer than this engine supports ({}); update the engine", version,
                                     kSceneFormatVersion)
                       : std::format("{} is not a valid version; this engine reads version {}", version,
                                     kSceneFormatVersion));
        return finish(std::move(result), diag, file);
    }

    auto scene = std::make_unique<Scene>();
    if (const auto it = root.find("name"); it != root.end()) {
        if (it->is_string()) {
            scene->name = it->get<std::string>();
        } else {
            diag.error("name", std::format("expected a string, got {}; ignored", json::describe(*it)));
        }
    }

    if (const auto it = root.find("preload_effects"); it != root.end()) {
        if (!it->is_array()) {
            diag.error("preload_effects", std::format("expected a list of effect references such as [\"builtin:sparks\", "
                                                      "\"effects/hit.json\"], got {}; ignored",
                                                      json::describe(*it)));
        } else {
            for (std::size_t i = 0; i < it->size(); ++i) {
                std::string ref;
                if (scene_json::read_effect_reference((*it)[i], json::join("preload_effects", i), diag, ref) &&
                    std::find(scene->preload_effects.begin(), scene->preload_effects.end(), ref) ==
                        scene->preload_effects.end()) {
                    scene->preload_effects.push_back(std::move(ref));
                }
            }
        }
    }

    if (const auto it = root.find("preload_sounds"); it != root.end()) {
        if (!it->is_array()) {
            diag.error("preload_sounds", std::format("expected a list of sound files such as [\"assets/sounds/hit.wav\"], "
                                                     "got {}; ignored",
                                                     json::describe(*it)));
        } else {
            for (std::size_t i = 0; i < it->size(); ++i) {
                std::string path;
                if (audio_json::read_sound_path((*it)[i], json::join("preload_sounds", i), diag, path) &&
                    std::find(scene->preload_sounds.begin(), scene->preload_sounds.end(), path) ==
                        scene->preload_sounds.end()) {
                    scene->preload_sounds.push_back(std::move(path));
                }
            }
        }
    }

    std::vector<scene_json::PendingParent> parents;
    if (const auto it = root.find("entities"); it != root.end()) {
        if (!it->is_array()) {
            diag.error("entities", std::format("expected an array [ {{ entity }}, ... ], got {}",
                                               json::describe(*it)));
            return finish(std::move(result), diag, file);
        }
        for (std::size_t i = 0; i < it->size(); ++i) {
            scene_json::read_entity(*scene, (*it)[i], json::join("entities", i), diag, parents, /*require_id=*/true);
        }
    } else {
        diag.warn("entities", "missing; the scene is empty");
    }
    scene_json::resolve_parents(*scene, parents, diag);
    scene->update_transforms();
    result.scene = std::move(scene);
    return finish(std::move(result), diag, file);
}

SceneLoadResult load_scene_file(const std::filesystem::path& path, std::string_view file) {
    std::string error;
    auto text = fs::read_text_file(path, error);
    if (!text) {
        SceneLoadResult r;
        r.errors.push_back(std::format("{}: {}", file, error));
        return r;
    }
    return parse_scene(*text, file);
}

std::string serialize_scene(const Scene& scene) {
    json::Value root = json::Value::object();
    root["format_version"] = kSceneFormatVersion;
    if (!scene.name.empty()) root["name"] = scene.name;
    if (!scene.preload_effects.empty()) {
        json::Value list = json::Value::array();
        for (const std::string& r : scene.preload_effects) list.push_back(r);
        root["preload_effects"] = std::move(list);
    }
    if (!scene.preload_sounds.empty()) {
        json::Value list = json::Value::array();
        for (const std::string& r : scene.preload_sounds) list.push_back(r);
        root["preload_sounds"] = std::move(list);
    }
    std::vector<std::pair<std::uint64_t, entt::entity>> order;
    for (auto [e, id] : scene.registry().view<const EntityId>().each()) {
        if (!scene.registry().all_of<PendingDestroy>(e)) order.emplace_back(id.order, e);
    }
    std::sort(order.begin(), order.end());
    json::Value entities = json::Value::array();
    for (const auto& [o, e] : order) entities.push_back(scene_json::write_entity(scene, e));
    root["entities"] = std::move(entities);
    return root.dump(2) + "\n";
}

bool save_scene_file(const Scene& scene, const std::filesystem::path& path, std::string& error) {
    const std::string text = serialize_scene(scene);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        error = std::format("cannot open {} for writing", path.string());
        return false;
    }
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!out) {
        error = std::format("writing {} failed", path.string());
        return false;
    }
    return true;
}

}  // namespace engine
