#pragma once

// The CPU side of a scene's baked lightmaps (Phase 10b; README "Baked lightmaps"): its `lightmaps`
// component's bake (assets/LightmapFile.h), read on the job system while the scene loads, and which
// of the scene's instances it lights. GameSession owns one.
//
//   prepare(scene, path)  the pending scene's bake: reuses the loaded one when the folder is the
//                         same, else starts a read on a worker. True once ready (or missing: the
//                         scene then runs without, logged with the bake command, or the scene has
//                         no component). The scene swap waits for it, like the terrain.
//   activate(scene)       the prepared bake becomes the running scene's; matches its records to the
//                         scene's entities (by id and model).
//   record_of(e, world)   the record lighting entity `e` at `world` (-1: none, or it moved).
//
// Threading: main thread only; the job touches only its own Load.

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>

#include <entt/entity/entity.hpp>
#include <glm/glm.hpp>

#include "rendering/LightmapDesc.h"

namespace engine {

class JobSystem;
class Scene;

class SceneLightmaps {
public:
    struct Load {
        std::filesystem::path folder;   // absolute
        std::string relative;           // game-relative, for messages
        std::uint64_t version = 0;
        std::atomic<bool> done{false};
        std::shared_ptr<lightmap::LightmapBundle> bundle;  // null: missing or unreadable
        std::string error;
    };

    SceneLightmaps() = default;
    ~SceneLightmaps();
    SceneLightmaps(const SceneLightmaps&) = delete;
    SceneLightmaps& operator=(const SceneLightmaps&) = delete;

    // `scene_path`: the scene file (game-relative; the default folder is baked/<its name>).
    bool prepare(const Scene& scene, const std::string& scene_path, const std::filesystem::path& game_folder,
                 JobSystem* jobs);
    void wait();
    void activate(const Scene& scene);
    void clear();

    // The running scene's settings and bake (null when it has none or the files are missing).
    const lightmap::LightmapSettings& settings() const { return settings_; }
    bool has_component() const { return has_component_; }
    std::shared_ptr<const lightmap::LightmapBundle> bundle() const {
        return active_ ? std::shared_ptr<const lightmap::LightmapBundle>(active_->bundle) : nullptr;
    }
    std::uint64_t version() const { return active_ ? active_->version : 0; }
    // The prepared (pending) scene's.
    std::shared_ptr<const lightmap::LightmapBundle> prepared_bundle() const {
        return prepared_ ? std::shared_ptr<const lightmap::LightmapBundle>(prepared_->bundle) : nullptr;
    }
    std::uint64_t prepared_version() const { return prepared_ ? prepared_->version : 0; }
    const lightmap::LightmapSettings& prepared_settings() const { return prepared_settings_; }
    bool prepared_has_component() const { return prepared_component_; }

    std::int32_t record_of(entt::entity e, const glm::mat4& world) const;

    // Game-relative folder of a scene's bake: lightmaps.path, or baked/<scene file name>.
    static std::string folder_of(const lightmap::LightmapSettings& settings, const std::string& scene_path);

private:
    static void run(Load& l);

    std::shared_ptr<Load> active_, prepared_;
    lightmap::LightmapSettings settings_, prepared_settings_;
    bool has_component_ = false, prepared_component_ = false;
    std::unordered_map<entt::entity, std::int32_t> records_;
    std::uint64_t next_version_ = 1;
};

}  // namespace engine
