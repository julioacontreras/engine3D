#include "runtime/SceneLightmaps.h"

#include <format>
#include <thread>

#include "assets/AssetManager.h"
#include "assets/LightmapFile.h"
#include "core/JobSystem.h"
#include "core/Log.h"
#include "ecs/Components.h"
#include "scene/Scene.h"

namespace engine {

SceneLightmaps::~SceneLightmaps() { wait(); }

std::string SceneLightmaps::folder_of(const lightmap::LightmapSettings& s, const std::string& scene_path) {
    if (!s.path.empty()) return normalize_game_path(s.path);
    return "baked/" + std::filesystem::path(scene_path).stem().string();
}

void SceneLightmaps::run(Load& l) {
    auto bundle = std::make_shared<lightmap::LightmapBundle>();
    if (lightmap::read_bundle(l.folder, *bundle, l.error)) {
        bundle->folder = l.relative;
        l.bundle = std::move(bundle);
    }
    l.done.store(true, std::memory_order_release);
}

bool SceneLightmaps::prepare(const Scene& scene, const std::string& scene_path, const std::filesystem::path& game_folder,
                             JobSystem* jobs) {
    prepared_component_ = false;
    prepared_settings_ = {};
    for (auto [e, l] : scene.registry().view<const Lightmaps>().each()) {
        (void)e;
        prepared_component_ = true;
        prepared_settings_ = l.settings;
        break;
    }
    if (!prepared_component_ || !prepared_settings_.enabled) {
        prepared_.reset();
        return true;
    }
    const std::string relative = folder_of(prepared_settings_, scene_path);
    const std::filesystem::path folder = game_folder / relative;
    if (prepared_ && prepared_->folder == folder) return prepared_->done.load(std::memory_order_acquire);
    if (active_ && active_->folder == folder) {  // a hot reload of the same scene: keep the bake
        prepared_ = active_;
        return true;
    }
    auto l = std::make_shared<Load>();
    l->folder = folder;
    l->relative = relative;
    l->version = next_version_++;
    prepared_ = l;
    if (jobs != nullptr && jobs->running()) {
        jobs->submit([l] { run(*l); }, JobPriority::Background);
        return false;
    }
    run(*l);
    return true;
}

void SceneLightmaps::wait() {
    for (const auto& l : {prepared_, active_}) {
        while (l && !l->done.load(std::memory_order_acquire)) std::this_thread::yield();
    }
}

void SceneLightmaps::activate(const Scene& scene) {
    active_ = prepared_;
    settings_ = prepared_settings_;
    has_component_ = prepared_component_;
    records_.clear();
    if (!has_component_ || !settings_.enabled) return;
    if (!active_ || !active_->bundle) {
        ENGINE_LOG_WARN("Lightmaps: no bake in {} ({}); the scene is lit by its probes and the sky. Bake it with: "
                        "engine <game> --bake-lighting --scene <this scene>",
                        active_ ? active_->relative : std::string("?"), active_ ? active_->error : std::string());
        return;
    }
    const lightmap::LightmapBundle& b = *active_->bundle;
    std::size_t missing = 0;
    for (std::size_t i = 0; i < b.instances.size(); ++i) {
        const lightmap::InstanceRecord& r = b.instances[i];
        const entt::entity e = scene.find(r.entity);
        const MeshRenderer* m = e != entt::null ? scene.registry().try_get<MeshRenderer>(e) : nullptr;
        const std::int32_t mesh_index = m != nullptr && m->mesh_index != MeshRenderer::kWholeModel ? m->mesh_index : -1;
        if (m == nullptr || normalize_game_path(m->model) != r.model || mesh_index != r.mesh_index ||
            m->mesh_name != r.mesh_name) {
            ++missing;
            continue;
        }
        records_[e] = static_cast<std::int32_t>(i);
    }
    ENGINE_LOG_INFO("Lightmaps: {} ({} page(s) of {}, {} mode) light {} of the scene's instances{}", active_->relative,
                    b.layers, b.size, lightmap::mode_name(b.mode), records_.size(),
                    missing > 0 ? std::format("; {} records name entities or models the scene no longer has (bake again)",
                                              missing)
                                : std::string());
}

void SceneLightmaps::clear() { prepared_.reset(); }

std::int32_t SceneLightmaps::record_of(entt::entity e, const glm::mat4& world) const {
    if (records_.empty()) return -1;
    const auto it = records_.find(e);
    if (it == records_.end()) return -1;
    const glm::mat4& baked = active_->bundle->instances[static_cast<std::size_t>(it->second)].world;
    for (int c = 0; c < 4; ++c) {
        const glm::vec4 d = glm::abs(baked[c] - world[c]);
        if (d.x > 1e-3f || d.y > 1e-3f || d.z > 1e-3f || d.w > 1e-3f) return -1;  // moved since the bake
    }
    return it->second;
}

}  // namespace engine
