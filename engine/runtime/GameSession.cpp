#include "runtime/GameSession.h"

#include <algorithm>
#include <format>

#include "core/Log.h"
#include "core/Profiler.h"
#include "scene/SceneSerializer.h"

namespace engine {

GameSession::GameSession() : scene_(std::make_unique<Scene>()) {}
GameSession::~GameSession() { shutdown(); }

bool GameSession::init(const GameSessionDesc& desc) {
    desc_ = desc;
    assets_.set_game_folder(desc.game_folder);
    overlay_text_.reserve(8192);
    changed_files_.reserve(16);
    time_.fixed_delta = desc.fixed_step_seconds;

    if (desc.start_scene.empty()) {
        ENGINE_LOG_INFO("No start_scene in game.json; running an empty scene");
        start_scripts();
    } else if (!load_scene(desc.start_scene)) {
        ENGINE_LOG_ERROR("The start scene {} did not load; running an empty scene. Fix the file and it reloads.",
                         desc.start_scene);
        scene_path_ = normalize_game_path(desc.start_scene);  // so a fixed file hot-reloads
        start_scripts();
    }

    if (desc.hot_reload && !desc.game_folder.empty()) {
        FileWatcher::Config wc;
        wc.folders = {desc.game_folder / "scenes", desc.game_folder / "scripts"};
        wc.extensions = {".json", ".lua"};
        wc.interval_ms = 250;
        watcher_.start(std::move(wc));
        ENGINE_LOG_INFO("Hot reload: watching scenes/ and scripts/");
    }
    return true;
}

void GameSession::shutdown() {
    watcher_.stop();
    scripts_.shutdown();
    if (scene_) release_assets(*scene_);
    assets_.collect_unused();
}

void GameSession::start_scripts() {
    ScriptContext ctx;
    ctx.game_folder = desc_.game_folder;
    ctx.input = desc_.input;
    ctx.time = &time_;
    ctx.assets = &assets_;
    ctx.request_scene_load = [this](const std::string& path) { request_scene(path); };
    ctx.set_mouse_captured = desc_.set_mouse_captured;
    ctx.overlay_text = &overlay_text_;
    ctx.on_spawned = [this](entt::entity e) { acquire_assets(*scene_, e, "scene.spawn"); };
    scripts_.init(*scene_, std::move(ctx));
}

void GameSession::acquire_assets(Scene& scene, entt::entity e, std::string_view file) {
    MeshRenderer* m = scene.registry().try_get<MeshRenderer>(e);
    if (m == nullptr || m->handle.valid()) return;
    std::string error;
    if (file == "scene.spawn") {
        // During play: only models the scene already uses (no loading mid-frame).
        m->handle = assets_.find_model(m->model);
        if (m->handle.valid()) {
            assets_.add_reference(m->handle);
        } else {
            ENGINE_LOG_ERROR("scene.spawn: entity \"{}\": mesh_renderer.model \"{}\" is not used by the scene file, "
                             "and models load only at scene load (Phase 4); add an entity that uses it to the scene "
                             "(it may be hidden with \"visible\": false)",
                             scene.id_of(e), m->model);
        }
        return;
    }
    m->handle = assets_.acquire_model(m->model, error);
    if (!m->handle.valid()) {
        ENGINE_LOG_ERROR("{}: entity \"{}\": mesh_renderer.model: {}; the entity is not drawn", file, scene.id_of(e),
                         error);
    }
}

void GameSession::acquire_assets(Scene& scene, std::string_view file) {
    for (auto e : scene.registry().view<MeshRenderer>()) acquire_assets(scene, e, file);
}

void GameSession::release_assets(Scene& scene) {
    for (auto [e, m] : scene.registry().view<MeshRenderer>().each()) {
        (void)e;
        assets_.release_model(m.handle);
        m.handle = {};
    }
}

bool GameSession::load_scene(const std::string& path) {
    ENGINE_PROFILE_FUNCTION();
    const std::string rel = normalize_game_path(path);
    std::filesystem::path file;
    std::string error;
    if (!resolve_game_path(desc_.game_folder, rel, file, error)) {
        ENGINE_LOG_ERROR("Scene {}: {}", rel, error);
        return false;
    }
    SceneLoadResult result = load_scene_file(file, rel);
    for (const auto& w : result.warnings) ENGINE_LOG_WARN("{}", w);
    for (const auto& e : result.errors) ENGINE_LOG_ERROR("{}", e);
    if (!result.ok()) {
        ENGINE_LOG_ERROR("Scene {} was not loaded", rel);
        return false;
    }
    Scene& next = *result.scene;
    if (const auto env = next.registry().view<const EnvironmentSettings>(); !env.empty()) {
        const EnvironmentSettings& e = next.registry().get<const EnvironmentSettings>(env.front());
        std::filesystem::path hdri;
        if (!e.hdri.empty() && !resolve_game_path(desc_.game_folder, e.hdri, hdri, error)) {
            ENGINE_LOG_WARN("{}: environment.hdri: {}; using the built-in sky", rel, error);
        }
    }
    // New references first, then the old scene's: models both scenes use stay loaded.
    acquire_assets(next, rel);
    scripts_.shutdown();  // on_destroy for the old scene's instances
    release_assets(*scene_);
    assets_.collect_unused();

    scene_ = std::move(result.scene);
    scene_path_ = rel;
    time_.elapsed = 0.0;
    time_.frame = 0;
    start_scripts();
    ENGINE_LOG_INFO("Scene {} loaded: {} entities, {} models, {} scripts{}", rel, scene_->entity_count(),
                    assets_.live_model_count(), scene_->registry().view<const Script>().size(),
                    result.errors.empty() ? "" : std::format(" ({} errors above)", result.errors.size()));
    return true;
}

void GameSession::handle_file_changes() {
    changed_files_.clear();
    if (!watcher_.poll(changed_files_)) return;
    for (const auto& abs : changed_files_) {
        const std::string rel = abs.lexically_relative(desc_.game_folder).generic_string();
        if (rel.ends_with(".lua")) {
            const std::size_t n = scripts_.reload_script(rel);
            ENGINE_LOG_INFO("Hot reload: {} changed; {} script instance{} reloaded", rel, n, n == 1 ? "" : "s");
        } else if (rel == scene_path_) {
            reload_scene_ = true;
        } else {
            ENGINE_LOG_DEBUG("Hot reload: {} changed (not the current scene)", rel);
        }
    }
}

bool GameSession::apply_pending() {
    handle_file_changes();
    bool replaced = false;
    if (!requested_scene_.empty()) {
        const std::string next = std::move(requested_scene_);
        requested_scene_.clear();
        ENGINE_LOG_INFO("Switching to scene {}", next);
        replaced = load_scene(next);
        reload_scene_ = false;
    } else if (reload_scene_) {
        reload_scene_ = false;
        ENGINE_LOG_INFO("Hot reload: {} changed; reloading the scene", scene_path_);
        replaced = load_scene(scene_path_);
    }
    return replaced;
}

void GameSession::fixed_update(double step_seconds) {
    time_.fixed_delta = step_seconds;
    scripts_.fixed_update(step_seconds);
}

void GameSession::update(double dt) {
    ENGINE_PROFILE_SCOPE("Game update");
    time_.delta = dt;
    time_.elapsed += dt;
    ++time_.frame;
    overlay_text_.clear();  // keeps capacity
    scripts_.update(dt);
    if (scene_->has_pending_destroy()) {
        scene_->flush_destroyed([this](entt::entity e) {
            scripts_.on_entity_destroyed(e);
            if (MeshRenderer* m = scene_->registry().try_get<MeshRenderer>(e)) {
                assets_.release_model(m->handle);
                m->handle = {};
            }
        });
    }
    scene_->update_transforms();
}

void GameSession::build_render_world(RenderWorld& out) const {
    out.clear();
    const auto& reg = scene_->registry();
    for (auto [e, m, t] : reg.view<const MeshRenderer, const Transform>().each()) {
        if (!m.visible || !m.handle.valid()) continue;
        RenderMeshInstance& r = out.meshes.emplace_back();
        r.model = m.handle.index;
        r.mesh_index = m.mesh_index;
        r.mesh_name = m.mesh_name;
        r.world = t.world();
        r.previous_world = t.previous_world();
        r.entity = static_cast<std::uint32_t>(entt::to_integral(e));
        r.casts_shadows = m.casts_shadows;
    }
    for (auto [e, l, t] : reg.view<const Light, const Transform>().each()) {
        (void)e;
        if (!l.enabled) continue;
        RenderLight& r = out.lights.emplace_back();
        r.type = l.type == LightType::Directional ? RenderLightType::Directional
                 : l.type == LightType::Spot      ? RenderLightType::Spot
                                                  : RenderLightType::Point;
        r.position = t.world_position();
        r.direction = glm::normalize(-glm::vec3(t.world()[2]));
        r.color = l.color;
        r.intensity = l.intensity;
        r.range = l.range;
        r.inner_cone_radians = glm::radians(l.inner_cone_degrees);
        r.outer_cone_radians = glm::radians(l.outer_cone_degrees);
        r.casts_shadows = l.casts_shadows;
    }
    // Active camera: the lowest creation order wins.
    std::uint64_t best = ~0ull;
    for (auto [e, c, t, id] : reg.view<const Camera, const Transform, const EntityId>().each()) {
        (void)e;
        if (!c.active || id.order >= best) continue;
        best = id.order;
        out.has_camera = true;
        glm::mat4 w = t.world();
        for (int i = 0; i < 3; ++i) w[i] = glm::vec4(glm::normalize(glm::vec3(w[i])), 0.0f);  // remove scale
        out.camera.world = w;
        out.camera.fov_y_radians = glm::radians(c.fov_y_degrees);
        out.camera.near_plane = c.near_plane;
        out.camera.far_plane = c.far_plane;
    }
    out.overlay_text = overlay_text_;
}

SceneRenderAssets GameSession::render_assets() const {
    SceneRenderAssets a;
    // Models in the order the scene's entities first use them, so "the first model" is
    // the first mesh_renderer in the file (the Phase 4 renderer draws only that one).
    std::vector<std::pair<std::uint64_t, std::uint32_t>> first_use;
    for (auto [e, m, id] : scene_->registry().view<const MeshRenderer, const EntityId>().each()) {
        (void)e;
        if (!m.handle.valid()) continue;
        bool found = false;
        for (auto& [order, index] : first_use) {
            if (index == m.handle.index) {
                order = std::min(order, id.order);
                found = true;
            }
        }
        if (!found) first_use.emplace_back(id.order, m.handle.index);
    }
    std::sort(first_use.begin(), first_use.end());
    for (const auto& [order, index] : first_use) {
        if (const ModelAsset* m = assets_.model(ModelHandle{index})) a.models.push_back({index, m->absolute});
    }
    if (const auto env = scene_->registry().view<const EnvironmentSettings>(); !env.empty()) {
        const EnvironmentSettings& e = scene_->registry().get<const EnvironmentSettings>(env.front());
        std::filesystem::path hdri;
        std::string error;
        if (!e.hdri.empty() && resolve_game_path(desc_.game_folder, e.hdri, hdri, error)) a.environment.hdri = hdri;
        a.environment.rotation_degrees = e.rotation_degrees;
        a.environment.exposure_ev = e.exposure_ev;
    }
    return a;
}

}  // namespace engine
