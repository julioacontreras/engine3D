#include "runtime/GameSession.h"

#include <algorithm>
#include <cstdlib>
#include <format>

#include "core/Log.h"
#include "core/Profiler.h"
#include "core/Time.h"
#include "physics/ScenePhysics.h"
#include "platform/Input.h"
#include "scene/SceneSerializer.h"

namespace engine {

GameSession::GameSession() : scene_(std::make_unique<Scene>()) {
    // Development override: ENGINE_PHYSICS_VIEW=1 starts with the physics debug view (F3) on.
    if (const char* v = std::getenv("ENGINE_PHYSICS_VIEW"); v != nullptr && v[0] == '1') physics_debug_view_ = true;
}
GameSession::~GameSession() { shutdown(); }

bool GameSession::init(const GameSessionDesc& desc) {
    desc_ = desc;
    assets_.set_game_folder(desc.game_folder);
    assets_.set_job_system(desc.jobs);
    assets_.set_transcode_target(desc.transcode_target);
    overlay_text_.reserve(8192);
    changed_files_.reserve(16);
    time_.fixed_delta = desc.fixed_step_seconds;

    if (desc.start_scene.empty()) {
        ENGINE_LOG_INFO("No start_scene in game.json; running an empty scene");
        start_physics();
        start_scripts();
        started_ = true;
    } else if (!begin_load(desc.start_scene, {})) {
        ENGINE_LOG_ERROR("The start scene {} did not load; running an empty scene. Fix the file and it reloads.",
                         desc.start_scene);
        scene_path_ = normalize_game_path(desc.start_scene);  // so a fixed file hot-reloads
        start_physics();
        start_scripts();
        started_ = true;
    } else {
        assets_.update();
        if (assets_.settled(pending_models(), std::span(&pending_->environment, 1)) &&
            collision_meshes_.prepare(*pending_->scene, assets_, desc_.jobs)) {
            activate_pending();
        }
    }

    if (desc.hot_reload && !desc.game_folder.empty()) {
        FileWatcher::Config wc;
        wc.folders = {desc.game_folder / "scenes", desc.game_folder / "scripts"};
        wc.extensions = {".json", ".lua"};
        wc.interval_ms = 250;
        watcher_.start(std::move(wc));
        FileWatcher::Config ac;
        ac.folders = {desc.game_folder / "assets"};
        ac.extensions = {".gltf", ".glb", ".bin", ".png", ".jpg", ".jpeg", ".ktx2", ".hdr"};
        ac.interval_ms = 500;
        asset_watcher_.start(std::move(ac));
        ENGINE_LOG_INFO("Hot reload: watching scenes/, scripts/ and assets/");
    }
    return true;
}

void GameSession::shutdown() {
    watcher_.stop();
    asset_watcher_.stop();
    drop_pending();
    scripts_.shutdown();
    physics_.reset();
    if (scene_) release_assets(*scene_);
    assets_.release_environment(environment_);
    environment_ = {};
    assets_.collect_unused();
}

void GameSession::start_scripts() {
    ScriptContext ctx;
    ctx.game_folder = desc_.game_folder;
    ctx.input = desc_.input;
    ctx.time = &time_;
    ctx.assets = &assets_;
    ctx.request_scene_load = [this](const std::string& path, PropertyValue data) {
        request_scene(path, std::move(data));
    };
    ctx.scene_data = &scene_data_;
    ctx.scene_loading = [this] { return loading(); };
    ctx.scene_load_progress = [this] { return load_progress(); };
    ctx.set_mouse_captured = desc_.set_mouse_captured;
    ctx.overlay_text = &overlay_text_;
    ctx.on_spawned = [this](entt::entity e) {
        acquire_assets(*scene_, e, "scene.spawn");
        if (physics_) physics_->add_entity(e);
    };
    ctx.physics = physics_.get();
    scripts_.init(*scene_, std::move(ctx));
    // Build the instances and run on_start now, while the scene is being activated, not in
    // the first update: compiling a dozen scripts takes milliseconds, and an on_start that
    // captures the mouse waits on the window server (measured up to 120 ms). For the start
    // scene this runs before the window is shown and the first frame is timed.
    scripts_.start_pending();
}

void GameSession::start_physics() {
    physics_ = std::make_unique<ScenePhysics>();
    physics_->init(*scene_, &collision_meshes_, &assets_, desc_.jobs);
    collision_meshes_.collect_unused();  // shapes only the previous scene used
}

void GameSession::dispatch_physics_events() {
    for (const SceneContactEvent& ev : physics_->events()) {
        switch (ev.type) {
            case PhysicsEventType::CollisionBegin:
                scripts_.on_collision(ev.a, ev.b, {ev.point, ev.normal, ev.speed});
                scripts_.on_collision(ev.b, ev.a, {ev.point, -ev.normal, ev.speed});
                break;
            case PhysicsEventType::CollisionEnd:
                scripts_.on_collision_end(ev.a, ev.b);
                scripts_.on_collision_end(ev.b, ev.a);
                break;
            case PhysicsEventType::TriggerEnter:
            case PhysicsEventType::TriggerExit: {
                const bool enter = ev.type == PhysicsEventType::TriggerEnter;
                scripts_.on_trigger(ev.a, ev.b, enter);
                scripts_.on_trigger(ev.b, ev.a, enter);
                break;
            }
        }
    }
}

void GameSession::update_physics_debug_lines() {
    physics_debug_lines_.clear();
    if (!physics_debug_view_ || !physics_) return;
    ENGINE_PROFILE_SCOPE("Physics view lines");
    // Seen from the active camera (the lowest creation order), else from the origin.
    DebugViewParams params;
    std::uint64_t best = ~0ull;
    for (auto [e, c, t, id] : scene_->registry().view<const Camera, const Transform, const EntityId>().each()) {
        (void)e;
        if (c.active && id.order < best) {
            best = id.order;
            const glm::mat4& w = t.world();
            params.eye = glm::vec3(w[3]);
            params.forward = -glm::vec3(w[2]);  // cameras look along -Z
            params.fov_y_radians = glm::radians(c.fov_y_degrees);
        }
    }
    physics_->collect_debug_lines(physics_debug_lines_, params);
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
            ENGINE_LOG_ERROR("scene.spawn: entity \"{}\": mesh_renderer.model \"{}\" is not used by the scene file; "
                             "models load with the scene, so add an entity that uses it to the scene (it may be "
                             "hidden with \"visible\": false)",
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

EnvironmentHandle GameSession::acquire_environment(const Scene& scene, std::string_view file) {
    std::string hdri;
    float rotation = 0.0f;
    if (const auto env = scene.registry().view<const EnvironmentSettings>(); !env.empty()) {
        const EnvironmentSettings& e = scene.registry().get<const EnvironmentSettings>(env.front());
        hdri = e.hdri;
        rotation = e.rotation_degrees;
    }
    std::string error;
    EnvironmentHandle h = assets_.acquire_environment(hdri, rotation, error);
    if (!h.valid()) {
        ENGINE_LOG_WARN("{}: environment.hdri: {}; using the built-in sky", file, error);
        h = assets_.acquire_environment({}, rotation, error);
    }
    return h;
}

std::vector<ModelHandle> GameSession::pending_models() const {
    std::vector<ModelHandle> out;
    if (!pending_) return out;
    for (auto [e, m] : pending_->scene->registry().view<const MeshRenderer>().each()) {
        (void)e;
        if (m.handle.valid()) out.push_back(m.handle);
    }
    return out;
}

bool GameSession::begin_load(const std::string& path, PropertyValue data) {
    ENGINE_PROFILE_FUNCTION();
    const std::int64_t start = Clock::now_ns();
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
    // A newer request replaces a pending one. New references first, so assets both
    // requests use are not cancelled.
    auto next = std::make_unique<Pending>();
    next->path = rel;
    next->scene = std::move(result.scene);
    next->data = std::move(data);
    next->start_ns = start;
    next->error_count = result.errors.size();
    acquire_assets(*next->scene, rel);
    next->environment = acquire_environment(*next->scene, rel);
    drop_pending();
    pending_ = std::move(next);
    ENGINE_LOG_INFO("Scene {} parsed in {:.2f} ms; loading {} assets in the background", rel,
                    ns_to_ms(Clock::now_ns() - start), assets_.loads_in_flight());
    return true;
}

void GameSession::drop_pending() {
    if (!pending_) return;
    if (pending_->uploading) ++serial_;  // the renderer's upload of it is stale
    release_assets(*pending_->scene);
    assets_.release_environment(pending_->environment);
    pending_.reset();
    assets_.collect_unused();  // cancels loads nobody needs any more
}

void GameSession::activate_pending() {
    ENGINE_PROFILE_FUNCTION();
    std::unique_ptr<Pending> p = std::move(pending_);
    const bool uploaded = p->uploading;
    scripts_.shutdown();  // on_destroy for the old scene's instances
    physics_.reset();
    release_assets(*scene_);
    assets_.release_environment(environment_);
    assets_.collect_unused();

    scene_ = std::move(p->scene);
    environment_ = p->environment;
    scene_path_ = p->path;
    scene_data_ = std::move(p->data);
    time_.elapsed = 0.0;
    time_.frame = 0;
    start_physics();
    start_scripts();
    started_ = true;
    requested_versions_ = uploaded ? std::move(p->versions) : asset_versions(*scene_, environment_);
    ENGINE_LOG_INFO("Scene {} active {:.1f} ms after the request: {} entities, {} models ({} assets alive, {:.1f} MB "
                    "decoded data waiting for upload), {} scripts{}",
                    scene_path_, ns_to_ms(Clock::now_ns() - p->start_ns), scene_->entity_count(),
                    assets_.live_model_count(), assets_.live_count(),
                    static_cast<double>(assets_.cpu_bytes()) / (1024.0 * 1024.0),
                    scene_->registry().view<const Script>().size(),
                    p->error_count == 0 ? "" : std::format(" ({} errors above)", p->error_count));
}

bool GameSession::load_scene(const std::string& path, PropertyValue data) {
    if (!begin_load(path, std::move(data))) return false;
    assets_.wait_all();
    while (!collision_meshes_.prepare(*pending_->scene, assets_, desc_.jobs)) collision_meshes_.wait();
    activate_pending();
    return true;
}

void GameSession::request_scene(const std::string& path, PropertyValue data) {
    requested_scene_ = path;
    requested_data_ = std::move(data);
}

float GameSession::load_progress() const {
    if (!pending_) return requested_scene_.empty() ? 1.0f : 0.0f;
    // Parsing counts as done; the rest is the assets' own progress.
    return assets_.progress(pending_models(), std::span(&pending_->environment, 1));
}

const std::string& GameSession::loading_path() const {
    static const std::string kNone;
    if (!requested_scene_.empty()) return requested_scene_;
    return pending_ ? pending_->path : kNone;
}

void GameSession::handle_file_changes() {
    changed_files_.clear();
    if (watcher_.poll(changed_files_)) {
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
    changed_files_.clear();
    if (asset_watcher_.poll(changed_files_)) {
        std::vector<std::string> targets;
        for (const auto& abs : changed_files_) {
            const std::string rel = abs.lexically_relative(desc_.game_folder).generic_string();
            if (assets_.reload(rel)) {
                ENGINE_LOG_INFO("Hot reload: {} changed; reloading it in the background", rel);
                continue;
            }
            // A texture or .bin next to a glTF file: reload the models of that folder.
            targets.clear();
            assets_.find_in_folder(std::filesystem::path(rel).parent_path().generic_string(), targets);
            for (const std::string& t : targets) {
                if (assets_.reload(t)) ENGINE_LOG_INFO("Hot reload: {} changed; reloading {} in the background", rel, t);
            }
        }
    }
}

std::vector<std::pair<std::uint32_t, std::uint64_t>> GameSession::asset_versions(const Scene& scene,
                                                                                 EnvironmentHandle environment) const {
    std::vector<std::pair<std::uint32_t, std::uint64_t>> out;
    for (auto [e, m] : scene.registry().view<const MeshRenderer>().each()) {
        (void)e;
        const AssetSlot* s = assets_.model(m.handle);
        if (s == nullptr) continue;
        const bool listed = std::any_of(out.begin(), out.end(), [&](const auto& v) { return v.first == m.handle.index; });
        if (!listed) out.emplace_back(m.handle.index, s->version);
    }
    if (const AssetSlot* s = assets_.environment(environment)) out.emplace_back(environment.index, s->version);
    return out;
}

bool GameSession::current_assets_changed() {
    // An asset hot reload finished for a model or the environment of the current scene.
    for (const auto& [index, version] : requested_versions_) {
        if (index < assets_.slots().size() && assets_.slots()[index].version != version) return true;
    }
    return false;
}

bool GameSession::apply_pending() {
    assets_.update();
    handle_file_changes();
    if (!requested_scene_.empty()) {
        const std::string next = std::move(requested_scene_);
        requested_scene_.clear();
        ENGINE_LOG_INFO("Switching to scene {} (loading in the background)", next);
        begin_load(next, std::move(requested_data_));
        requested_data_ = {};
        reload_scene_ = false;
    } else if (reload_scene_) {
        reload_scene_ = false;
        ENGINE_LOG_INFO("Hot reload: {} changed; reloading the scene", scene_path_);
        begin_load(scene_path_, scene_data_);  // the data the scene started with
    }
    if (pending_ && pending_->uploading) return false;  // waiting for the renderer's upload
    if (pending_) {
        assets_.update();  // inline loads (no job system) finished in begin_load
        // Assets decoded and physics collision meshes cooked (both on workers).
        if (assets_.settled(pending_models(), std::span(&pending_->environment, 1)) &&
            collision_meshes_.prepare(*pending_->scene, assets_, desc_.jobs)) {
            ++serial_;
            if (!desc_.swap_after_upload) {
                activate_pending();
                return true;
            }
            // Loaded: the renderer uploads it while the current scene keeps running; the
            // swap happens in render_assets_uploaded().
            pending_->uploading = true;
            pending_->versions = asset_versions(*pending_->scene, pending_->environment);
            ENGINE_LOG_INFO("Scene {} loaded {:.1f} ms after the request; uploading to the GPU", pending_->path,
                            ns_to_ms(Clock::now_ns() - pending_->start_ns));
            return true;
        }
    }
    if (started_ && current_assets_changed()) {
        requested_versions_ = asset_versions(*scene_, environment_);
        ++serial_;
        return true;
    }
    return false;
}

void GameSession::fixed_update(double step_seconds) {
    time_.fixed_delta = step_seconds;
    scripts_.fixed_update(step_seconds);
    if (physics_) {
        physics_->fixed_step(static_cast<float>(step_seconds));
        dispatch_physics_events();
    }
}

void GameSession::update(double dt, double alpha) {
    ENGINE_PROFILE_SCOPE("Game update");
    if (desc_.input != nullptr && desc_.input->key_pressed(Key::F3)) {
        physics_debug_view_ = !physics_debug_view_;
        ENGINE_LOG_INFO("Physics debug view {}", physics_debug_view_ ? "on (F3)" : "off (F3)");
    }
    if (physics_) physics_->interpolate(static_cast<float>(alpha));
    time_.delta = dt;
    time_.elapsed += dt;
    ++time_.frame;
    overlay_text_.clear();  // keeps capacity
    scripts_.update(dt);
    if (scene_->has_pending_destroy()) {
        scene_->flush_destroyed([this](entt::entity e) {
            scripts_.on_entity_destroyed(e);
            if (physics_) physics_->remove_entity(e);
            if (MeshRenderer* m = scene_->registry().try_get<MeshRenderer>(e)) {
                assets_.release_model(m->handle);
                m->handle = {};
            }
        });
    }
    scene_->update_transforms();
    update_physics_debug_lines();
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
    out.physics_debug_view = physics_debug_view_;
    out.debug_lines = physics_debug_lines_.lines;
    out.debug_lines_truncated = physics_debug_lines_.truncated;
}

SceneRenderAssets GameSession::render_assets() const {
    const bool pending = pending_ && pending_->uploading;
    const Scene& scene = pending ? *pending_->scene : *scene_;
    const EnvironmentHandle environment = pending ? pending_->environment : environment_;
    SceneRenderAssets a;
    // Models in the order the scene's entities first use them, so "the first model" is
    // the first mesh_renderer in the file.
    std::vector<std::pair<std::uint64_t, std::uint32_t>> first_use;
    for (auto [e, m, id] : scene.registry().view<const MeshRenderer, const EntityId>().each()) {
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
        const AssetSlot* m = assets_.model(ModelHandle{index});
        if (m == nullptr) continue;  // version 0 = failed to load (reported): the renderer skips it
        a.models.push_back({index, m->absolute, m->version, m->model});
    }
    if (const AssetSlot* env = assets_.environment(environment)) {
        a.environment.hdri = env->absolute;
        a.environment.rotation_degrees = env->rotation_degrees;
        a.environment.version = env->version;
        a.environment.data = env->environment;
    }
    if (const auto env = scene.registry().view<const EnvironmentSettings>(); !env.empty()) {
        const EnvironmentSettings& e = scene.registry().get<const EnvironmentSettings>(env.front());
        a.environment.exposure_ev = e.exposure_ev;
        a.environment.sky = e.atmosphere ? RenderSky::Atmosphere : RenderSky::Hdri;
        a.environment.hdri_blend = e.hdri_blend;
        a.environment.fog = {e.fog_density, e.fog_anisotropy, e.fog_height, e.fog_height_falloff,
                             e.fog_albedo,  e.fog_ambient,    e.fog_range};
    }
    // The first enabled directional light (file order): the procedural sky's first lighting.
    std::uint64_t first = ~0ull;
    for (auto [e, l, t, id] : scene.registry().view<const Light, const Transform, const EntityId>().each()) {
        (void)e;
        if (l.type != LightType::Directional || !l.enabled || id.order >= first) continue;
        first = id.order;
        a.environment.has_sun_direction = true;
        a.environment.sun_direction = glm::normalize(-glm::vec3(t.world()[2]));
    }
    return a;
}

void GameSession::render_assets_uploaded() {
    if (pending_ && pending_->uploading) activate_pending();  // the swap waited for the upload
    // CPU copies of what the renderer now holds (a newer version still needs its data).
    for (const auto& [index, version] : requested_versions_) {
        if (index < assets_.slots().size() && assets_.slots()[index].version == version) assets_.release_cpu_data(index);
    }
}

}  // namespace engine
