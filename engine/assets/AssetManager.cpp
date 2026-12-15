#include "assets/AssetManager.h"

#include <chrono>
#include <format>
#include <system_error>
#include <thread>

#include "animation/AnimationGraphJson.h"
#include "assets/EffectFile.h"
#include "rendering/ParticleLibrary.h"
#include "assets/EnvironmentImage.h"
#include "assets/GeneratedModel.h"
#include "assets/GltfLoader.h"
#include "assets/LightmapUv.h"
#include "core/JobSystem.h"
#include "core/Log.h"
#include "core/Profiler.h"
#include "core/Time.h"

namespace engine {
namespace {

std::size_t model_bytes(const ModelData& m) {
    std::size_t n = m.vertices.size() * sizeof(MeshVertex) + m.skin_vertices.size() * sizeof(SkinVertex) +
                    m.indices.size() * sizeof(std::uint32_t) + m.uv2.size() * sizeof(glm::vec2) +
                    m.morph_vertices.size() * sizeof(MorphVertex) + m.morph_deltas.size() * sizeof(MorphDelta);
    for (const TextureData& t : m.textures) n += t.byte_size();
    return n;
}

// Runs on a worker thread. Touches only `task`.
void run_load(AssetKind kind, AssetLoadTask& task) {
    task.start_ns = Clock::now_ns();
    if (kind == AssetKind::Model && task.generated) {
        ENGINE_PROFILE_SCOPE("Finish generated model");
        std::function<void(std::uint32_t, const std::function<void(std::uint32_t)>&)> parallel_for;
        if (JobSystem* js = task.jobs; js != nullptr && js->running()) {
            parallel_for = [js](std::uint32_t count, const std::function<void(std::uint32_t)>& body) {
                js->parallel_for(count, body, JobPriority::Background);
            };
        }
        task.ok = finish_generated_model(*task.generated, true, parallel_for, task.error);
        if (task.ok) task.model = std::move(task.generated);
        task.generated.reset();
        task.steps_done.store(1, std::memory_order_relaxed);
    } else if (kind == AssetKind::Model) {
        ENGINE_PROFILE_SCOPE("Load model");
        GltfLoadOptions options;
        options.transcode_target = task.transcode_target;
        options.steps_total = &task.steps_total;
        options.steps_done = &task.steps_done;
        options.cancel = &task.cancel;
        // Lightmap UVs of a bake (Phase 10b; assets/LightmapUv.h), when the game has them.
        if (!task.game_folder.empty()) options.uv2_file = lightmap::uv2_file_path(task.game_folder, task.key);
        // Virtual geometry (README "Virtual geometry"), cached next to the bakes.
        options.virtual_geometry = task.virtual_geometry;
        if (!task.game_folder.empty()) options.virtual_geometry_cache = virtual_geometry_file_path(task.game_folder, task.key);
        if (JobSystem* js = task.jobs; js != nullptr && js->running()) {
            options.parallel_for = [js](std::uint32_t count, const std::function<void(std::uint32_t)>& body) {
                js->parallel_for(count, body, JobPriority::Background);
            };
        }
        auto data = std::make_shared<ModelData>();
        task.ok = load_gltf_model(task.absolute, options, *data, task.error);
        if (task.ok) task.model = std::move(data);
    } else if (kind == AssetKind::AnimationGraph) {
        ENGINE_PROFILE_SCOPE("Load animation graph");
        anim::GraphParseResult r = anim::load_animation_graph(task.game_folder, task.key);
        for (const std::string& w : r.warnings) task.warning += (task.warning.empty() ? "" : "\n") + w;
        for (const std::string& e : r.errors) {
            std::string& target = r.ok() ? task.soft_errors : task.error;
            target += (target.empty() ? "" : "\n") + e;
        }
        task.steps_done.store(1, std::memory_order_relaxed);
        task.ok = r.ok();
        task.animation_graph = std::move(r.graph);
    } else if (kind == AssetKind::Effect) {
        ENGINE_PROFILE_SCOPE("Load effect");
        fx::EffectParseResult r = fx::load_effect(task.game_folder, task.key);
        for (const std::string& w : r.warnings) task.warning += (task.warning.empty() ? "" : "\n") + w;
        for (const std::string& e : r.errors) {
            (r.ok() ? task.soft_errors : task.error) += ((r.ok() ? task.soft_errors : task.error).empty() ? "" : "\n") + e;
        }
        task.steps_done.store(1, std::memory_order_relaxed);
        task.ok = r.ok();
        if (r.ok()) task.effect = std::make_shared<const fx::EffectDesc>(std::move(*r.effect));
    } else {
        ENGINE_PROFILE_SCOPE("Load environment");
        auto data = std::make_shared<EnvironmentData>();
        prepare_environment(task.absolute, task.rotation_degrees, *data, task.warning);
        task.steps_done.store(1, std::memory_order_relaxed);
        task.ok = true;
        task.environment = std::move(data);
    }
    task.end_ns = Clock::now_ns();
    task.done.store(true, std::memory_order_release);
}

}  // namespace

float AssetLoadTask::progress() const {
    const std::uint32_t total = std::max<std::uint32_t>(steps_total.load(std::memory_order_relaxed), 1);
    const std::uint32_t d = steps_done.load(std::memory_order_relaxed);
    return std::min(1.0f, static_cast<float>(d) / static_cast<float>(total));
}

namespace {
// Versions of generated models: unique in the process, so the renderer's (path, version)
// identity never matches an earlier generated model of the same name.
std::atomic<std::uint64_t> g_generated_version{0};
}  // namespace

std::string normalize_game_path(std::string_view relative) {
    return std::filesystem::path(relative).lexically_normal().generic_string();
}

bool resolve_game_path(const std::filesystem::path& game_folder, std::string_view relative,
                       std::filesystem::path& out, std::string& error, bool must_exist) {
    if (relative.empty()) {
        error = "empty path";
        return false;
    }
    const std::filesystem::path rel(relative);
    if (rel.is_absolute() || rel.has_root_name() || relative.front() == '/' || relative.front() == '\\') {
        error = std::format("\"{}\" is an absolute path; paths must be relative to the game folder", relative);
        return false;
    }
    const std::filesystem::path normal = rel.lexically_normal();
    if (!normal.empty() && *normal.begin() == "..") {
        error = std::format("\"{}\" leaves the game folder; paths must stay inside it", relative);
        return false;
    }
    out = (game_folder / normal).lexically_normal();
    if (must_exist) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(out, ec)) {
            error = std::format("file not found: \"{}\" (relative to the game folder {})", relative,
                                game_folder.string());
            return false;
        }
    }
    return true;
}

AssetManager::~AssetManager() {
    // Workers own their tasks; ask them to stop early. Nothing waits here.
    for (AssetSlot& s : slots_) {
        if (s.task) s.task->cancel.store(true, std::memory_order_relaxed);
    }
}

// A free slot is a default AssetSlot: kind Model with no path (every model has one).
static bool is_free(const AssetSlot& s) { return s.kind == AssetKind::Model && s.path.empty() && !s.task; }

std::uint32_t AssetManager::find_slot(AssetKind kind, std::string_view key, float rotation) const {
    for (std::uint32_t i = 0; i < slots_.size(); ++i) {
        const AssetSlot& s = slots_[i];
        if (is_free(s) || s.kind != kind || s.path != key) continue;
        if (kind == AssetKind::Environment && s.rotation_degrees != rotation) continue;
        return i;
    }
    return ~0u;
}

std::uint32_t AssetManager::new_slot() {
    for (std::uint32_t i = 0; i < slots_.size(); ++i) {
        if (is_free(slots_[i])) return i;
    }
    slots_.emplace_back();
    return static_cast<std::uint32_t>(slots_.size() - 1);
}

void AssetManager::start_load(std::uint32_t index) {
    AssetSlot& s = slots_[index];
    if (s.generated) return;  // no file to load again (add_generated_model started its only task)
    if (s.task) {
        s.reload_after_task = true;
        return;
    }
    auto task = std::make_shared<AssetLoadTask>();
    task->absolute = s.absolute;
    task->game_folder = game_folder_;
    task->key = s.path;
    task->rotation_degrees = s.rotation_degrees;
    task->transcode_target = transcode_target_;
    task->virtual_geometry = virtual_geometry_;
    task->jobs = jobs_;
    s.task = task;
    const AssetKind kind = s.kind;
    if (jobs_ != nullptr) {
        jobs_->submit([task, kind] { run_load(kind, *task); }, JobPriority::Background);
    } else {
        run_load(kind, *task);  // no job system (tests, tools): inline, finished right away
        finish_load(index);
    }
}

void AssetManager::finish_load(std::uint32_t index) {
    AssetSlot& s = slots_[index];
    std::shared_ptr<AssetLoadTask> task = std::move(s.task);
    s.task.reset();
    const double ms = ns_to_ms(task->end_ns - task->start_ns);
    s.last_load_ms = ms;
    if (!task->warning.empty()) ENGINE_LOG_WARN("{}", task->warning);
    if (!task->soft_errors.empty()) ENGINE_LOG_ERROR("{}", task->soft_errors);
    const bool cancelled = !task->ok && !s.generated && task->cancel.load(std::memory_order_relaxed);
    if (s.references == 0) {
        // Nobody wants it any more (cancelled or not): free the slot.
        retire_cpu_data(s);
        retire(std::move(task->model), std::move(task->environment));
        free_slot(s);
        return;
    }
    if (cancelled) {
        start_load(index);  // released and acquired again while loading
        return;
    }
    if (task->ok) {
        s.version = s.generated ? g_generated_version.fetch_add(1, std::memory_order_relaxed) + 1 : s.version + 1;
        s.failed = false;
        s.error.clear();
        if (s.kind == AssetKind::Model) {
            if (s.generated) {
                std::size_t triangles = 0;
                for (const ModelPrimitive& p : task->model->primitives) triangles += p.index_count / 3;
                ENGINE_LOG_INFO("Model {} finished in {:.1f} ms on the job system: {} meshes, {} triangles ({:.1f} MB)",
                                s.path, ms, task->model->meshes.size(), triangles,
                                static_cast<double>(model_bytes(*task->model)) / (1024.0 * 1024.0));
            } else {
                ENGINE_LOG_INFO("Asset {} loaded in {:.1f} ms on the job system ({:.1f} MB decoded){}", s.path, ms,
                                static_cast<double>(model_bytes(*task->model)) / (1024.0 * 1024.0),
                                s.version > 1 ? std::format(", version {}", s.version) : std::string());
            }
            retire(std::move(s.model), nullptr);  // a previous version not uploaded yet
            s.model = std::move(task->model);
            s.animation = s.model->animation;
        } else if (s.kind == AssetKind::Effect) {
            ENGINE_LOG_INFO("Effect {} loaded in {:.1f} ms{}", s.path, ms,
                            s.version > 1 ? std::format(", version {}", s.version) : std::string());
            s.effect = std::move(task->effect);
        } else if (s.kind == AssetKind::AnimationGraph) {
            ENGINE_LOG_INFO("Animation state machine {} loaded in {:.1f} ms{}", s.path, ms,
                            s.version > 1 ? std::format(", version {}", s.version) : std::string());
            s.animation_graph = std::move(task->animation_graph);
        } else {
            ENGINE_LOG_INFO("Environment {} (rotation {}) prepared in {:.1f} ms on the job system",
                            s.path.empty() ? "built-in sky" : s.path, s.rotation_degrees, ms);
            retire(nullptr, std::move(s.environment));
            s.environment = std::move(task->environment);
        }
    } else {
        s.failed = true;
        s.error = task->error;
        ENGINE_LOG_ERROR("Asset {} failed to load: {}{}", s.path, task->error,
                         s.version > 0 ? "; the previous version stays" : "; its instances are not drawn");
    }
    if (s.reload_after_task) {
        s.reload_after_task = false;
        start_load(index);
    }
}

ModelHandle AssetManager::acquire_model(std::string_view relative, std::string& error) {
    const std::string key = normalize_game_path(relative);
    if (const std::uint32_t i = find_slot(AssetKind::Model, key, 0.0f); i != ~0u) {
        ++slots_[i].references;
        return ModelHandle{i};
    }
    std::filesystem::path absolute;
    if (!resolve_game_path(game_folder_, relative, absolute, error)) return {};
    const auto ext = absolute.extension().string();
    if (ext != ".gltf" && ext != ".glb") {
        error = std::format("\"{}\" is not a glTF file (.gltf or .glb)", relative);
        return {};
    }
    const std::uint32_t i = new_slot();
    AssetSlot& s = slots_[i];
    s = AssetSlot{};
    s.kind = AssetKind::Model;
    s.path = key;
    s.absolute = absolute;
    s.references = 1;
    start_load(i);
    return ModelHandle{i};
}

std::string AssetManager::generated_model_key(std::string_view name) { return "generated:" + std::string(name); }

ModelHandle AssetManager::add_generated_model(std::string_view name, ModelData&& data, std::string& error) {
    if (name.empty()) {
        error = "a generated model needs a name";
        return {};
    }
    const std::string key = generated_model_key(name);
    if (find_slot(AssetKind::Model, key, 0.0f) != ~0u) {
        error = std::format("a model \"{}\" is already registered (share it: find_generated_model + add_reference)", key);
        return {};
    }
    ModelHandle texture_model;
    if (data.texture_model.valid()) {
        const AssetSlot* src = model(data.texture_model);
        // A generated texture model shares its own source's textures: point at the owner.
        if (src != nullptr && src->generated) src = model(src->texture_model);
        if (src == nullptr || src->version == 0 || src->failed) {
            error = std::format("generated model \"{}\": its texture model is not a loaded model", name);
            return {};
        }
        texture_model = ModelHandle{static_cast<std::uint32_t>(src - slots_.data())};
        data.texture_model = texture_model;
        data.texture_model_path = src->absolute;
        data.texture_model_version = src->version;
    } else {
        data.texture_model_path.clear();
        data.texture_model_version = 0;
    }
    const std::uint32_t i = new_slot();
    if (texture_model.valid()) ++slots_[texture_model.index].references;
    AssetSlot& s = slots_[i];
    s = AssetSlot{};
    s.kind = AssetKind::Model;
    s.path = key;
    s.absolute = key;  // the renderer's identity (with the version); no file
    s.references = 1;
    s.generated = true;
    s.texture_model = texture_model;
    auto task = std::make_shared<AssetLoadTask>();
    task->key = key;
    task->jobs = jobs_;
    task->generated = std::make_shared<ModelData>(std::move(data));
    s.task = task;
    if (jobs_ != nullptr) {
        jobs_->submit([task] { run_load(AssetKind::Model, *task); }, JobPriority::Background);
    } else {
        run_load(AssetKind::Model, *task);
        finish_load(i);
    }
    return ModelHandle{i};
}

ModelHandle AssetManager::find_generated_model(std::string_view name) const {
    const std::uint32_t i = find_slot(AssetKind::Model, generated_model_key(name), 0.0f);
    return i == ~0u ? ModelHandle{} : ModelHandle{i};
}

std::size_t AssetManager::generated_model_count() const {
    std::size_t n = 0;
    for (const AssetSlot& s : slots_) n += s.generated && s.references > 0 ? 1 : 0;
    return n;
}

void AssetManager::free_slot(AssetSlot& s) {
    const ModelHandle texture_model = s.generated ? s.texture_model : ModelHandle{};
    s = AssetSlot{};
    release_model(texture_model);  // its slot is freed by a later collect_unused()
}

void AssetManager::add_reference(ModelHandle h) {
    if (const AssetSlot* s = model(h)) const_cast<AssetSlot*>(s)->references++;
}

void AssetManager::release_model(ModelHandle h) {
    if (h.valid() && h.index < slots_.size() && slots_[h.index].references > 0) --slots_[h.index].references;
}

ModelHandle AssetManager::find_model(std::string_view relative) const {
    const std::uint32_t i = find_slot(AssetKind::Model, normalize_game_path(relative), 0.0f);
    return i == ~0u ? ModelHandle{} : ModelHandle{i};
}

const AssetSlot* AssetManager::model(ModelHandle h) const {
    if (!h.valid() || h.index >= slots_.size()) return nullptr;
    const AssetSlot& s = slots_[h.index];
    if (s.kind != AssetKind::Model || s.path.empty()) return nullptr;
    return &s;
}

EnvironmentHandle AssetManager::acquire_environment(std::string_view relative, float rotation_degrees,
                                                    std::string& error) {
    const std::string key = relative.empty() ? std::string() : normalize_game_path(relative);
    if (const std::uint32_t i = find_slot(AssetKind::Environment, key, rotation_degrees); i != ~0u) {
        ++slots_[i].references;
        return EnvironmentHandle{i};
    }
    std::filesystem::path absolute;
    if (!key.empty() && !resolve_game_path(game_folder_, key, absolute, error)) return {};
    const std::uint32_t i = new_slot();
    AssetSlot& s = slots_[i];
    s = AssetSlot{};
    s.kind = AssetKind::Environment;
    s.path = key;
    s.absolute = absolute;
    s.rotation_degrees = rotation_degrees;
    s.references = 1;
    start_load(i);
    return EnvironmentHandle{i};
}

void AssetManager::release_environment(EnvironmentHandle h) {
    if (h.valid() && h.index < slots_.size() && slots_[h.index].references > 0) --slots_[h.index].references;
}

const AssetSlot* AssetManager::environment(EnvironmentHandle h) const {
    if (!h.valid() || h.index >= slots_.size()) return nullptr;
    const AssetSlot& s = slots_[h.index];
    return s.kind == AssetKind::Environment ? &s : nullptr;
}

EffectHandle AssetManager::acquire_effect(std::string_view reference, std::string& error) {
    const bool builtin = fx::is_builtin_reference(reference);
    const std::string key = builtin ? std::string(reference) : normalize_game_path(reference);
    if (const std::uint32_t i = find_slot(AssetKind::Effect, key, 0.0f); i != ~0u) {
        ++slots_[i].references;
        return EffectHandle{i};
    }
    std::filesystem::path absolute;
    if (builtin) {
        const std::string_view name = reference.substr(fx::kBuiltinPrefix.size());
        if (!fx::builtin_effect(name)) {
            std::string list;
            for (std::string_view n : fx::builtin_effect_names()) list += (list.empty() ? "" : ", ") + std::string(n);
            error = std::format("there is no built-in effect \"{}\"; the built-in effects are: {}", name, list);
            return {};
        }
    } else {
        if (!resolve_game_path(game_folder_, reference, absolute, error)) return {};
        if (absolute.extension() != ".json") {
            error = std::format("\"{}\" is not an effect file (.json)", reference);
            return {};
        }
    }
    const std::uint32_t i = new_slot();
    AssetSlot& s = slots_[i];
    s = AssetSlot{};
    s.kind = AssetKind::Effect;
    s.path = key;
    s.absolute = absolute;
    s.references = 1;
    start_load(i);
    return EffectHandle{i};
}

void AssetManager::add_reference(EffectHandle h) {
    if (h.valid() && h.index < slots_.size()) ++slots_[h.index].references;
}

void AssetManager::release_effect(EffectHandle h) {
    if (h.valid() && h.index < slots_.size() && slots_[h.index].references > 0) --slots_[h.index].references;
}

EffectHandle AssetManager::find_effect(std::string_view reference) const {
    const std::string key = fx::is_builtin_reference(reference) ? std::string(reference) : normalize_game_path(reference);
    const std::uint32_t i = find_slot(AssetKind::Effect, key, 0.0f);
    return i == ~0u ? EffectHandle{} : EffectHandle{i};
}

const AssetSlot* AssetManager::effect(EffectHandle h) const {
    if (!h.valid() || h.index >= slots_.size()) return nullptr;
    const AssetSlot& s = slots_[h.index];
    return s.kind == AssetKind::Effect && !s.path.empty() ? &s : nullptr;
}

std::size_t AssetManager::reload_effects() {
    std::size_t n = 0;
    for (std::uint32_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].kind == AssetKind::Effect && !slots_[i].path.empty() && slots_[i].references > 0 &&
            !fx::is_builtin_reference(slots_[i].path)) {
            start_load(i);
            ++n;
        }
    }
    return n;
}

AnimationGraphHandle AssetManager::acquire_animation_graph(std::string_view relative, std::string& error) {
    const std::string key = normalize_game_path(relative);
    if (const std::uint32_t i = find_slot(AssetKind::AnimationGraph, key, 0.0f); i != ~0u) {
        ++slots_[i].references;
        return AnimationGraphHandle{i};
    }
    std::filesystem::path absolute;
    if (!resolve_game_path(game_folder_, relative, absolute, error)) return {};
    if (absolute.extension() != ".json") {
        error = std::format("\"{}\" is not an animation state machine file (.json)", relative);
        return {};
    }
    const std::uint32_t i = new_slot();
    AssetSlot& s = slots_[i];
    s = AssetSlot{};
    s.kind = AssetKind::AnimationGraph;
    s.path = key;
    s.absolute = absolute;
    s.references = 1;
    start_load(i);
    return AnimationGraphHandle{i};
}

void AssetManager::add_reference(AnimationGraphHandle h) {
    if (animation_graph(h) != nullptr) ++slots_[h.index].references;
}

void AssetManager::release_animation_graph(AnimationGraphHandle h) {
    if (h.valid() && h.index < slots_.size() && slots_[h.index].references > 0) --slots_[h.index].references;
}

AnimationGraphHandle AssetManager::find_animation_graph(std::string_view relative) const {
    const std::uint32_t i = find_slot(AssetKind::AnimationGraph, normalize_game_path(relative), 0.0f);
    return i == ~0u ? AnimationGraphHandle{} : AnimationGraphHandle{i};
}

const AssetSlot* AssetManager::animation_graph(AnimationGraphHandle h) const {
    if (!h.valid() || h.index >= slots_.size()) return nullptr;
    const AssetSlot& s = slots_[h.index];
    return s.kind == AssetKind::AnimationGraph && !s.path.empty() ? &s : nullptr;
}

std::size_t AssetManager::reload_animation_graphs() {
    std::size_t n = 0;
    for (std::uint32_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].kind == AssetKind::AnimationGraph && !slots_[i].path.empty() && slots_[i].references > 0) {
            start_load(i);
            ++n;
        }
    }
    return n;
}

std::size_t AssetManager::update() {
    std::size_t finished = 0;
    for (std::uint32_t i = 0; i < slots_.size(); ++i) {
        const AssetSlot& s = slots_[i];
        if (s.task && s.task->done.load(std::memory_order_acquire)) {
            finish_load(i);
            ++finished;
        }
    }
    return finished;
}

bool AssetManager::reload(std::string_view relative) {
    const std::string key = normalize_game_path(relative);
    bool any = false;
    for (std::uint32_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].path == key && !key.empty() && slots_[i].references > 0 && !slots_[i].generated) {
            start_load(i);
            any = true;
        }
    }
    return any;
}

void AssetManager::find_in_folder(std::string_view folder, std::vector<std::string>& out) const {
    for (const AssetSlot& s : slots_) {
        if (s.path.empty() || s.references == 0 || s.generated) continue;
        const std::string parent = std::filesystem::path(s.path).parent_path().generic_string();
        if (parent == folder) out.push_back(s.path);
    }
}

std::size_t AssetManager::loads_in_flight() const {
    std::size_t n = 0;
    for (const AssetSlot& s : slots_) n += s.task ? 1 : 0;
    return n;
}

void AssetManager::wait_all() {
    while (loads_in_flight() > 0) {
        if (update() == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

float AssetManager::progress(std::span<const ModelHandle> models, std::span<const EnvironmentHandle> environments,
                             std::span<const EffectHandle> effects, std::span<const AnimationGraphHandle> graphs) const {
    float sum = 0.0f;
    std::size_t count = 0;
    auto add = [&](std::uint32_t index) {
        if (index >= slots_.size()) return;
        const AssetSlot& s = slots_[index];
        ++count;
        sum += s.settled() ? 1.0f : s.task->progress();
    };
    for (ModelHandle h : models) add(h.index);
    for (EnvironmentHandle h : environments) add(h.index);
    for (EffectHandle h : effects) add(h.index);
    for (AnimationGraphHandle h : graphs) add(h.index);
    return count == 0 ? 1.0f : sum / static_cast<float>(count);
}

bool AssetManager::settled(std::span<const ModelHandle> models, std::span<const EnvironmentHandle> environments,
                           std::span<const EffectHandle> effects, std::span<const AnimationGraphHandle> graphs) const {
    for (ModelHandle h : models) {
        if (h.index < slots_.size() && !slots_[h.index].settled()) return false;
    }
    for (EnvironmentHandle h : environments) {
        if (h.index < slots_.size() && !slots_[h.index].settled()) return false;
    }
    for (EffectHandle h : effects) {
        if (h.index < slots_.size() && !slots_[h.index].settled()) return false;
    }
    for (AnimationGraphHandle h : graphs) {
        if (h.index < slots_.size() && !slots_[h.index].settled()) return false;
    }
    return true;
}

void AssetManager::release_cpu_data(std::uint32_t slot_index) {
    if (slot_index >= slots_.size()) return;
    retire_cpu_data(slots_[slot_index]);
}

void AssetManager::mark_uploaded(std::uint32_t slot_index, std::uint64_t version) {
    if (slot_index >= slots_.size() || version == 0) return;
    AssetSlot& s = slots_[slot_index];
    if (s.version == version && version > s.uploaded_version) s.uploaded_version = version;
}

bool AssetManager::model_uploaded(ModelHandle h) const {
    const AssetSlot* s = model(h);
    return s != nullptr && s->version > 0 && s->task == nullptr && s->uploaded_version == s->version;
}

void AssetManager::retire_cpu_data(AssetSlot& s) {
    retire(std::move(s.model), std::move(s.environment));
    s.model.reset();
    s.environment.reset();
}

void AssetManager::retire(std::shared_ptr<const ModelData> model, std::shared_ptr<const EnvironmentData> environment) {
    if (!model && !environment) return;
    // Freeing hundreds of MB of decoded textures is slow (measured: 735 ms for the
    // collector's 212 MB in a Debug build), so the last reference drops on a worker, not on
    // the main thread between frames.
    if (jobs_ != nullptr && jobs_->running()) {
        jobs_->submit([m = std::move(model), e = std::move(environment)]() mutable {
            ENGINE_PROFILE_SCOPE("Free decoded asset data");
            m.reset();
            e.reset();
        }, JobPriority::Background);
    }
    // No job system: the shared_ptrs drop here.
}

std::size_t AssetManager::live_model_count() const {
    std::size_t n = 0;
    for (const AssetSlot& s : slots_) n += s.kind == AssetKind::Model && s.references > 0 ? 1 : 0;
    return n;
}

std::size_t AssetManager::live_count() const {
    std::size_t n = 0;
    for (const AssetSlot& s : slots_) n += s.references > 0 ? 1 : 0;
    return n;
}

std::size_t AssetManager::cpu_bytes() const {
    std::size_t n = 0;
    for (const AssetSlot& s : slots_) {
        if (s.model) n += model_bytes(*s.model);
        if (s.environment) n += s.environment->image.pixels.size() * sizeof(float);
    }
    return n;
}

void AssetManager::collect_unused() {
    // Freeing a generated model releases its texture model, which may then be unused too.
    bool again = true;
    while (again) {
        again = false;
        for (AssetSlot& s : slots_) {
            if (s.references > 0 || is_free(s)) continue;
            if (s.task) {
                s.task->cancel.store(true, std::memory_order_relaxed);  // slot freed when it stops (update)
            } else {
                again = again || (s.generated && s.texture_model.valid());
                retire_cpu_data(s);
                free_slot(s);
            }
        }
    }
}

}  // namespace engine
