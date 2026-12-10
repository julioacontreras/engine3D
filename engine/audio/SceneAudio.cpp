#include "audio/SceneAudio.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "core/Log.h"
#include "core/Profiler.h"
#include "scene/Scene.h"

namespace engine::audio {
namespace {

constexpr float kMaxSourceSpeed = 100.0f;  // m/s: faster (a teleport) does not reach the doppler effect

glm::vec3 velocity_from(const glm::vec3& now, const glm::vec3& before, bool has_before, double dt) {
    if (!has_before || dt <= 0.0) return glm::vec3(0.0f);
    glm::vec3 v = (now - before) / static_cast<float>(dt);
    const float speed = glm::length(v);
    if (!std::isfinite(speed)) return glm::vec3(0.0f);
    if (speed > kMaxSourceSpeed) v = glm::vec3(0.0f);
    return v;
}

PlayParams params_of(const AudioSourceDesc& d, const glm::vec3& position) {
    PlayParams p;
    p.volume = d.volume;
    p.pitch = d.pitch;
    p.loop = d.loop;
    p.bus = d.bus;
    p.spatial = d.spatial;
    p.position = position;
    p.attenuation = d.attenuation;
    p.doppler = d.doppler;
    return p;
}

}  // namespace

glm::mat4 world_matrix_of(const Scene& scene, entt::entity e) {
    glm::mat4 world(1.0f);
    for (entt::entity x = e; x != entt::null; x = scene.parent(x)) {
        world = scene.registry().get<const Transform>(x).local_matrix() * world;
    }
    return world;
}

std::vector<ClipHandle> SceneAudio::acquire(Scene& scene, std::string_view file) {
    std::vector<ClipHandle> preload;
    if (engine_ == nullptr) return preload;
    std::string error;
    for (auto [e, s] : scene.registry().view<AudioSource>().each()) {
        if (s.clip.valid()) continue;
        s.clip = engine_->acquire_clip(s.desc.clip, s.desc.stream, error);
        if (!s.clip.valid()) {
            ENGINE_LOG_ERROR("{}: entity \"{}\": audio_source.clip: {}; the entity plays no sound", file, scene.id_of(e),
                             error);
        }
    }
    for (const std::string& path : scene.preload_sounds) {
        const ClipHandle h = engine_->acquire_clip(path, false, error);
        if (h.valid()) {
            preload.push_back(h);
        } else {
            ENGINE_LOG_ERROR("{}: preload_sounds: \"{}\": {}", file, path, error);
        }
    }
    return preload;
}

void SceneAudio::release(Scene& scene, std::vector<ClipHandle>& preload) {
    if (engine_ == nullptr) return;
    for (auto [e, s] : scene.registry().view<AudioSource>().each()) {
        (void)e;
        if (s.voice.valid()) engine_->stop(s.voice);
        engine_->release_clip(s.clip);
        s.clip = {};
        s.voice = {};
    }
    for (ClipHandle h : preload) engine_->release_clip(h);
    preload.clear();
}

void SceneAudio::clips_of(const Scene& scene, const std::vector<ClipHandle>& preload, std::vector<ClipHandle>& out) {
    out = preload;
    for (auto [e, s] : scene.registry().view<const AudioSource>().each()) {
        (void)e;
        if (s.clip.valid()) out.push_back(s.clip);
    }
}

void SceneAudio::start(Scene& scene, std::vector<ClipHandle> preload) {
    held_ = std::move(preload);
    listener_has_last_ = false;
    for (auto [e, s] : scene.registry().view<AudioSource>().each()) {
        (void)e;
        s.start_pending = s.desc.autoplay;
        s.has_last_position = false;
    }
}

void SceneAudio::stop(Scene& scene) {
    if (engine_ == nullptr) return;
    engine_->stop_all();  // the scene's sources and its scripts' one-shots
    release(scene, held_);
}

void SceneAudio::add_entity(Scene& scene, entt::entity e) {
    AudioSource* s = scene.registry().try_get<AudioSource>(e);
    if (s == nullptr || engine_ == nullptr) return;
    if (!s->clip.valid()) {
        std::string error;
        s->clip = engine_->acquire_clip(s->desc.clip, s->desc.stream, error);  // loads now if the scene did not
        if (!s->clip.valid()) {
            ENGINE_LOG_ERROR("scene.spawn: entity \"{}\": audio_source.clip: {}; the entity plays no sound",
                             scene.id_of(e), error);
        }
    }
    s->start_pending = s->desc.autoplay;
    s->has_last_position = false;
}

void SceneAudio::remove_entity(Scene& scene, entt::entity e) {
    AudioSource* s = scene.registry().try_get<AudioSource>(e);
    if (s == nullptr || engine_ == nullptr) return;
    if (s->voice.valid()) engine_->stop(s->voice);
    engine_->release_clip(s->clip);
    s->clip = {};
    s->voice = {};
}

VoiceHandle SceneAudio::start_source(Scene& scene, entt::entity e, const glm::vec3& position) {
    AudioSource& s = scene.registry().get<AudioSource>(e);
    s.start_pending = false;
    if (engine_ == nullptr || !s.clip.valid()) return {};
    if (s.voice.valid()) engine_->stop(s.voice);
    s.voice = engine_->play(s.clip, params_of(s.desc, position));
    s.clip_version = engine_->clip_version(s.clip);
    s.last_position = position;
    s.has_last_position = true;
    return s.voice;
}

void SceneAudio::update(Scene& scene, double dt) {
    if (engine_ == nullptr) return;
    ENGINE_PROFILE_SCOPE("Scene audio");
    auto& reg = scene.registry();

    // The listener: the first active audio_listener in file order, else the active camera.
    entt::entity listener = entt::null;
    std::uint64_t best = ~0ull;
    for (auto [e, l, id] : reg.view<const AudioListener, const EntityId>().each()) {
        if (l.active && id.order < best) {
            best = id.order;
            listener = e;
        }
    }
    if (listener == entt::null) {
        for (auto [e, c, id] : reg.view<const Camera, const EntityId>().each()) {
            if (c.active && id.order < best) {
                best = id.order;
                listener = e;
            }
        }
    }
    if (listener != entt::null) {
        const glm::mat4& w = reg.get<const Transform>(listener).world();
        const glm::vec3 pos(w[3]);
        const glm::vec3 vel = velocity_from(pos, listener_last_, listener_has_last_, dt);
        engine_->set_listener(pos, -glm::vec3(w[2]), glm::vec3(w[1]), vel);
        listener_last_ = pos;
        listener_has_last_ = true;
    }

    for (auto [e, s, t] : reg.view<AudioSource, const Transform>().each()) {
        const glm::vec3 pos = t.world_position();
        if (s.start_pending) {
            start_source(scene, e, pos);
            continue;
        }
        if (s.voice.valid()) {
            if (!engine_->is_playing(s.voice)) {
                s.voice = {};  // it ended (or was stopped)
            } else {
                const std::uint32_t version = engine_->clip_version(s.clip);
                if (s.clip_version == 0) {
                    s.clip_version = version;  // loaded after the sound was started
                } else if (version != s.clip_version && s.desc.loop) {
                    start_source(scene, e, pos);  // hot reload: the loop restarts with the new file
                    continue;
                }
                if (s.desc.spatial) {
                    engine_->set_position(s.voice, pos, velocity_from(pos, s.last_position, s.has_last_position, dt));
                }
            }
        }
        s.last_position = pos;
        s.has_last_position = true;
    }
}

VoiceHandle SceneAudio::play(std::string_view path, bool stream, const PlayParams& params, std::string& error) {
    if (engine_ == nullptr) {
        error = "the audio engine is not running";
        return {};
    }
    ClipHandle clip = engine_->find_clip(path, stream);
    if (!clip.valid()) {
        clip = engine_->acquire_clip(path, stream, error);
        if (!clip.valid()) return {};
        held_.push_back(clip);
    }
    if (engine_->clip_state(clip) == ClipState::Failed) {
        error = engine_->clip_error(clip);
        return {};
    }
    return engine_->play(clip, params);
}

bool SceneAudio::play_source(Scene& scene, entt::entity e) {
    const glm::vec3 pos(world_matrix_of(scene, e)[3]);
    return start_source(scene, e, pos).valid();
}

void SceneAudio::stop_source(Scene& scene, entt::entity e) {
    AudioSource& s = scene.registry().get<AudioSource>(e);
    s.start_pending = false;
    if (engine_ != nullptr && s.voice.valid()) engine_->stop(s.voice);
    s.voice = {};
}

bool SceneAudio::source_playing(const Scene& scene, entt::entity e) const {
    const AudioSource& s = scene.registry().get<const AudioSource>(e);
    return s.start_pending || (engine_ != nullptr && engine_->is_playing(s.voice));
}

void SceneAudio::source_changed(Scene& scene, entt::entity e, const AudioSourceDesc& before) {
    AudioSource& s = scene.registry().get<AudioSource>(e);
    if (engine_ == nullptr) return;
    const AudioSourceDesc& d = s.desc;
    if (d.clip != before.clip || d.stream != before.stream) {
        std::string error;
        const ClipHandle clip = engine_->acquire_clip(d.clip, d.stream, error);
        if (!clip.valid()) {
            ENGINE_LOG_ERROR("entity \"{}\": audio_source.clip: {}; keeping \"{}\"", scene.id_of(e), error, before.clip);
            s.desc.clip = before.clip;
            s.desc.stream = before.stream;
        } else {
            engine_->release_clip(s.clip);
            s.clip = clip;
        }
    }
    const bool restart = d.clip != before.clip || d.stream != before.stream || d.bus != before.bus ||
                         d.spatial != before.spatial || d.loop != before.loop;
    if (!engine_->is_playing(s.voice)) return;
    if (restart) {
        play_source(scene, e);
        return;
    }
    engine_->set_volume(s.voice, d.volume);
    engine_->set_pitch(s.voice, d.pitch);
}

}  // namespace engine::audio
