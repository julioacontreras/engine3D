#pragma once

// The ECS bridge of the audio engine for the running scene (owned by the GameSession):
//
//   acquire()        a scene being loaded: references the clips of its `audio_source`
//                    components and its "preload_sounds" (they load on workers; the scene swap
//                    waits for them like for models)
//   start()          the scene became active: autoplay sources start at the first update
//   update(dt)       once per frame, after the world transforms: the listener (the first active
//                    `audio_listener`, else the active camera), source positions and velocities
//                    (doppler), ended sounds, loops restarted after a hot reload of their clip
//   stop()           the scene ends: every sound stops, its clips are released (clips the next
//                    scene uses stay loaded: it acquired them first)
//   add_entity / remove_entity   scene.spawn and destroyed entities
//
// Scripts (audio.*, e:play_sound(), ...) reach it through ScriptContext::audio. Clips that only
// scripts play load on first use (a few milliseconds late the first time: list them in the scene
// file's "preload_sounds" to have them ready) and stay loaded until the scene ends.
//
// Nothing here allocates per frame; acquiring a clip that is not cached does (loading).

#include <string>
#include <string_view>
#include <vector>

#include <entt/entity/entity.hpp>
#include <glm/glm.hpp>

#include "audio/AudioEngine.h"

namespace engine {
class Scene;
}

namespace engine::audio {

class SceneAudio {
public:
    void set_engine(AudioEngine* engine) { engine_ = engine; }
    AudioEngine* engine() { return engine_; }
    const AudioEngine* engine() const { return engine_; }

    // A scene being loaded: references the clips it uses (written into its AudioSource
    // components; preload_sounds returned). Problems are logged with `file`.
    std::vector<ClipHandle> acquire(Scene& scene, std::string_view file);
    // Releases what acquire() referenced (a pending scene that is dropped, or one that ends).
    void release(Scene& scene, std::vector<ClipHandle>& preload);
    // Every clip a pending scene waits for.
    static void clips_of(const Scene& scene, const std::vector<ClipHandle>& preload, std::vector<ClipHandle>& out);

    void start(Scene& scene, std::vector<ClipHandle> preload);
    void stop(Scene& scene);
    void update(Scene& scene, double dt_seconds);

    void add_entity(Scene& scene, entt::entity e);
    void remove_entity(Scene& scene, entt::entity e);

    // ---- Scripts ------------------------------------------------------------------------
    // Plays `path` once (or looping); loads it if the scene did not. Invalid handle with `error`
    // for a bad path or a clip that failed to load; invalid without an error when the sound was
    // not started (inaudible, no free voice).
    VoiceHandle play(std::string_view path, bool stream, const PlayParams& params, std::string& error);
    // The entity's audio_source: (re)start from the beginning, stop, playing?
    bool play_source(Scene& scene, entt::entity e);
    void stop_source(Scene& scene, entt::entity e);
    bool source_playing(const Scene& scene, entt::entity e) const;
    // Applies a changed AudioSource::desc: volume and pitch now; a new clip, stream, bus, spatial
    // or loop setting restarts a playing sound; attenuation and doppler apply from the next start.
    void source_changed(Scene& scene, entt::entity e, const AudioSourceDesc& before);

private:
    VoiceHandle start_source(Scene& scene, entt::entity e, const glm::vec3& position);

    AudioEngine* engine_ = nullptr;
    std::vector<ClipHandle> held_;  // preload_sounds and clips scripts loaded
    glm::vec3 listener_last_{0.0f};
    bool listener_has_last_ = false;
};

// The world matrix of an entity from its local transforms (valid before the first transform
// update of a scene).
glm::mat4 world_matrix_of(const Scene& scene, entt::entity e);

}  // namespace engine::audio
