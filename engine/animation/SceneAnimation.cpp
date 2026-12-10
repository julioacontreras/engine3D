#include "animation/SceneAnimation.h"

#include <format>
#include <string>

#include "animation/AnimationData.h"
#include "assets/AssetManager.h"
#include "core/JobSystem.h"
#include "core/Log.h"
#include "core/Profiler.h"
#include "scene/Scene.h"

namespace engine {
namespace {

std::string clip_names(const anim::AnimationSet& set) {
    std::string s;
    for (const anim::AnimationClip& c : set.clips) s += (s.empty() ? "\"" : ", \"") + c.name + "\"";
    return s.empty() ? "none" : s;
}

}  // namespace

void SceneAnimation::bind(Scene& scene, const AssetManager& assets, entt::entity e, Animator& a) {
    const auto report = [&](const std::string& message) {
        if (a.reported) return;
        a.reported = true;
        ENGINE_LOG_ERROR("Entity \"{}\": animator: {}", scene.id_of(e), message);
    };
    const MeshRenderer* m = scene.registry().try_get<MeshRenderer>(e);
    const AssetSlot* slot = m != nullptr ? assets.model(m->handle) : nullptr;
    if (m == nullptr) {
        report("the entity has no mesh_renderer; an animator animates the entity's model");
        a.instance.unbind();
        return;
    }
    if (slot == nullptr) {
        a.instance.unbind();  // no model (reported when the scene's assets were resolved)
        return;
    }
    a.bound_model = m->handle.index;
    a.bound_model_version = slot->version;
    if (slot->version == 0) {
        a.instance.unbind();  // the model failed to load (reported by the asset manager)
        return;
    }
    if (!slot->animation) {
        report(std::format("the model \"{}\" has no skin, so it cannot be animated (only skeletal animation is "
                           "supported)",
                           m->model));
        a.instance.unbind();
        return;
    }

    std::shared_ptr<const anim::AnimationGraph> graph = a.inline_graph;
    a.bound_graph_version = 0;
    if (!a.state_machine.empty()) {
        const AssetSlot* g = assets.animation_graph(a.graph_handle);
        graph = g != nullptr ? g->animation_graph : nullptr;
        a.bound_graph_version = g != nullptr ? g->version : 0;
        if (!graph) {
            report(std::format("the state machine \"{}\" did not load (see the errors above); playing {} instead",
                               a.state_machine, a.clip.empty() ? "the first clip" : std::format("\"{}\"", a.clip)));
        }
    }

    std::vector<std::string> messages;
    if (!a.started) {
        // Root motion and IK as the scene file says (scripts may change them later; a rebind
        // keeps what they set).
        std::string unused;
        a.instance.set_root_motion(a.root_motion.enabled, a.root_motion.bone, a.root_motion.options, unused);
        a.ik_rig.set_desc(a.ik);
    }
    a.instance.bind(slot->animation, graph, messages);
    if (!a.ik_rig.desc().empty()) a.ik_rig.bind(*slot->animation, messages);
    for (const std::string& msg : messages) ENGINE_LOG_ERROR("Entity \"{}\": animator: {}", scene.id_of(e), msg);

    if (a.started) return;  // a rebind (hot reload) keeps what plays
    a.started = true;
    a.instance.set_speed(a.speed);
    const anim::AnimationSet& set = *slot->animation;
    if (graph) {
        for (const Animator::StartParameter& sp : a.parameters) {
            const std::int32_t p = graph->find_parameter(sp.name);
            if (p < 0) {
                ENGINE_LOG_ERROR("Entity \"{}\": animator.parameters: the state machine has no parameter \"{}\"; ignored",
                                 scene.id_of(e), sp.name);
                continue;
            }
            a.instance.set_parameter(static_cast<std::uint32_t>(p), sp.value);
        }
        if (a.play_on_start) a.instance.start_state_machine();
        return;
    }
    if (!a.play_on_start || set.clips.empty()) return;
    std::int32_t clip = 0;
    if (!a.clip.empty()) {
        clip = set.find_clip(a.clip);
        if (clip < 0) {
            ENGINE_LOG_ERROR("Entity \"{}\": animator.clip: the model \"{}\" has no clip \"{}\" (its clips: {}); "
                             "playing \"{}\"",
                             scene.id_of(e), m->model, a.clip, clip_names(set), set.clips[0].name);
            clip = 0;
        }
    }
    a.instance.play(static_cast<std::uint32_t>(clip), 0.0f, 1.0f, a.loop, true);
}

void SceneAnimation::start(Scene& scene, const AssetManager& assets) {
    active_.clear();
    with_events_.clear();
    for (auto [e, a] : scene.registry().view<Animator>().each()) bind(scene, assets, e, a);
    // Capacity for the animators of the scene, so the first frames do not grow the lists.
    const std::size_t n = scene.registry().view<Animator>().size();
    active_.reserve(n + 16);
    with_events_.reserve(n + 16);
    root_motions_.reserve(n + 16);
}

void SceneAnimation::add_entity(Scene& scene, const AssetManager& assets, entt::entity e) {
    if (Animator* a = scene.registry().try_get<Animator>(e)) bind(scene, assets, e, *a);
}

void SceneAnimation::update(Scene& scene, const AssetManager& assets, float dt, JobSystem* jobs) {
    ENGINE_PROFILE_SCOPE("Animation");
    auto& reg = scene.registry();
    active_.clear();
    with_events_.clear();
    root_motions_.clear();
    for (auto [e, a] : reg.view<Animator>().each()) {
        // Hot reload of the model or the state machine file: bind again (keeps the state).
        const MeshRenderer* m = reg.try_get<MeshRenderer>(e);
        const AssetSlot* slot = m != nullptr ? assets.model(m->handle) : nullptr;
        bool rebind = slot != nullptr && (m->handle.index != a.bound_model || slot->version != a.bound_model_version);
        if (!a.state_machine.empty()) {
            const AssetSlot* g = assets.animation_graph(a.graph_handle);
            rebind = rebind || (g != nullptr && g->version != a.bound_graph_version);
        }
        if (rebind) {
            a.reported = false;
            bind(scene, assets, e, a);
        }
        if (a.instance.bound()) active_.push_back({e, &a});
    }

    const auto count = static_cast<std::uint32_t>(active_.size());
    if (jobs != nullptr && jobs->running() && count >= kParallelThreshold) {
        jobs->parallel_for(count, [this, dt](std::uint32_t i) { active_[i].animator->instance.update(dt); },
                           JobPriority::High);
    } else {
        for (const Active& x : active_) x.animator->instance.update(dt);
    }
    {
        ENGINE_PROFILE_SCOPE("Animation IK");
        for (const Active& x : active_) {
            Animator& a = *x.animator;
            if (a.ik_rig.active()) {
                const glm::mat4 world = current_world(scene, x.entity);
                if (ground_) {
                    const entt::entity e = x.entity;
                    // Captures two words: fits std::function's inline storage (no allocation).
                    const anim::GroundQuery query = [this, e](const glm::vec3& origin, float max_distance, glm::vec3& hit,
                                                              glm::vec3& normal) {
                        return ground_(e, origin, max_distance, hit, normal);
                    };
                    a.ik_rig.apply(a.instance, world, &query, dt);
                } else {
                    a.ik_rig.apply(a.instance, world, nullptr, dt);
                }
            }
            // Every frame while on, standing still too (a character then stops walking).
            if (a.instance.root_motion_enabled()) root_motions_.push_back({x.entity, a.instance.root_delta()});
        }
    }
    for (const Active& x : active_) {
        if (!x.animator->instance.events().empty()) with_events_.push_back(x.entity);
    }
    update_attachments(scene);
}

void SceneAnimation::update_attachments(Scene& scene) {
    auto& reg = scene.registry();
    for (auto [e, att, t, h] : reg.view<BoneAttachment, Transform, const Hierarchy>().each()) {
        const auto report = [&](const std::string& message) {
            if (att.reported) return;
            att.reported = true;
            ENGINE_LOG_ERROR("Entity \"{}\": parent_bone \"{}\": {}; the entity follows its parent instead",
                             scene.id_of(e), att.bone, message);
        };
        const Animator* a = h.parent != entt::null ? reg.try_get<Animator>(h.parent) : nullptr;
        if (a == nullptr) {
            report(h.parent == entt::null ? "the entity has no parent" : "the parent has no animator");
            att.joint = -1;
            att.offset = glm::mat4(1.0f);
            t.set_bone_attached(true);
            continue;
        }
        if (!a->instance.bound()) {
            att.joint = -1;
            att.offset = glm::mat4(1.0f);
            t.set_bone_attached(true);
            continue;
        }
        if (att.bound_model != a->bound_model || att.bound_model_version != a->bound_model_version || att.joint < 0) {
            const bool changed = att.bound_model != a->bound_model || att.bound_model_version != a->bound_model_version;
            att.bound_model = a->bound_model;
            att.bound_model_version = a->bound_model_version;
            att.joint = a->instance.set()->skeleton.find(att.bone);
            if (att.joint < 0 && (changed || !att.reported)) {
                std::string names;
                std::size_t shown = 0;
                for (const std::string& n : a->instance.set()->skeleton.names) {
                    if (n.empty()) continue;
                    if (shown++ == 24) {
                        names += ", ...";
                        break;
                    }
                    names += (names.empty() ? "\"" : ", \"") + n + "\"";
                }
                if (changed) att.reported = false;
                report(std::format("the parent's skeleton has no bone with that name (bones: {})", names));
            }
        }
        const std::span<const glm::mat4> model = a->instance.model_matrices();
        att.offset = att.joint >= 0 && static_cast<std::size_t>(att.joint) < model.size()
                         ? model[static_cast<std::size_t>(att.joint)]
                         : glm::mat4(1.0f);
        t.set_bone_attached(true);  // marks the transform dirty: the bone moves every frame
    }
}

glm::mat4 SceneAnimation::current_world(const Scene& scene, entt::entity e) {
    // This frame's local transforms (scripts may have moved the entity since the last transform
    // update); bone-attached entities keep last frame's world matrix.
    const auto& reg = scene.registry();
    glm::mat4 m(1.0f);
    for (entt::entity x = e; x != entt::null; x = scene.parent(x)) {
        const Transform* t = reg.try_get<Transform>(x);
        if (t == nullptr) break;
        if (t->bone_attached()) return t->world() * m;
        m = t->local_matrix() * m;
    }
    return m;
}

void SceneAnimation::append_skin(const Animator* animator, anim::SkinningFrame& out) {
    anim::SkinRange& r = out.meshes.emplace_back();
    if (animator == nullptr || !animator->instance.bound()) return;
    const std::span<const glm::mat4> current = animator->instance.palette();
    const std::span<const glm::mat4> previous = animator->instance.previous_palette();
    if (current.empty() || previous.size() != current.size()) return;
    r.offset = static_cast<std::uint32_t>(out.matrices.size());
    r.count = static_cast<std::uint32_t>(current.size());
    out.matrices.insert(out.matrices.end(), current.begin(), current.end());
    out.previous_matrices.insert(out.previous_matrices.end(), previous.begin(), previous.end());
    r.has_bounds = animator->instance.bounds(r.bounds_min, r.bounds_max);
    const std::span<const float> weights = animator->instance.morph_weights();
    const std::span<const float> previous_weights = animator->instance.previous_morph_weights();
    if (!weights.empty() && previous_weights.size() == weights.size()) {
        r.morph_offset = static_cast<std::uint32_t>(out.morph_weights.size());
        r.morph_count = static_cast<std::uint32_t>(weights.size());
        out.morph_weights.insert(out.morph_weights.end(), weights.begin(), weights.end());
        out.previous_morph_weights.insert(out.previous_morph_weights.end(), previous_weights.begin(),
                                          previous_weights.end());
    }
}

}  // namespace engine
