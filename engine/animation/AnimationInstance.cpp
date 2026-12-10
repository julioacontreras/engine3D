#include "animation/AnimationInstance.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <utility>

#include "animation/Pose.h"

namespace engine::anim {

namespace {

std::string clip_list(const AnimationSet& set) {
    std::string s;
    for (const AnimationClip& c : set.clips) s += (s.empty() ? "\"" : ", \"") + c.name + "\"";
    return s.empty() ? "none" : s;
}

}  // namespace

void AnimationInstance::bind(std::shared_ptr<const AnimationSet> set, std::shared_ptr<const AnimationGraph> graph,
                             std::vector<std::string>& messages) {
    // What plays now, by name, so that a rebind (hot reload) carries on where it was.
    std::vector<std::pair<std::string, float>> old_parameters;
    if (graph_) {
        for (std::size_t i = 0; i < parameters_.size() && i < graph_->parameters.size(); ++i) {
            old_parameters.emplace_back(graph_->parameters[i].name, parameters_[i]);
        }
    }
    std::string old_state, old_clip;
    Playback old_current;
    bool had_current = false;
    if (set_ && playback_count_ > 0) {
        old_current = playbacks_[playback_count_ - 1];
        had_current = true;
        if (old_current.state >= 0 && graph_ && static_cast<std::size_t>(old_current.state) < graph_->states.size()) {
            old_state = graph_->states[static_cast<std::size_t>(old_current.state)].name;
        } else if (old_current.clip < set_->clips.size()) {
            old_clip = set_->clips[old_current.clip].name;
        }
    }

    unbind();
    if (!set) return;
    set_ = std::move(set);
    graph_ = std::move(graph);

    const Skeleton& sk = set_->skeleton;
    local_ = sk.rest;
    scratch_ = sk.rest;
    model_.assign(sk.size(), glm::mat4(1.0f));
    palette_.assign(set_->palette_size(), glm::mat4(1.0f));
    previous_palette_.assign(set_->palette_size(), glm::mat4(1.0f));

    morph_weights_.assign(set_->morph_weight_count, 0.0f);
    default_morph_weights(set_->morph_groups, morph_weights_);
    previous_morph_weights_ = morph_weights_;
    morph_scratch_ = morph_weights_;
    morph_accum_ = morph_weights_;
    morph_overrides_.assign(set_->morph_weight_count, std::numeric_limits<float>::quiet_NaN());
    has_morph_overrides_ = false;

    if (graph_) {
        for (const GraphState& s : graph_->states) {
            state_first_motion_.push_back(static_cast<std::uint32_t>(motion_clips_.size()));
            for (const GraphMotion& m : s.motions) {
                const std::int32_t c = set_->find_clip(m.clip);
                if (c < 0) {
                    messages.push_back(std::format("state \"{}\": the model has no clip \"{}\" (its clips: {}); that "
                                                   "clip plays the rest pose",
                                                   s.name, m.clip, clip_list(*set_)));
                }
                motion_clips_.push_back(c < 0 ? kNoClip : static_cast<std::uint32_t>(c));
            }
        }
        parameters_.resize(graph_->parameters.size());
        for (std::size_t i = 0; i < parameters_.size(); ++i) {
            const GraphParameter& p = graph_->parameters[i];
            parameters_[i] = p.type == ParameterType::Trigger ? 0.0f : p.default_value;
            for (const auto& [name, value] : old_parameters) {
                if (name == p.name) parameters_[i] = value;
            }
        }
    }

    resolve_root_motion(messages);

    if (had_current) {
        const std::int32_t state = graph_ && !old_state.empty() ? graph_->find_state(old_state) : -1;
        const std::int32_t clip = !old_clip.empty() ? set_->find_clip(old_clip) : -1;
        if (state >= 0) {
            set_state(static_cast<std::uint32_t>(state), 0.0f, true);
        } else if (clip >= 0) {
            play(static_cast<std::uint32_t>(clip), 0.0f, old_current.speed, old_current.loop, true);
        }
        if (playback_count_ > 0) {
            playbacks_[0].phase = old_current.phase;
            playbacks_[0].loops = old_current.loops;
            playbacks_[0].ended = old_current.ended;
        }
    }
}

void AnimationInstance::unbind() {
    set_.reset();
    graph_.reset();
    state_first_motion_.clear();
    motion_clips_.clear();
    parameters_.clear();
    playback_count_ = 0;
    fade_elapsed_ = fade_duration_ = 0.0f;
    local_.clear();
    scratch_.clear();
    model_.clear();
    palette_.clear();
    previous_palette_.clear();
    has_bounds_ = false;
    evaluated_ = false;
    event_count_ = 0;
    root_joints_.clear();
    root_setups_.clear();
    state_root_slots_.clear();
    root_slot_ = -1;
    root_enabled_ = false;
    root_delta_ = {};
    morph_weights_.clear();
    previous_morph_weights_.clear();
    morph_scratch_.clear();
    morph_accum_.clear();
    morph_overrides_.clear();
    has_morph_overrides_ = false;
}

// ---- Root motion ------------------------------------------------------------------------------

namespace {

// The topmost joint (parents come first) that a clip translates.
std::int32_t default_root_joint(const AnimationSet& set) {
    std::int32_t best = -1;
    for (const AnimationClip& c : set.clips) {
        for (const AnimationChannel& ch : c.channels) {
            if (ch.path != ChannelPath::Translation) continue;
            if (best < 0 || static_cast<std::int32_t>(ch.joint) < best) best = static_cast<std::int32_t>(ch.joint);
        }
    }
    return best;
}

}  // namespace

std::int32_t AnimationInstance::add_root_joint(std::uint32_t joint) {
    for (std::size_t i = 0; i < root_joints_.size(); ++i) {
        if (root_joints_[i] == joint) return static_cast<std::int32_t>(i);
    }
    root_joints_.push_back(joint);
    return static_cast<std::int32_t>(root_joints_.size() - 1);
}

void AnimationInstance::resolve_root_motion(std::vector<std::string>& messages) {
    root_joints_.clear();
    root_setups_.clear();
    root_slot_ = -1;
    root_enabled_ = false;
    root_delta_ = {};
    if (!set_) return;
    const std::size_t states = graph_ ? graph_->states.size() : 0;
    state_root_slots_.assign(states, -1);
    bool states_want = false;
    for (std::size_t i = 0; i < states; ++i) states_want = states_want || graph_->states[i].root_motion == 1;
    if (root_wanted_ || states_want) {
        std::int32_t j = -1;
        if (root_bone_request_.empty()) {
            j = default_root_joint(*set_);
            if (j < 0) messages.push_back("root_motion: no clip of the model moves a bone; root motion is off");
        } else {
            j = set_->skeleton.find(root_bone_request_);
            if (j < 0) {
                messages.push_back(
                    std::format("root_motion: the skeleton has no bone \"{}\"; root motion is off", root_bone_request_));
            }
        }
        if (j >= 0) root_slot_ = add_root_joint(static_cast<std::uint32_t>(j));
    }
    for (std::size_t i = 0; i < states; ++i) {
        const GraphState& st = graph_->states[i];
        if (st.root_motion == 0) {
            state_root_slots_[i] = -2;
        } else if (st.root_motion == 1 && !st.root_bone.empty()) {
            const std::int32_t j = set_->skeleton.find(st.root_bone);
            if (j < 0) {
                messages.push_back(std::format("state \"{}\": root_motion: the skeleton has no bone \"{}\"; no root "
                                               "motion in that state",
                                               st.name, st.root_bone));
                state_root_slots_[i] = -2;
            } else {
                state_root_slots_[i] = add_root_joint(static_cast<std::uint32_t>(j));
            }
        } else if (st.root_motion == 1) {
            state_root_slots_[i] = root_slot_ >= 0 ? root_slot_ : -2;
        }
    }
    prepare_root_setups();
    bool any = root_slot_ >= 0;
    for (std::int32_t s : state_root_slots_) any = any || s >= 0;
    root_enabled_ = (root_wanted_ || states_want) && any;
}

void AnimationInstance::prepare_root_setups() {
    const std::size_t clips = set_->clips.size();
    root_setups_.resize(root_joints_.size() * clips);
    for (std::size_t s = 0; s < root_joints_.size(); ++s) {
        for (std::size_t c = 0; c < clips; ++c) {
            root_setups_[s * clips + c] = make_root_motion_setup(set_->skeleton, set_->clips[c], root_joints_[s]);
        }
    }
}

bool AnimationInstance::set_root_motion(bool enabled, std::string_view bone, const RootMotionOptions& options,
                                        std::string& message) {
    root_wanted_ = enabled;
    root_bone_request_ = std::string(bone);
    root_options_ = options;
    if (!set_) return true;  // resolved at bind
    std::vector<std::string> messages;
    resolve_root_motion(messages);
    for (const std::string& m : messages) message += (message.empty() ? "" : "; ") + m;
    return messages.empty();
}

std::string_view AnimationInstance::root_bone() const {
    if (!set_ || root_slot_ < 0) return {};
    return set_->skeleton.names[root_joints_[static_cast<std::size_t>(root_slot_)]];
}

std::int32_t AnimationInstance::root_slot_of(const Playback& p) const {
    if (!root_enabled_) return -1;
    if (p.state >= 0 && static_cast<std::size_t>(p.state) < state_root_slots_.size()) {
        const std::int32_t s = state_root_slots_[static_cast<std::size_t>(p.state)];
        if (s == -2) return -1;
        if (s >= 0) return s;
    }
    return root_slot_;
}

void AnimationInstance::extract_root_motion() {
    root_delta_ = {};
    if (!root_enabled_ || set_->clips.empty()) return;
    const std::size_t clips = set_->clips.size();
    float total = 0.0f;
    RootMotionDelta sum;
    for (std::uint32_t i = 0; i < playback_count_; ++i) {
        Playback& p = playbacks_[i];
        if (!(p.weight > 0.0f)) continue;
        total += p.weight;
        p.root_slot = root_slot_of(p);
        if (!p.advanced || p.root_slot < 0) continue;
        const auto delta_of = [&](std::uint32_t c) {
            if (c >= clips) return RootMotionDelta{};
            const float d = set_->clips[c].duration;
            const RootMotionSetup& setup = root_setups_[static_cast<std::size_t>(p.root_slot) * clips + c];
            return root_motion_between(set_->clips[c], set_->skeleton, setup, p.previous_phase * d, p.phase * d, p.wraps,
                                       root_options_);
        };
        RootMotionDelta d = delta_of(p.clip_a);
        if (p.clip_b != kNoClip && p.blend_b > 0.0f) d = mix(d, delta_of(p.clip_b), p.blend_b);
        sum.translation += d.translation * p.weight;
        sum.yaw += d.yaw * p.weight;
    }
    if (total > 1e-6f) {
        root_delta_.translation = sum.translation / total;
        root_delta_.yaw = sum.yaw / total;
    }
}

void AnimationInstance::sample_into(const Playback& p, std::uint32_t clip, std::span<JointPose> pose) const {
    const AnimationClip& c = set_->clips[clip];
    sample_clip(c, p.phase * c.duration, pose);
    if (p.root_slot >= 0) {
        const RootMotionSetup& setup = root_setups_[static_cast<std::size_t>(p.root_slot) * set_->clips.size() + clip];
        if (setup.joint < pose.size()) remove_root_motion(pose[setup.joint], setup, root_options_);
    }
}

// ---- Morph weights ----------------------------------------------------------------------------

void AnimationInstance::set_morph_weight(std::uint32_t index, float value) {
    if (index >= morph_overrides_.size()) return;
    morph_overrides_[index] = value;
    has_morph_overrides_ = false;
    for (float v : morph_overrides_) has_morph_overrides_ = has_morph_overrides_ || !std::isnan(v);
}

void AnimationInstance::clear_morph_weights() {
    std::fill(morph_overrides_.begin(), morph_overrides_.end(), std::numeric_limits<float>::quiet_NaN());
    has_morph_overrides_ = false;
}

void AnimationInstance::evaluate_morph_weights() {
    if (morph_weights_.empty()) return;
    std::swap(morph_weights_, previous_morph_weights_);
    const std::span<const MorphGroup> groups(set_->morph_groups);
    default_morph_weights(groups, morph_weights_);
    if (playback_count_ == 1 && playbacks_[0].clip_b == kNoClip) {
        const Playback& p = playbacks_[0];
        if (p.clip_a != kNoClip) {
            const AnimationClip& c = set_->clips[p.clip_a];
            sample_clip_weights(c, groups, p.phase * c.duration, morph_weights_);
        }
    } else if (playback_count_ > 0) {
        std::fill(morph_accum_.begin(), morph_accum_.end(), 0.0f);
        float total = 0.0f;
        for (std::uint32_t i = 0; i < playback_count_; ++i) {
            const Playback& p = playbacks_[i];
            const std::uint32_t clips[2] = {p.clip_a, p.clip_b};
            const float weights[2] = {1.0f - p.blend_b, p.blend_b};
            for (int k = 0; k < 2; ++k) {
                const float w = p.weight * weights[k];
                if (!(w > 0.0f) || (k == 1 && clips[1] == kNoClip)) continue;
                default_morph_weights(groups, morph_scratch_);
                if (clips[k] != kNoClip) {
                    const AnimationClip& c = set_->clips[clips[k]];
                    sample_clip_weights(c, groups, p.phase * c.duration, morph_scratch_);
                }
                for (std::size_t j = 0; j < morph_accum_.size(); ++j) morph_accum_[j] += morph_scratch_[j] * w;
                total += w;
            }
        }
        if (total > 1e-6f) {
            for (std::size_t j = 0; j < morph_weights_.size(); ++j) morph_weights_[j] = morph_accum_[j] / total;
        }
    }
    if (has_morph_overrides_) {
        for (std::size_t j = 0; j < morph_weights_.size(); ++j) {
            if (!std::isnan(morph_overrides_[j])) morph_weights_[j] = morph_overrides_[j];
        }
    }
    if (!evaluated_) previous_morph_weights_ = morph_weights_;  // same size: no allocation
}

void AnimationInstance::refresh_model() {
    if (!set_) return;
    local_to_model(set_->skeleton, local_, model_);
}

void AnimationInstance::refresh_skinning() {
    if (!set_ || !evaluated_) return;
    skinning_matrices(*set_, model_, palette_);
    has_bounds_ = skinned_bounds(*set_, palette_, bounds_min_, bounds_max_);
}

void AnimationInstance::push_playback(const Playback& p, float fade_seconds) {
    if (!(fade_seconds > 0.0f) || playback_count_ == 0) {
        playbacks_[0] = p;
        playbacks_[0].weight = 1.0f;
        playbacks_[0].fade_from = 1.0f;
        playback_count_ = 1;
        fade_elapsed_ = fade_duration_ = 0.0f;
        return;
    }
    for (std::uint32_t i = 0; i < playback_count_; ++i) playbacks_[i].fade_from = playbacks_[i].weight;
    if (playback_count_ == kMaxPlaybacks) {
        // Full: drop the faintest motion that is fading out.
        std::uint32_t faintest = 0;
        for (std::uint32_t i = 1; i < playback_count_; ++i) {
            if (playbacks_[i].weight < playbacks_[faintest].weight) faintest = i;
        }
        for (std::uint32_t i = faintest; i + 1 < playback_count_; ++i) playbacks_[i] = playbacks_[i + 1];
        --playback_count_;
    }
    Playback& n = playbacks_[playback_count_++];
    n = p;
    n.weight = 0.0f;
    n.fade_from = 0.0f;
    fade_elapsed_ = 0.0f;
    fade_duration_ = fade_seconds;
}

void AnimationInstance::play(std::uint32_t clip, float fade_seconds, float speed, bool loop, bool restart) {
    if (!set_ || clip >= set_->clips.size()) return;
    if (!restart && playback_count_ > 0) {
        Playback& cur = playbacks_[playback_count_ - 1];
        if (cur.state < 0 && cur.clip == clip) {
            cur.speed = speed;
            if (loop && !cur.loop) cur.ended = false;
            cur.loop = loop;
            return;
        }
    }
    Playback p;
    p.state = -1;
    p.clip = clip;
    p.speed = speed;
    p.loop = loop;
    resolve(p);
    push_playback(p, fade_seconds);
}

void AnimationInstance::set_state(std::uint32_t state, float fade_seconds, bool restart) {
    if (!set_ || !graph_ || state >= graph_->states.size()) return;
    if (!restart && current_state() == static_cast<std::int32_t>(state)) return;
    const GraphState& s = graph_->states[state];
    Playback p;
    p.state = static_cast<std::int32_t>(state);
    p.speed = s.speed;
    p.loop = s.loop;
    resolve(p);
    push_playback(p, fade_seconds);
}

void AnimationInstance::start_state_machine() {
    if (graph_) set_state(graph_->start_state, 0.0f, true);
}

void AnimationInstance::stop() {
    playback_count_ = 0;
    fade_elapsed_ = fade_duration_ = 0.0f;
}

void AnimationInstance::set_parameter(std::uint32_t index, float value) {
    if (index >= parameters_.size() || !graph_) return;
    if (graph_->parameters[index].type != ParameterType::Float) value = value != 0.0f ? 1.0f : 0.0f;
    parameters_[index] = value;
}

float AnimationInstance::parameter(std::uint32_t index) const {
    return index < parameters_.size() ? parameters_[index] : 0.0f;
}

std::int32_t AnimationInstance::current_state() const {
    return playback_count_ > 0 ? playbacks_[playback_count_ - 1].state : -1;
}

std::uint32_t AnimationInstance::current_clip() const {
    if (playback_count_ == 0) return kNoClip;
    const Playback& p = playbacks_[playback_count_ - 1];
    return p.clip_b != kNoClip && p.blend_b > 0.5f ? p.clip_b : p.clip_a;
}

float AnimationInstance::current_time() const {
    const std::uint32_t c = current_clip();
    if (c == kNoClip || !set_) return 0.0f;
    return playbacks_[playback_count_ - 1].phase * set_->clips[c].duration;
}

float AnimationInstance::normalized_time() const {
    return playback_count_ > 0 ? playbacks_[playback_count_ - 1].phase : 0.0f;
}

void AnimationInstance::resolve(Playback& p) const {
    p.clip_a = p.clip_b = kNoClip;
    p.blend_b = 0.0f;
    if (p.state < 0) {
        p.clip_a = p.clip;
        return;
    }
    const auto s = static_cast<std::size_t>(p.state);
    const GraphState& state = graph_->states[s];
    const std::uint32_t first = state_first_motion_[s];
    const auto count = static_cast<std::uint32_t>(state.motions.size());
    if (count == 0) return;
    if (count == 1 || state.blend_parameter < 0) {
        p.clip_a = motion_clips_[first];
        return;
    }
    const float x = parameters_[static_cast<std::size_t>(state.blend_parameter)];
    if (!(x > state.motions.front().at)) {  // also NaN
        p.clip_a = motion_clips_[first];
        return;
    }
    if (x >= state.motions.back().at) {
        p.clip_a = motion_clips_[first + count - 1];
        return;
    }
    for (std::uint32_t i = 0; i + 1 < count; ++i) {
        const float a = state.motions[i].at, b = state.motions[i + 1].at;
        if (x >= a && x < b) {
            p.clip_a = motion_clips_[first + i];
            p.clip_b = motion_clips_[first + i + 1];
            p.blend_b = b > a ? (x - a) / (b - a) : 0.0f;
            return;
        }
    }
    p.clip_a = motion_clips_[first + count - 1];
}

float AnimationInstance::duration_of(const Playback& p) const {
    const auto dur = [&](std::uint32_t c) { return c < set_->clips.size() ? set_->clips[c].duration : 0.0f; };
    const float a = dur(p.clip_a);
    return p.clip_b != kNoClip ? a + (dur(p.clip_b) - a) * p.blend_b : a;
}

bool AnimationInstance::conditions_hold(const GraphTransition& t) const {
    for (const GraphCondition& c : t.conditions) {
        const float v = c.parameter < parameters_.size() ? parameters_[c.parameter] : 0.0f;
        bool ok = false;
        switch (c.op) {
            case CompareOp::Greater: ok = v > c.value; break;
            case CompareOp::Less: ok = v < c.value; break;
            case CompareOp::GreaterEqual: ok = v >= c.value; break;
            case CompareOp::LessEqual: ok = v <= c.value; break;
            case CompareOp::Equal: ok = v == c.value; break;
            case CompareOp::NotEqual: ok = v != c.value; break;
            case CompareOp::IsTrue: ok = v != 0.0f; break;
            case CompareOp::IsFalse: ok = v == 0.0f; break;
        }
        if (!ok) return false;
    }
    return true;
}

void AnimationInstance::run_state_machine() {
    if (!graph_ || playback_count_ == 0) return;
    const Playback& cur = playbacks_[playback_count_ - 1];
    if (cur.state < 0) return;  // a clip played directly: the state machine waits
    const float normalized = static_cast<float>(cur.loops) + cur.phase;
    for (const GraphTransition& t : graph_->transitions) {
        if (t.from == GraphTransition::kAnyState) {
            if (static_cast<std::int32_t>(t.to) == cur.state) continue;
        } else if (t.from != cur.state) {
            continue;
        }
        if (t.exit_time >= 0.0f && normalized < t.exit_time) continue;
        if (!conditions_hold(t)) continue;
        for (const GraphCondition& c : t.conditions) {
            if (c.parameter < parameters_.size() && graph_->parameters[c.parameter].type == ParameterType::Trigger) {
                parameters_[c.parameter] = 0.0f;
            }
        }
        set_state(t.to, t.duration, true);
        return;  // one transition per update
    }
}

void AnimationInstance::record(AnimationEventType type, std::uint32_t clip) {
    if (event_count_ < kMaxEventsPerUpdate) events_[event_count_++] = AnimationEvent{type, clip};
}

void AnimationInstance::update(float dt) {
    if (!set_) return;
    const float sdt = std::isfinite(dt) ? std::max(dt, 0.0f) * speed_ : 0.0f;

    // 1. Time.
    for (std::uint32_t i = 0; i < playback_count_; ++i) {
        Playback& p = playbacks_[i];
        resolve(p);
        const bool current = i + 1 == playback_count_;
        p.previous_phase = p.phase;
        p.wraps = 0;
        p.advanced = true;
        const float step = sdt * p.speed;
        if (step > 0.0f) {
            const float duration = duration_of(p);
            p.phase += duration > 1e-6f ? step / duration : 1.0f;
        }
        if (p.phase >= 1.0f) {
            if (p.loop) {
                const float wraps = std::floor(p.phase);
                p.phase -= wraps;
                p.loops += static_cast<std::uint32_t>(wraps);
                p.wraps = static_cast<std::uint32_t>(wraps);
                if (current) record(AnimationEventType::Loop, current_clip());
            } else {
                p.phase = 1.0f;
                if (!p.ended) {
                    p.ended = true;
                    if (current) record(AnimationEventType::End, current_clip());
                }
            }
        }
    }

    // 2. Cross-fade.
    if (playback_count_ > 1) {
        fade_elapsed_ += sdt;
        const float f = fade_duration_ > 0.0f ? std::min(1.0f, fade_elapsed_ / fade_duration_) : 1.0f;
        if (f >= 1.0f) {
            playbacks_[0] = playbacks_[playback_count_ - 1];
            playback_count_ = 1;
            playbacks_[0].weight = 1.0f;
        } else {
            for (std::uint32_t i = 0; i + 1 < playback_count_; ++i) playbacks_[i].weight = playbacks_[i].fade_from * (1.0f - f);
            Playback& n = playbacks_[playback_count_ - 1];
            n.weight = n.fade_from + (1.0f - n.fade_from) * f;
        }
    } else if (playback_count_ == 1) {
        playbacks_[0].weight = 1.0f;
    }

    // 3. State machine.
    run_state_machine();

    // 4. Root motion (before the pose: it resolves each motion's root bone).
    for (std::uint32_t i = 0; i < playback_count_; ++i) resolve(playbacks_[i]);
    extract_root_motion();
    for (std::uint32_t i = 0; i < playback_count_; ++i) playbacks_[i].root_slot = root_slot_of(playbacks_[i]);

    // 5. Pose.
    evaluate_pose();
}

void AnimationInstance::evaluate_pose() {
    const Skeleton& sk = set_->skeleton;
    const std::span<const JointPose> rest(sk.rest);

    if (playback_count_ == 0) {
        std::copy(rest.begin(), rest.end(), local_.begin());
    } else if (playback_count_ == 1 && playbacks_[0].clip_b == kNoClip) {
        const Playback& p = playbacks_[0];
        std::copy(rest.begin(), rest.end(), local_.begin());
        if (p.clip_a != kNoClip) sample_into(p, p.clip_a, local_);
    } else {
        float total = 0.0f;
        bool first = true;
        for (std::uint32_t i = 0; i < playback_count_; ++i) {
            Playback& p = playbacks_[i];
            resolve(p);  // a motion started by the state machine this update
            if (!(p.weight > 0.0f)) continue;
            const std::uint32_t clips[2] = {p.clip_a, p.clip_b};
            const float weights[2] = {1.0f - p.blend_b, p.blend_b};
            for (int k = 0; k < 2; ++k) {
                const float w = p.weight * weights[k];
                if (!(w > 0.0f) || (k == 1 && clips[1] == kNoClip)) continue;
                std::copy(rest.begin(), rest.end(), scratch_.begin());
                if (clips[k] != kNoClip) sample_into(p, clips[k], scratch_);
                accumulate_pose(local_, scratch_, w, first);
                first = false;
                total += w;
            }
        }
        finish_pose(local_, total, rest);
    }

    local_to_model(sk, local_, model_);
    std::swap(palette_, previous_palette_);
    skinning_matrices(*set_, model_, palette_);
    if (!evaluated_) previous_palette_ = palette_;  // same size: no allocation
    evaluate_morph_weights();
    evaluated_ = true;
    has_bounds_ = skinned_bounds(*set_, palette_, bounds_min_, bounds_max_);
}

}  // namespace engine::anim
