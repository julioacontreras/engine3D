#include "animation/AnimationInstance.h"

#include <algorithm>
#include <cmath>
#include <format>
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

    // 4. Pose.
    evaluate_pose();
}

void AnimationInstance::evaluate_pose() {
    const Skeleton& sk = set_->skeleton;
    const std::span<const JointPose> rest(sk.rest);
    const auto clip_time = [&](std::uint32_t c, float phase) { return phase * set_->clips[c].duration; };

    if (playback_count_ == 0) {
        std::copy(rest.begin(), rest.end(), local_.begin());
    } else if (playback_count_ == 1 && playbacks_[0].clip_b == kNoClip) {
        const Playback& p = playbacks_[0];
        std::copy(rest.begin(), rest.end(), local_.begin());
        if (p.clip_a != kNoClip) sample_clip(set_->clips[p.clip_a], clip_time(p.clip_a, p.phase), local_);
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
                if (clips[k] != kNoClip) sample_clip(set_->clips[clips[k]], clip_time(clips[k], p.phase), scratch_);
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
    evaluated_ = true;
    has_bounds_ = skinned_bounds(*set_, palette_, bounds_min_, bounds_max_);
}

}  // namespace engine::anim
