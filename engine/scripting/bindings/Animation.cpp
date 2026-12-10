// Skeletal animation (Phase 8; docs/animation.md): entity methods for an entity with an
// `animator` component (scene file). All of them are errors on an entity without one, and the
// ones that play or query need animation data (a model with a skin that loaded).
//
//   e:has_animator() -> bool                    (also e:has_component("animator"))
//   e:play_animation(clip, [opts])              plays a clip; leaves the state machine (if any) until
//                                               e:set_anim_state. opts (all optional): fade = seconds of
//                                               cross-fade (default 0: cut), speed = number >= 0 (default 1),
//                                               loop = bool (default true), restart = bool (default false:
//                                               playing the clip that already plays only changes speed/loop)
//   e:cross_fade(clip, duration, [opts])        e:play_animation(clip, { fade = duration, ... }); opts: speed,
//                                               loop, restart
//   e:stop_animation()                          nothing plays: the rest pose
//   e:set_animation_speed(x) / e:animation_speed()   multiplier on everything the animator plays, x >= 0
//   e:set_anim_param(name, value)               state machine parameter: a number for a float parameter,
//                                               true/false for a bool or a trigger (true sets the trigger)
//   e:anim_param(name) -> number | bool
//   e:anim_trigger(name)                        sets a trigger (the transition that uses it resets it)
//   e:reset_anim_trigger(name)
//   e:set_anim_state(name, [fade])              jumps to a state (cross-fade seconds, default 0)
//   e:anim_state() -> string | nil              current state (nil: no state machine, or a clip played directly)
//   e:anim_clip() -> string | nil               current clip (in a blend: the heavier one)
//   e:anim_time() -> number                     seconds into the current clip
//   e:anim_normalized_time() -> number          0..1 in the current cycle
//   e:anim_duration([clip]) -> number           seconds; the current clip's without an argument
//   e:anim_clips() -> { names }                 the model's clips, in file order
//
// Root motion (docs/animation.md "Root motion"):
//   e:set_root_motion(on, [bone])               switches root motion (bone: the root bone; default: as configured,
//                                               else the topmost bone a clip translates)
//   e:root_motion() -> bool, e:root_motion_bone() -> string | nil
//   e:root_motion_delta() -> vec3               world metres root motion moved the entity (or its character) last frame
//   e:root_motion_turn() -> number              degrees it turned it last frame (about +Y)
// IK (docs/animation.md "IK"; chains are named in the scene file's "ik"):
//   e:set_ik_target(chain, pos, [weight])       the chain's end reaches for world position pos (weight 0..1, default 1)
//   e:clear_ik_target(chain)
//   e:set_foot_ik(on) / e:foot_ik() -> bool     ground chains (feet) on or off
//   e:foot_ik_offset(chain) -> number           metres the foot was raised (+) or lowered (-) last frame
//   e:pelvis_ik_offset() -> number              metres the pelvis was lowered (negative)
//   e:set_look_at(pos, [weight]) / e:clear_look_at()   the look-at bone turns toward world position pos
// Morph targets (blend shapes):
//   e:set_morph_weight(i, value, [group])       overrides target i (1-based) of a morph group (default: the first) until
//                                               cleared; value in [-10, 10]
//   e:clear_morph_weight(i, [group]) / e:clear_morph_weights()   the clips drive them again
//   e:morph_weight(i, [group]) -> number        this frame's weight
//   e:morph_groups() -> { {name =, targets =}, ... }
// Callback: on_animation_event(self, event, clip): event "loop" (the current clip wrapped) or
// "end" (a non-looping clip reached its end), after on_update in the frame it happened.

#include <cmath>
#include <format>
#include <limits>
#include <span>

#include "animation/AnimationData.h"
#include "scripting/bindings/Bindings.h"

namespace engine::bindings {
namespace {

Animator& animator(const LuaEntity& e, const char* method) {
    e.require_alive(method);
    Animator* a = e.scene->registry().try_get<Animator>(e.e);
    if (a == nullptr) {
        throw sol::error(std::format("entity:{}(): entity \"{}\" has no animator component (add \"animator\" to it in "
                                     "the scene file)",
                                     method, e.scene->id_of(e.e)));
    }
    return *a;
}

anim::AnimationInstance& instance(const LuaEntity& e, const char* method) {
    Animator& a = animator(e, method);
    if (!a.instance.bound()) {
        throw sol::error(std::format("entity:{}(): entity \"{}\" has no animation data (its model has no skin, "
                                     "animated node or morph target, or did not load; see the log)",
                                     method, e.scene->id_of(e.e)));
    }
    return a.instance;
}

std::string clip_list(const anim::AnimationSet& set) {
    std::string s;
    for (const anim::AnimationClip& c : set.clips) s += (s.empty() ? "\"" : ", \"") + c.name + "\"";
    return s.empty() ? "none" : s;
}

std::uint32_t clip_index(const anim::AnimationInstance& inst, const std::string& name, const char* method) {
    const std::int32_t c = inst.set()->find_clip(name);
    if (c < 0) {
        throw sol::error(std::format("entity:{}(): the model has no clip \"{}\" (its clips: {})", method, name,
                                     clip_list(*inst.set())));
    }
    return static_cast<std::uint32_t>(c);
}

std::uint32_t parameter_index(const anim::AnimationInstance& inst, const std::string& name, const char* method) {
    const anim::AnimationGraph* g = inst.graph();
    if (g == nullptr) {
        throw sol::error(std::format("entity:{}(\"{}\"): the animator has no state machine (\"state_machine\" in the "
                                     "scene file)",
                                     method, name));
    }
    const std::int32_t p = g->find_parameter(name);
    if (p < 0) {
        std::string names;
        for (const anim::GraphParameter& gp : g->parameters) names += (names.empty() ? "\"" : ", \"") + gp.name + "\"";
        throw sol::error(std::format("entity:{}(): the state machine has no parameter \"{}\" (parameters: {})", method,
                                     name, names.empty() ? "none" : names));
    }
    return static_cast<std::uint32_t>(p);
}

float number_in(double v, const char* what, double min, double max) {
    if (!std::isfinite(v) || v < min || v > max) {
        throw sol::error(std::format("{} must be a number from {} to {}, got {}", what, min, max, v));
    }
    return static_cast<float>(v);
}

struct PlayOptions {
    float fade = 0.0f;
    float speed = 1.0f;
    bool loop = true;
    bool restart = false;
};

PlayOptions read_options(const sol::optional<sol::table>& opts, const char* method, bool allow_fade) {
    PlayOptions o;
    if (!opts) return o;
    for (const auto& [k, v] : *opts) {
        const std::string key = k.get_type() == sol::type::string ? k.as<std::string>() : std::string();
        const std::string what = std::format("entity:{}: opts.{}", method, key);
        const auto want_number = [&](double min, double max) {
            if (v.get_type() != sol::type::number) throw sol::error(what + " must be a number");
            return number_in(v.as<double>(), what.c_str(), min, max);
        };
        const auto want_bool = [&] {
            if (v.get_type() != sol::type::boolean) throw sol::error(what + " must be true or false");
            return v.as<bool>();
        };
        if (key == "fade" && allow_fade) {
            o.fade = want_number(0.0, 60.0);
        } else if (key == "speed") {
            o.speed = want_number(0.0, 100.0);
        } else if (key == "loop") {
            o.loop = want_bool();
        } else if (key == "restart") {
            o.restart = want_bool();
        } else {
            throw sol::error(std::format("entity:{}: unknown option '{}'; expected {}speed, loop or restart", method, key,
                                         allow_fade ? "fade, " : ""));
        }
    }
    return o;
}

}  // namespace

void bind_animation(ScriptHost::Impl& host) {
    sol::table entity = host.lua["entity"];

    entity["has_animator"] = [](const LuaEntity& e) {
        e.require_alive("has_animator");
        return e.scene->registry().all_of<Animator>(e.e);
    };
    entity["play_animation"] = [](const LuaEntity& e, const std::string& clip, sol::optional<sol::table> opts) {
        anim::AnimationInstance& inst = instance(e, "play_animation");
        const std::uint32_t c = clip_index(inst, clip, "play_animation");
        const PlayOptions o = read_options(opts, "play_animation", true);
        inst.play(c, o.fade, o.speed, o.loop, o.restart);
    };
    entity["cross_fade"] = [](const LuaEntity& e, const std::string& clip, double duration, sol::optional<sol::table> opts) {
        anim::AnimationInstance& inst = instance(e, "cross_fade");
        const std::uint32_t c = clip_index(inst, clip, "cross_fade");
        const float fade = number_in(duration, "entity:cross_fade(clip, duration): duration", 0.0, 60.0);
        const PlayOptions o = read_options(opts, "cross_fade", false);
        inst.play(c, fade, o.speed, o.loop, o.restart);
    };
    entity["stop_animation"] = [](const LuaEntity& e) { instance(e, "stop_animation").stop(); };
    entity["set_animation_speed"] = [](const LuaEntity& e, double x) {
        Animator& a = animator(e, "set_animation_speed");
        a.instance.set_speed(number_in(x, "entity:set_animation_speed(x): x", 0.0, 100.0));
    };
    entity["animation_speed"] = [](const LuaEntity& e) { return animator(e, "animation_speed").instance.speed(); };

    entity["set_anim_param"] = [](const LuaEntity& e, const std::string& name, const sol::object& value) {
        anim::AnimationInstance& inst = instance(e, "set_anim_param");
        const std::uint32_t p = parameter_index(inst, name, "set_anim_param");
        const anim::ParameterType type = inst.graph()->parameters[p].type;
        if (type == anim::ParameterType::Float) {
            if (value.get_type() != sol::type::number) {
                throw sol::error(std::format("entity:set_anim_param(\"{}\", value): \"{}\" is a float parameter: value "
                                             "must be a number",
                                             name, name));
            }
            inst.set_parameter(p, number_in(value.as<double>(), "entity:set_anim_param(name, value): value", -1e9, 1e9));
        } else {
            if (value.get_type() != sol::type::boolean) {
                throw sol::error(std::format("entity:set_anim_param(\"{}\", value): \"{}\" is a {} parameter: value must "
                                             "be true or false",
                                             name, name, type == anim::ParameterType::Bool ? "bool" : "trigger"));
            }
            inst.set_parameter(p, value.as<bool>() ? 1.0f : 0.0f);
        }
    };
    entity["anim_param"] = [](sol::this_state ts, const LuaEntity& e, const std::string& name) -> sol::object {
        const anim::AnimationInstance& inst = instance(e, "anim_param");
        const std::uint32_t p = parameter_index(inst, name, "anim_param");
        const float v = inst.parameter(p);
        if (inst.graph()->parameters[p].type == anim::ParameterType::Float) return sol::make_object(ts, v);
        return sol::make_object(ts, v != 0.0f);
    };
    entity["anim_trigger"] = [](const LuaEntity& e, const std::string& name) {
        anim::AnimationInstance& inst = instance(e, "anim_trigger");
        const std::uint32_t p = parameter_index(inst, name, "anim_trigger");
        if (inst.graph()->parameters[p].type != anim::ParameterType::Trigger) {
            throw sol::error(std::format("entity:anim_trigger(\"{}\"): \"{}\" is not a trigger; use set_anim_param", name,
                                         name));
        }
        inst.set_parameter(p, 1.0f);
    };
    entity["reset_anim_trigger"] = [](const LuaEntity& e, const std::string& name) {
        anim::AnimationInstance& inst = instance(e, "reset_anim_trigger");
        const std::uint32_t p = parameter_index(inst, name, "reset_anim_trigger");
        if (inst.graph()->parameters[p].type != anim::ParameterType::Trigger) {
            throw sol::error(std::format("entity:reset_anim_trigger(\"{}\"): \"{}\" is not a trigger", name, name));
        }
        inst.set_parameter(p, 0.0f);
    };
    entity["set_anim_state"] = [](const LuaEntity& e, const std::string& name, sol::optional<double> fade) {
        anim::AnimationInstance& inst = instance(e, "set_anim_state");
        const anim::AnimationGraph* g = inst.graph();
        if (g == nullptr) throw sol::error("entity:set_anim_state(name): the animator has no state machine");
        const std::int32_t s = g->find_state(name);
        if (s < 0) {
            std::string names;
            for (const anim::GraphState& st : g->states) names += (names.empty() ? "\"" : ", \"") + st.name + "\"";
            throw sol::error(std::format("entity:set_anim_state(): the state machine has no state \"{}\" (states: {})",
                                         name, names));
        }
        const float f = fade ? number_in(*fade, "entity:set_anim_state(name, fade): fade", 0.0, 60.0) : 0.0f;
        inst.set_state(static_cast<std::uint32_t>(s), f);
    };
    entity["anim_state"] = [](sol::this_state ts, const LuaEntity& e) -> sol::object {
        const anim::AnimationInstance& inst = instance(e, "anim_state");
        const std::int32_t s = inst.current_state();
        if (s < 0 || inst.graph() == nullptr) return sol::make_object(ts, sol::lua_nil);
        return sol::make_object(ts, inst.graph()->states[static_cast<std::size_t>(s)].name);
    };
    entity["anim_clip"] = [](sol::this_state ts, const LuaEntity& e) -> sol::object {
        const anim::AnimationInstance& inst = instance(e, "anim_clip");
        const std::uint32_t c = inst.current_clip();
        if (c == anim::kNoClip) return sol::make_object(ts, sol::lua_nil);
        return sol::make_object(ts, inst.set()->clips[c].name);
    };
    entity["anim_time"] = [](const LuaEntity& e) { return instance(e, "anim_time").current_time(); };
    entity["anim_normalized_time"] = [](const LuaEntity& e) { return instance(e, "anim_normalized_time").normalized_time(); };
    entity["anim_duration"] = [](const LuaEntity& e, sol::optional<std::string> clip) {
        const anim::AnimationInstance& inst = instance(e, "anim_duration");
        if (clip) return inst.set()->clips[clip_index(inst, *clip, "anim_duration")].duration;
        const std::uint32_t c = inst.current_clip();
        return c == anim::kNoClip ? 0.0f : inst.set()->clips[c].duration;
    };
    entity["anim_clips"] = [](sol::this_state ts, const LuaEntity& e) {
        const anim::AnimationInstance& inst = instance(e, "anim_clips");
        sol::state_view lua(ts);
        sol::table t = lua.create_table(static_cast<int>(inst.set()->clips.size()), 0);
        for (std::size_t i = 0; i < inst.set()->clips.size(); ++i) t[i + 1] = inst.set()->clips[i].name;
        return t;
    };

    // ---- Root motion -------------------------------------------------------------------------
    entity["set_root_motion"] = [](const LuaEntity& e, bool enabled, sol::optional<std::string> bone) {
        Animator& a = animator(e, "set_root_motion");
        if (bone) a.root_motion.bone = *bone;
        a.root_motion.enabled = enabled;
        std::string message;
        if (!a.instance.set_root_motion(enabled, a.root_motion.bone, a.root_motion.options, message) && enabled) {
            throw sol::error(std::format("entity:set_root_motion(): {}", message));
        }
    };
    entity["root_motion"] = [](const LuaEntity& e) { return animator(e, "root_motion").instance.root_motion_enabled(); };
    entity["root_motion_bone"] = [](sol::this_state ts, const LuaEntity& e) -> sol::object {
        const std::string_view bone = animator(e, "root_motion_bone").instance.root_bone();
        if (bone.empty()) return sol::make_object(ts, sol::lua_nil);
        return sol::make_object(ts, std::string(bone));
    };
    // World metres the root motion moved the entity (or its character) last frame, and the turn
    // in degrees.
    entity["root_motion_delta"] = [](const LuaEntity& e) { return animator(e, "root_motion_delta").root_motion_moved; };
    entity["root_motion_turn"] = [](const LuaEntity& e) {
        return static_cast<double>(animator(e, "root_motion_delta").root_motion_turned) * 57.29577951308232;
    };

    // ---- IK ------------------------------------------------------------------------------------
    const auto chain_index = [](Animator& a, const std::string& name, const char* method) {
        const std::int32_t c = a.ik_rig.find_chain(name);
        if (c < 0) {
            std::string names;
            for (std::uint32_t i = 0; i < a.ik_rig.desc().chains.size(); ++i) {
                names += (names.empty() ? "\"" : ", \"") + a.ik_rig.desc().chains[i].name + "\"";
            }
            throw sol::error(std::format("entity:{}(): the animator has no IK chain \"{}\" (chains: {}; \"ik\" in the "
                                         "scene file)",
                                         method, name, names.empty() ? "none" : names));
        }
        return static_cast<std::uint32_t>(c);
    };
    entity["set_ik_target"] = [chain_index](const LuaEntity& e, const std::string& chain, const glm::vec3& target,
                                            sol::optional<double> weight) {
        Animator& a = animator(e, "set_ik_target");
        const std::uint32_t c = chain_index(a, chain, "set_ik_target");
        if (!std::isfinite(target.x) || !std::isfinite(target.y) || !std::isfinite(target.z)) {
            throw sol::error("entity:set_ik_target(): the target must be a finite vec3");
        }
        a.ik_rig.set_target(c, target, weight ? number_in(*weight, "entity:set_ik_target(): weight", 0.0, 1.0) : 1.0f);
    };
    entity["clear_ik_target"] = [chain_index](const LuaEntity& e, const std::string& chain) {
        Animator& a = animator(e, "clear_ik_target");
        a.ik_rig.clear_target(chain_index(a, chain, "clear_ik_target"));
    };
    entity["set_foot_ik"] = [](const LuaEntity& e, bool on) { animator(e, "set_foot_ik").ik_rig.set_feet_enabled(on); };
    entity["foot_ik"] = [](const LuaEntity& e) { return animator(e, "foot_ik").ik_rig.feet_enabled(); };
    entity["foot_ik_offset"] = [chain_index](const LuaEntity& e, const std::string& chain) {
        Animator& a = animator(e, "foot_ik_offset");
        return a.ik_rig.foot_offset(chain_index(a, chain, "foot_ik_offset"));
    };
    entity["pelvis_ik_offset"] = [](const LuaEntity& e) { return animator(e, "pelvis_ik_offset").ik_rig.pelvis_offset(); };
    entity["set_look_at"] = [](const LuaEntity& e, const glm::vec3& target, sol::optional<double> weight) {
        Animator& a = animator(e, "set_look_at");
        if (!a.ik_rig.has_look_at()) {
            throw sol::error("entity:set_look_at(): the animator has no look-at bone (\"ik\": { \"look_at\": { \"bone\": "
                             "... } } in the scene file)");
        }
        a.ik_rig.set_look_target(target, weight ? number_in(*weight, "entity:set_look_at(): weight", 0.0, 1.0) : 1.0f);
    };
    entity["clear_look_at"] = [](const LuaEntity& e) { animator(e, "clear_look_at").ik_rig.clear_look_target(); };

    // ---- Morph targets -------------------------------------------------------------------------
    // Target `index` (1-based) of morph group `group` (name; default: the model's first group).
    const auto morph_slot = [](const anim::AnimationInstance& inst, double index, const sol::optional<std::string>& group,
                               const char* method) {
        const anim::AnimationSet& set = *inst.set();
        if (set.morph_groups.empty()) {
            throw sol::error(std::format("entity:{}(): the model has no morph targets", method));
        }
        std::int32_t g = 0;
        if (group) {
            g = set.find_morph_group(*group);
            if (g < 0) {
                std::string names;
                for (const anim::MorphGroup& mg : set.morph_groups) names += (names.empty() ? "\"" : ", \"") + mg.name + "\"";
                throw sol::error(std::format("entity:{}(): the model has no morph group \"{}\" (groups: {})", method,
                                             *group, names));
            }
        }
        const anim::MorphGroup& mg = set.morph_groups[static_cast<std::size_t>(g)];
        if (!(index >= 1.0) || index > static_cast<double>(mg.target_count) || index != std::floor(index)) {
            throw sol::error(std::format("entity:{}(): morph target {} out of range: \"{}\" has {} targets (1 to {})",
                                         method, index, mg.name, mg.target_count, mg.target_count));
        }
        return mg.first_weight + static_cast<std::uint32_t>(index) - 1;
    };
    entity["set_morph_weight"] = [morph_slot](const LuaEntity& e, double index, double value,
                                              sol::optional<std::string> group) {
        anim::AnimationInstance& inst = instance(e, "set_morph_weight");
        inst.set_morph_weight(morph_slot(inst, index, group, "set_morph_weight"),
                              number_in(value, "entity:set_morph_weight(): value", -10.0, 10.0));
    };
    entity["clear_morph_weight"] = [morph_slot](const LuaEntity& e, double index, sol::optional<std::string> group) {
        anim::AnimationInstance& inst = instance(e, "clear_morph_weight");
        inst.set_morph_weight(morph_slot(inst, index, group, "clear_morph_weight"), std::numeric_limits<float>::quiet_NaN());
    };
    entity["clear_morph_weights"] = [](const LuaEntity& e) { instance(e, "clear_morph_weights").clear_morph_weights(); };
    entity["morph_weight"] = [morph_slot](const LuaEntity& e, double index, sol::optional<std::string> group) {
        const anim::AnimationInstance& inst = instance(e, "morph_weight");
        const std::uint32_t slot = morph_slot(inst, index, group, "morph_weight");
        const std::span<const float> w = inst.morph_weights();
        return slot < w.size() ? w[slot] : 0.0f;
    };
    entity["morph_groups"] = [](sol::this_state ts, const LuaEntity& e) {
        const anim::AnimationInstance& inst = instance(e, "morph_groups");
        sol::state_view lua(ts);
        sol::table t = lua.create_table(static_cast<int>(inst.set()->morph_groups.size()), 0);
        for (std::size_t i = 0; i < inst.set()->morph_groups.size(); ++i) {
            sol::table g = lua.create_table(0, 2);
            g["name"] = inst.set()->morph_groups[i].name;
            g["targets"] = inst.set()->morph_groups[i].target_count;
            t[i + 1] = g;
        }
        return t;
    };
}

}  // namespace engine::bindings
