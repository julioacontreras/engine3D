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
// Callback: on_animation_event(self, event, clip): event "loop" (the current clip wrapped) or
// "end" (a non-looping clip reached its end), after on_update in the frame it happened.

#include <cmath>
#include <format>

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
        throw sol::error(std::format("entity:{}(): entity \"{}\" has no animation data (its model has no skin, or did "
                                     "not load; see the log)",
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
}

}  // namespace engine::bindings
