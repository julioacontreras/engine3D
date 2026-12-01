#include "animation/AnimationGraphJson.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "assets/AssetManager.h"  // resolve_game_path
#include "platform/FileSystem.h"

namespace engine::anim {

std::int32_t AnimationGraph::find_parameter(std::string_view name) const {
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        if (parameters[i].name == name) return static_cast<std::int32_t>(i);
    }
    return -1;
}

std::int32_t AnimationGraph::find_state(std::string_view name) const {
    for (std::size_t i = 0; i < states.size(); ++i) {
        if (states[i].name == name) return static_cast<std::int32_t>(i);
    }
    return -1;
}

namespace {

using json::Diagnostics;
using json::Value;

std::string got(const Value& v) {
    if (v.is_number() || v.is_boolean() || v.is_string()) return v.dump();
    return std::string(json::describe(v));
}

bool read_number(const Value& v, const std::string& path, Diagnostics& diag, float& out, float min, float max) {
    if (!v.is_number() || !std::isfinite(v.get<double>()) || v.get<double>() < min || v.get<double>() > max) {
        diag.error(path, std::format("expected a number in [{}, {}], got {}; using {}", min, max, got(v),
                                     json::tidy(out)));
        return false;
    }
    out = v.get<float>();
    return true;
}

bool read_bool(const Value& v, const std::string& path, Diagnostics& diag, bool& out) {
    if (!v.is_boolean()) {
        diag.error(path, std::format("expected true or false, got {}; using {}", got(v), out));
        return false;
    }
    out = v.get<bool>();
    return true;
}

std::string list_names(const std::vector<std::string>& names) {
    std::string s;
    for (const std::string& n : names) s += (s.empty() ? "\"" : ", \"") + n + "\"";
    return s.empty() ? "(none)" : s;
}

void read_parameters(const Value& v, const std::string& path, Diagnostics& diag, AnimationGraph& g) {
    if (!v.is_object()) {
        diag.error(path, std::format("expected an object such as {{ \"speed\": \"float\", \"jump\": \"trigger\" }}, got "
                                     "{}; no parameters",
                                     got(v)));
        return;
    }
    for (auto it = v.begin(); it != v.end(); ++it) {
        const std::string p = json::join(path, it.key());
        GraphParameter param;
        param.name = it.key();
        if (param.name.empty()) {
            diag.error(p, "a parameter needs a name; skipped");
            continue;
        }
        const Value* type_value = &it.value();
        const Value* default_value = nullptr;
        if (it.value().is_object()) {
            json::warn_unknown_keys(it.value(), p, {"type", "default"}, diag);
            const auto t = it.value().find("type");
            if (t == it.value().end()) {
                diag.error(p, "missing \"type\": \"float\", \"bool\" or \"trigger\"; skipped");
                continue;
            }
            type_value = &*t;
            if (const auto d = it.value().find("default"); d != it.value().end()) default_value = &*d;
        }
        const std::string type = type_value->is_string() ? type_value->get<std::string>() : std::string();
        if (type == "float") {
            param.type = ParameterType::Float;
        } else if (type == "bool") {
            param.type = ParameterType::Bool;
        } else if (type == "trigger") {
            param.type = ParameterType::Trigger;
        } else {
            diag.error(p, std::format("expected the type \"float\", \"bool\" or \"trigger\" (or an object with \"type\" "
                                      "and \"default\"), got {}; skipped",
                                      got(*type_value)));
            continue;
        }
        if (default_value != nullptr) {
            const std::string dp = json::join(p, "default");
            if (param.type == ParameterType::Float) {
                read_number(*default_value, dp, diag, param.default_value, -1e9f, 1e9f);
            } else if (param.type == ParameterType::Bool) {
                bool b = false;
                if (read_bool(*default_value, dp, diag, b)) param.default_value = b ? 1.0f : 0.0f;
            } else {
                diag.error(dp, "a trigger has no default (it is off until a script sets it); ignored");
            }
        }
        if (g.find_parameter(param.name) >= 0) {
            diag.error(p, "a parameter with this name already exists; skipped");
            continue;
        }
        g.parameters.push_back(std::move(param));
    }
}

bool read_clip_name(const Value& v, const std::string& path, Diagnostics& diag, std::string& out) {
    if (!v.is_string() || v.get_ref<const std::string&>().empty()) {
        diag.error(path, std::format("expected a clip name such as \"Walk\", got {}", got(v)));
        return false;
    }
    out = v.get<std::string>();
    return true;
}

bool read_state(const std::string& name, const Value& v, const std::string& path, Diagnostics& diag,
                const AnimationGraph& g, GraphState& s) {
    s.name = name;
    if (!v.is_object()) {
        diag.error(path, std::format("expected a state object such as {{ \"clip\": \"Walk\", \"loop\": true }}, got {}; "
                                     "state skipped",
                                     got(v)));
        return false;
    }
    json::warn_unknown_keys(v, path, {"clip", "blend", "speed", "loop"}, diag);
    const bool has_clip = v.contains("clip"), has_blend = v.contains("blend");
    if (has_clip == has_blend) {
        diag.error(path, "a state needs either \"clip\" (one clip) or \"blend\" (clips blended by a parameter); state "
                         "skipped");
        return false;
    }
    if (const auto it = v.find("speed"); it != v.end()) read_number(*it, json::join(path, "speed"), diag, s.speed, 0.0f, 100.0f);
    if (const auto it = v.find("loop"); it != v.end()) read_bool(*it, json::join(path, "loop"), diag, s.loop);
    if (has_clip) {
        GraphMotion m;
        if (!read_clip_name(v["clip"], json::join(path, "clip"), diag, m.clip)) {
            diag.error(path, "state skipped");
            return false;
        }
        s.motions.push_back(std::move(m));
        return true;
    }
    const std::string bp = json::join(path, "blend");
    const Value& b = v["blend"];
    if (!b.is_object()) {
        diag.error(bp, std::format("expected {{ \"parameter\": \"speed\", \"clips\": [{{ \"clip\": \"Walk\", \"at\": 1 }}, "
                                   "...] }}, got {}; state skipped",
                                   got(b)));
        return false;
    }
    json::warn_unknown_keys(b, bp, {"parameter", "clips"}, diag);
    const auto param = b.find("parameter");
    if (param == b.end() || !param->is_string()) {
        diag.error(bp, "missing \"parameter\": the name of a float parameter that picks the blend; state skipped");
        return false;
    }
    const std::int32_t pi = g.find_parameter(param->get<std::string>());
    if (pi < 0 || g.parameters[static_cast<std::size_t>(pi)].type != ParameterType::Float) {
        std::vector<std::string> floats;
        for (const GraphParameter& gp : g.parameters) {
            if (gp.type == ParameterType::Float) floats.push_back(gp.name);
        }
        diag.error(json::join(bp, "parameter"),
                   std::format("\"{}\" is not a float parameter (float parameters: {}); state skipped",
                               param->get<std::string>(), list_names(floats)));
        return false;
    }
    s.blend_parameter = pi;
    const auto clips = b.find("clips");
    const std::string cp = json::join(bp, "clips");
    if (clips == b.end() || !clips->is_array() || clips->empty()) {
        diag.error(cp, "expected a non-empty array of { \"clip\": name, \"at\": value }; state skipped");
        return false;
    }
    for (std::size_t i = 0; i < clips->size(); ++i) {
        const Value& c = (*clips)[i];
        const std::string ep = json::join(cp, i);
        if (!c.is_object() || !c.contains("clip") || !c.contains("at")) {
            diag.error(ep, std::format("expected {{ \"clip\": \"Walk\", \"at\": 1.5 }}, got {}; entry skipped", got(c)));
            continue;
        }
        json::warn_unknown_keys(c, ep, {"clip", "at"}, diag);
        GraphMotion m;
        if (!read_clip_name(c["clip"], json::join(ep, "clip"), diag, m.clip)) continue;
        if (!read_number(c["at"], json::join(ep, "at"), diag, m.at, -1e9f, 1e9f)) continue;
        if (s.motions.size() == kMaxBlendMotions) {
            diag.error(ep, std::format("at most {} clips per blend; entry skipped", kMaxBlendMotions));
            continue;
        }
        s.motions.push_back(std::move(m));
    }
    if (s.motions.empty()) {
        diag.error(cp, "no valid clip; state skipped");
        return false;
    }
    std::stable_sort(s.motions.begin(), s.motions.end(), [](const GraphMotion& a, const GraphMotion& b2) { return a.at < b2.at; });
    return true;
}

bool read_op(const std::string& op, CompareOp& out) {
    static constexpr std::pair<std::string_view, CompareOp> kOps[] = {
        {">", CompareOp::Greater},       {"<", CompareOp::Less},      {">=", CompareOp::GreaterEqual},
        {"<=", CompareOp::LessEqual},    {"==", CompareOp::Equal},    {"!=", CompareOp::NotEqual}};
    for (const auto& [name, value] : kOps) {
        if (op == name) {
            out = value;
            return true;
        }
    }
    return false;
}

bool read_condition(const Value& v, const std::string& path, Diagnostics& diag, const AnimationGraph& g,
                    GraphCondition& c) {
    const char* kExample = "[\"speed\", \">\", 0.1], [\"grounded\", \"==\", false] or [\"jump\"]";
    if (!v.is_array() || (v.size() != 1 && v.size() != 3) || !v[0].is_string()) {
        diag.error(path, std::format("expected a condition such as {}, got {}", kExample, got(v)));
        return false;
    }
    const std::string name = v[0].get<std::string>();
    const std::int32_t pi = g.find_parameter(name);
    if (pi < 0) {
        std::vector<std::string> names;
        for (const GraphParameter& gp : g.parameters) names.push_back(gp.name);
        diag.error(path, std::format("unknown parameter \"{}\" (parameters: {})", name, list_names(names)));
        return false;
    }
    c.parameter = static_cast<std::uint32_t>(pi);
    const ParameterType type = g.parameters[static_cast<std::size_t>(pi)].type;
    if (v.size() == 1) {
        if (type == ParameterType::Float) {
            diag.error(path, std::format("\"{}\" is a float: compare it, for example [\"{}\", \">\", 0.5]", name, name));
            return false;
        }
        c.op = CompareOp::IsTrue;
        return true;
    }
    const std::string op = v[1].is_string() ? v[1].get<std::string>() : std::string();
    CompareOp parsed{};
    if (!read_op(op, parsed)) {
        diag.error(path, std::format("unknown comparison {}; expected \">\", \"<\", \">=\", \"<=\", \"==\" or \"!=\"", got(v[1])));
        return false;
    }
    if (type == ParameterType::Trigger) {
        diag.error(path, std::format("\"{}\" is a trigger: test it as [\"{}\"]", name, name));
        return false;
    }
    if (type == ParameterType::Bool) {
        if (!v[2].is_boolean() || (parsed != CompareOp::Equal && parsed != CompareOp::NotEqual)) {
            diag.error(path, std::format("\"{}\" is a bool: test it as [\"{}\"], [\"{}\", \"==\", false] or "
                                         "[\"{}\", \"!=\", true]",
                                         name, name, name, name));
            return false;
        }
        const bool want = v[2].get<bool>() == (parsed == CompareOp::Equal);
        c.op = want ? CompareOp::IsTrue : CompareOp::IsFalse;
        return true;
    }
    if (!v[2].is_number() || !std::isfinite(v[2].get<double>())) {
        diag.error(path, std::format("\"{}\" is a float: the value to compare with must be a number, got {}", name, got(v[2])));
        return false;
    }
    c.op = parsed;
    c.value = v[2].get<float>();
    return true;
}

void read_transitions(const Value& v, const std::string& path, Diagnostics& diag, AnimationGraph& g) {
    if (!v.is_array()) {
        diag.error(path, std::format("expected an array of transitions, got {}; no transitions", got(v)));
        return;
    }
    std::vector<std::string> state_names;
    for (const GraphState& s : g.states) state_names.push_back(s.name);
    for (std::size_t i = 0; i < v.size(); ++i) {
        const Value& t = v[i];
        const std::string p = json::join(path, i);
        if (!t.is_object()) {
            diag.error(p, std::format("expected a transition such as {{ \"from\": \"idle\", \"to\": \"walk\", \"when\": "
                                      "[[\"speed\", \">\", 0.1]] }}, got {}; skipped",
                                      got(t)));
            continue;
        }
        json::warn_unknown_keys(t, p, {"from", "to", "when", "duration", "exit_time"}, diag);
        GraphTransition tr;
        const auto from = t.find("from");
        const auto to = t.find("to");
        if (from == t.end() || !from->is_string() || to == t.end() || !to->is_string()) {
            diag.error(p, "a transition needs \"from\" (a state name or \"any\") and \"to\" (a state name); skipped");
            continue;
        }
        if (from->get<std::string>() != "any") {
            tr.from = g.find_state(from->get<std::string>());
            if (tr.from < 0) {
                diag.error(json::join(p, "from"), std::format("no state \"{}\" (states: {}, or \"any\"); transition "
                                                              "skipped",
                                                              from->get<std::string>(), list_names(state_names)));
                continue;
            }
        }
        const std::int32_t target = g.find_state(to->get<std::string>());
        if (target < 0) {
            diag.error(json::join(p, "to"), std::format("no state \"{}\" (states: {}); transition skipped",
                                                        to->get<std::string>(), list_names(state_names)));
            continue;
        }
        tr.to = static_cast<std::uint32_t>(target);
        if (const auto it = t.find("duration"); it != t.end()) read_number(*it, json::join(p, "duration"), diag, tr.duration, 0.0f, 60.0f);
        if (const auto it = t.find("exit_time"); it != t.end()) {
            float e = 0.0f;
            if (read_number(*it, json::join(p, "exit_time"), diag, e, 0.0f, 1e6f)) tr.exit_time = e;
        }
        bool bad = false;
        if (const auto it = t.find("when"); it != t.end()) {
            const std::string wp = json::join(p, "when");
            if (!it->is_array()) {
                diag.error(wp, std::format("expected an array of conditions such as [[\"speed\", \">\", 0.1]], got {}; "
                                           "transition skipped",
                                           got(*it)));
                continue;
            }
            for (std::size_t c = 0; c < it->size(); ++c) {
                GraphCondition cond;
                if (!read_condition((*it)[c], json::join(wp, c), diag, g, cond)) {
                    bad = true;
                    break;
                }
                tr.conditions.push_back(cond);
            }
            if (bad) {
                diag.error(wp, "transition skipped");
                continue;
            }
        }
        if (tr.conditions.empty() && tr.exit_time < 0.0f) {
            diag.error(p, "a transition needs conditions (\"when\") or an \"exit_time\" (otherwise it would fire every "
                          "frame); skipped");
            continue;
        }
        g.transitions.push_back(std::move(tr));
    }
}

}  // namespace

std::shared_ptr<const AnimationGraph> parse_animation_graph(const json::Value& v, std::string_view path_view,
                                                            json::Diagnostics& diag) {
    const std::string path(path_view);
    if (!v.is_object()) {
        diag.error(path, std::format("expected a state machine object {{ \"parameters\": ..., \"states\": ..., "
                                     "\"transitions\": ... }}, got {}",
                                     got(v)));
        return nullptr;
    }
    json::warn_unknown_keys(v, path, {"parameters", "states", "start", "transitions"}, diag);
    auto g = std::make_shared<AnimationGraph>();
    if (const auto it = v.find("parameters"); it != v.end()) read_parameters(*it, json::join(path, "parameters"), diag, *g);
    const auto states = v.find("states");
    const std::string sp = json::join(path, "states");
    if (states == v.end() || !states->is_object() || states->empty()) {
        diag.error(states == v.end() ? path : sp,
                   "expected \"states\": an object of named states such as { \"idle\": { \"clip\": \"Survey\" } }");
        return nullptr;
    }
    for (auto it = states->begin(); it != states->end(); ++it) {
        GraphState s;
        const std::string p = json::join(sp, it.key());
        if (it.key().empty()) {
            diag.error(p, "a state needs a name; skipped");
            continue;
        }
        if (read_state(it.key(), it.value(), p, diag, *g, s)) g->states.push_back(std::move(s));
    }
    if (g->states.empty()) {
        diag.error(sp, "no valid state");
        return nullptr;
    }
    if (const auto it = v.find("start"); it != v.end()) {
        const std::int32_t s = it->is_string() ? g->find_state(it->get<std::string>()) : -1;
        if (s < 0) {
            std::vector<std::string> names;
            for (const GraphState& st : g->states) names.push_back(st.name);
            diag.error(json::join(path, "start"), std::format("expected the name of a state ({}), got {}; starting in "
                                                              "\"{}\"",
                                                              list_names(names), got(*it), g->states[0].name));
        } else {
            g->start_state = static_cast<std::uint32_t>(s);
        }
    }
    if (const auto it = v.find("transitions"); it != v.end()) read_transitions(*it, json::join(path, "transitions"), diag, *g);
    return g;
}

GraphParseResult parse_animation_graph_text(std::string_view text, std::string_view file) {
    GraphParseResult r;
    json::ParseResult parsed = json::parse(text);
    if (!parsed.ok()) {
        r.errors.push_back(std::format("{}: {} (the file is not valid JSON)", file, parsed.error));
        return r;
    }
    json::Diagnostics diag;
    r.graph = parse_animation_graph(parsed.value, "", diag);
    for (const std::string& e : diag.errors) r.errors.push_back(std::format("{}: {}", file, e));
    for (const std::string& w : diag.warnings) r.warnings.push_back(std::format("{}: {}", file, w));
    return r;
}

GraphParseResult load_animation_graph(const std::filesystem::path& game_folder, std::string_view relative) {
    GraphParseResult r;
    std::filesystem::path file;
    std::string error;
    if (!resolve_game_path(game_folder, relative, file, error)) {
        r.errors.push_back(std::format("{}: {}", relative, error));
        return r;
    }
    const std::optional<std::string> text = fs::read_text_file(file, error);
    if (!text) {
        r.errors.push_back(std::format("{}: {}", relative, error));
        return r;
    }
    return parse_animation_graph_text(*text, relative);
}

}  // namespace engine::anim
