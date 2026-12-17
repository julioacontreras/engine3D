#include "scripting/ScriptHost.h"

#include <algorithm>
#include <format>
#include <limits>

#include "assets/AssetManager.h"
#include "core/Log.h"
#include "core/Profiler.h"
#include "platform/FileSystem.h"
#include "scripting/ScriptHostImpl.h"
#include "scripting/bindings/Bindings.h"

namespace engine {
namespace {

constexpr int kHookInterval = 10'000;  // instructions between budget checks

ScriptHost::Impl*& impl_of(lua_State* L) { return *static_cast<ScriptHost::Impl**>(lua_getextraspace(L)); }

void count_hook(lua_State* L, lua_Debug*) {
    ScriptHost::Impl* impl = impl_of(L);
    if (impl == nullptr || impl->budget_left <= 0) return;
    impl->budget_left -= kHookInterval;
    if (impl->budget_left <= 0) {
        impl->budget_left = std::numeric_limits<std::int64_t>::max();  // let the error unwind
        luaL_error(L, "the script ran for more than %d million instructions in one call (an endless loop?)",
                   static_cast<int>(impl->context.instruction_budget / 1'000'000));
    }
}

// Message handler: the error message plus a stack traceback.
int traceback_handler(lua_State* L) {
    const char* msg = lua_tostring(L, 1);
    if (msg == nullptr) {
        if (luaL_callmeta(L, 1, "__tostring") && lua_type(L, -1) == LUA_TSTRING) {
            msg = lua_tostring(L, -1);
        } else {
            msg = lua_pushfstring(L, "(error object is a %s value)", luaL_typename(L, 1));
        }
    }
    luaL_traceback(L, L, msg, 1);
    return 1;
}

// "scripts/a.lua:5: boom\nstack traceback:\n\t[C]: ...\n\tscripts/a.lua:5: in ..." ->
// "scripts/a.lua:5: boom". Errors raised by engine functions carry no position: the first
// Lua frame of the traceback is appended ("... (at scripts/a.lua:5)").
}  // namespace

std::string ScriptHost::Impl::summarize_error(std::string_view text) {
    const auto nl = text.find('\n');
    std::string first(text.substr(0, nl));
    if (first.find(".lua:") != std::string::npos || nl == std::string_view::npos) return first;
    std::string_view rest = text.substr(nl + 1);
    while (!rest.empty()) {
        const auto end = rest.find('\n');
        std::string_view line = rest.substr(0, end);
        while (!line.empty() && (line.front() == '\t' || line.front() == ' ')) line.remove_prefix(1);
        if (const auto pos = line.find(".lua:"); pos != std::string_view::npos && !line.starts_with("[C]")) {
            const auto colon = line.find(':', pos + 5);
            first += std::format(" (at {})", line.substr(0, colon));
            break;
        }
        if (end == std::string_view::npos) break;
        rest.remove_prefix(end + 1);
    }
    return first;
}

namespace {

bool valid_module_name(std::string_view name) {
    if (name.empty() || name.front() == '.' || name.back() == '.' || name.find("..") != std::string_view::npos) {
        return false;
    }
    for (char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
                        c == '.' || c == '-';
        if (!ok) return false;
    }
    return true;
}

}  // namespace

// ---- Impl -----------------------------------------------------------------------------------

void ScriptHost::Impl::reset_budget() {
    budget_left = context.instruction_budget > 0 ? static_cast<std::int64_t>(context.instruction_budget) : 0;
}

std::string ScriptHost::Impl::current_label() const {
    if (current == nullptr) return "script";
    return std::format("{} ({})", current->path, scene->id_of(current->entity));
}

void ScriptHost::Impl::report_error(std::string_view where, std::string_view message) {
    ++errors;
    ENGINE_LOG_ERROR("Script error: {}: {}", where, message);
}

bool ScriptHost::Impl::build_instance(ScriptInstance& inst) {
    inst.env = sol::environment();
    inst.self = sol::table();
    inst.on_start = inst.on_update = inst.on_fixed_update = inst.on_destroy = inst.on_message =
        sol::protected_function();
    inst.on_collision = inst.on_collision_end = inst.on_trigger_enter = inst.on_trigger_exit =
        sol::protected_function();
    inst.on_animation_event = sol::protected_function();
    inst.enabled = inst.started = false;
    bindings::cancel_timers(*this, static_cast<std::uint32_t>(&inst - instances.data()));  // a reload starts clean

    const std::string where = std::format("{} (entity \"{}\")", inst.path, scene->id_of(inst.entity));
    auto src = sources.find(inst.path);
    if (src == sources.end()) {
        std::filesystem::path file;
        std::string error;
        if (!resolve_game_path(context.game_folder, inst.path, file, error)) {
            report_error(where, error);
            return false;
        }
        auto text = fs::read_text_file(file, error);
        if (!text) {
            report_error(where, error);
            return false;
        }
        src = sources.emplace(inst.path, std::move(*text)).first;
    }
    sol::load_result chunk = lua.load(src->second, "@" + inst.path, sol::load_mode::text);
    if (!chunk.valid()) {
        sol::error err = chunk;
        report_error(where, std::format("{}; the script is not running", err.what()));
        return false;
    }
    inst.env = sol::environment(lua, sol::create, lua.globals());
    inst.env["_G"] = inst.env;
    sol::protected_function fn = chunk;
    sol::set_environment(inst.env, fn);
    fn.set_error_handler(traceback);
    const ScriptInstance* previous = current;
    current = &inst;
    reset_budget();
    sol::protected_function_result r = fn();
    current = previous;
    if (!r.valid()) {
        sol::error err = r;
        report_error(where, std::format("{}; the script is not running", summarize_error(err.what())));
        return false;
    }
    // Callbacks: from a returned table ("return { on_update = ... }") or the script's globals.
    sol::table source = inst.env;
    if (r.return_count() > 0 && r.get_type(0) == sol::type::table) source = r.get<sol::table>(0);
    auto callback = [&](const char* name) {
        sol::object f = source.raw_get<sol::object>(name);
        if (f.get_type() != sol::type::function) {
            if (f.valid() && f.get_type() != sol::type::lua_nil) {
                ENGINE_LOG_WARN("{}: {} is {}, not a function; ignored", where, name,
                                sol::type_name(lua.lua_state(), f.get_type()));
            }
            return sol::protected_function();
        }
        sol::protected_function pf = f;
        pf.set_error_handler(traceback);
        return pf;
    };
    inst.on_start = callback("on_start");
    inst.on_update = callback("on_update");
    inst.on_fixed_update = callback("on_fixed_update");
    inst.on_destroy = callback("on_destroy");
    inst.on_message = callback("on_message");
    inst.on_collision = callback("on_collision");
    inst.on_collision_end = callback("on_collision_end");
    inst.on_trigger_enter = callback("on_trigger_enter");
    inst.on_trigger_exit = callback("on_trigger_exit");
    inst.on_animation_event = callback("on_animation_event");

    inst.self = lua.create_table();
    if (const Script* script = scene->registry().try_get<Script>(inst.entity)) {
        if (const auto* props = script->properties.as_object()) {
            for (const auto& [k, v] : *props) inst.self[k] = bindings::to_lua(lua, v);
        }
    }
    inst.self["entity"] = bindings::LuaEntity{scene, inst.entity};
    inst.self["id"] = scene->id_of(inst.entity);
    inst.enabled = true;
    return true;
}

ScriptInstance* ScriptHost::Impl::running_instance(entt::entity e) {
    if (!scene->alive(e)) return nullptr;
    const Script* s = scene->registry().try_get<Script>(e);
    if (s == nullptr || s->instance >= instances.size()) return nullptr;
    ScriptInstance& inst = instances[s->instance];
    return inst.live && inst.enabled && inst.started ? &inst : nullptr;
}

void ScriptHost::Impl::destroy_instance(std::uint32_t slot, bool run_on_destroy) {
    ScriptInstance& inst = instances[slot];
    if (!inst.live) return;
    if (run_on_destroy && inst.enabled && inst.started) call(inst, inst.on_destroy, "on_destroy", inst.self);
    bindings::cancel_timers(*this, slot);
    if (Script* s = scene->registry().try_get<Script>(inst.entity)) s->instance = Script::kNoInstance;
    inst = ScriptInstance{};
    free_slots.push_back(slot);
}

// ---- ScriptHost -----------------------------------------------------------------------------

ScriptHost::ScriptHost() = default;
ScriptHost::~ScriptHost() { shutdown(); }

bool ScriptHost::init(Scene& scene, ScriptContext context) {
    shutdown();
    impl_ = std::make_unique<Impl>();
    Impl& h = *impl_;
    h.scene = &scene;
    h.context = std::move(context);
    sol::state& lua = h.lua;
    lua_State* L = lua.lua_state();
    impl_of(L) = &h;

    // Sandbox: only libraries without file, process or bytecode access.
    lua.open_libraries(sol::lib::base, sol::lib::math, sol::lib::string, sol::lib::table, sol::lib::utf8,
                       sol::lib::coroutine, sol::lib::os);
    sol::table g = lua.globals();
    for (const char* name : {"dofile", "loadfile", "load", "loadstring", "require", "collectgarbage"}) {
        g[name] = sol::lua_nil;
    }
    g["string"]["dump"] = sol::lua_nil;
    {
        sol::table full = g["os"];
        sol::table os = lua.create_table();
        for (const char* name : {"clock", "time", "date", "difftime"}) os[name] = full[name];
        g["os"] = os;
    }
    lua_gc(L, LUA_GCGEN, 0, 0);  // generational GC: short pauses suit per-frame garbage
    if (h.context.instruction_budget > 0) lua_sethook(L, count_hook, LUA_MASKCOUNT, kHookInterval);

    lua_pushcfunction(L, traceback_handler);
    h.traceback = sol::protected_function(L, -1);
    lua_pop(L, 1);

    // require(name): scripts/<name>.lua ('.' separates folders), loaded once per scene.
    g["require"] = [&h](const std::string& name) -> sol::object {
        if (!valid_module_name(name)) {
            throw sol::error(std::format("require(\"{}\"): module names use letters, digits, '_', '-' and '.' "
                                         "(for folders), and resolve inside scripts/",
                                         name));
        }
        if (const auto it = h.modules.find(name); it != h.modules.end()) {
            if (!it->second.valid()) throw sol::error(std::format("require(\"{}\"): circular require", name));
            return it->second;
        }
        std::string rel = name;
        for (char& c : rel) c = c == '.' ? '/' : c;
        const std::string path = std::format("scripts/{}.lua", rel);
        std::filesystem::path file;
        std::string error;
        if (!resolve_game_path(h.context.game_folder, path, file, error)) {
            throw sol::error(std::format("require(\"{}\"): {}", name, error));
        }
        auto text = fs::read_text_file(file, error);
        if (!text) throw sol::error(std::format("require(\"{}\"): {}", name, error));
        sol::load_result chunk = h.lua.load(*text, "@" + path, sol::load_mode::text);
        if (!chunk.valid()) {
            sol::error err = chunk;
            throw sol::error(err.what());
        }
        h.modules[name] = sol::object();  // marks "loading" (circular require check)
        sol::environment env(h.lua, sol::create, h.lua.globals());
        sol::protected_function fn = chunk;
        sol::set_environment(env, fn);
        sol::protected_function_result r = fn();
        if (!r.valid()) {
            h.modules.erase(name);
            sol::error err = r;
            throw sol::error(err.what());
        }
        sol::object value = r.return_count() > 0 && r.get_type(0) != sol::type::lua_nil
                                ? r.get<sol::object>(0)
                                : sol::make_object(h.lua, true);
        h.modules[name] = value;
        h.module_paths[path] = name;
        return value;
    };

    bindings::bind_log(h);
    bindings::bind_math(h);
    bindings::bind_time(h);
    bindings::bind_input(h);
    bindings::bind_entity(h);
    bindings::bind_scene(h);
    bindings::bind_hud(h);
    bindings::bind_ui(h);
    bindings::bind_components(h);
    bindings::bind_messages(h);
    bindings::bind_timer(h);
    bindings::bind_random(h);
    bindings::bind_physics(h);
    bindings::bind_effects(h);
    bindings::bind_animation(h);
    bindings::bind_terrain(h);
    bindings::bind_ocean(h);
    bindings::bind_water(h);  // after bind_ocean: it adds to the ocean table
    bindings::bind_wind(h);
    bindings::bind_weather(h);
    bindings::bind_fluid(h);
    bindings::bind_probes(h);
    bindings::bind_exposure(h);
    bindings::bind_lightmaps(h);
    bindings::bind_destruction(h);
    bindings::bind_audio(h);

    for (auto [e, s] : scene.registry().view<Script>().each()) {
        s.instance = Script::kNoInstance;
        h.pending_start.push_back(e);
    }
    // Scripts start (and so update) in the order of the scene file, not in the registry's order.
    std::sort(h.pending_start.begin(), h.pending_start.end(), [&](entt::entity a, entt::entity b) {
        return scene.registry().get<EntityId>(a).order < scene.registry().get<EntityId>(b).order;
    });
    return true;
}

void ScriptHost::shutdown() {
    if (!impl_) return;
    Impl& h = *impl_;
    for (std::uint32_t i = 0; i < h.instances.size(); ++i) h.destroy_instance(i, /*run_on_destroy=*/true);
    h.timers.clear();
    h.messages.clear();
    h.instances.clear();
    h.modules.clear();
    h.traceback = sol::protected_function();
    impl_.reset();
}

void ScriptHost::queue_start(entt::entity e) {
    if (impl_) impl_->pending_start.push_back(e);
}

void ScriptHost::set_terrain_heights(std::size_t index, const terrain::TerrainHeightfield* heights) {
    if (!impl_ || index >= impl_->context.terrains.size() || impl_->context.terrains[index].heights == nullptr) return;
    impl_->context.terrains[index].heights = heights;
    if (index == 0) impl_->context.terrain = heights;
}

void ScriptHost::start_pending() {
    if (!impl_ || impl_->pending_start.empty()) return;
    ENGINE_PROFILE_SCOPE("Scripts: start");
    Impl& h = *impl_;
    // on_start may spawn entities, which queue more starts: loop until the queue is empty.
    for (std::size_t round = 0; round < 64 && !h.pending_start.empty(); ++round) {
        std::vector<entt::entity> batch, built_now;
        batch.swap(h.pending_start);
        // Phase 1: build every instance of the batch (script top level runs), so that on_start
        // can already reach the other new scripts through entity:script().
        for (entt::entity e : batch) {
            if (!h.scene->alive(e)) continue;
            Script* script = h.scene->registry().try_get<Script>(e);
            if (script == nullptr || script->instance != Script::kNoInstance) continue;
            std::uint32_t slot;
            if (!h.free_slots.empty()) {
                slot = h.free_slots.back();
                h.free_slots.pop_back();
            } else {
                slot = static_cast<std::uint32_t>(h.instances.size());
                h.instances.emplace_back();
            }
            script->instance = slot;
            ScriptInstance& inst = h.instances[slot];
            inst.live = true;
            inst.entity = e;
            inst.path = script->path;
            if (!h.build_instance(inst)) continue;  // stays live and disabled: a reload can fix it
            built_now.push_back(e);
        }
        // Phase 2: on_start, in the order of the batch.
        for (entt::entity e : built_now) {
            if (!h.scene->alive(e)) continue;
            const Script* script = h.scene->registry().try_get<Script>(e);
            if (script == nullptr || script->instance >= h.instances.size()) continue;
            ScriptInstance& built = h.instances[script->instance];
            if (!built.live || !built.enabled || built.started) continue;
            built.started = true;
            h.call(built, built.on_start, "on_start", built.self);
        }
    }
}

void ScriptHost::fixed_update(double dt) {
    if (!impl_) return;
    start_pending();  // on_start runs before an instance's first step
    ENGINE_PROFILE_SCOPE("Scripts: on_fixed_update");
    Impl& h = *impl_;
    for (std::size_t i = 0, n = h.instances.size(); i < n; ++i) {
        ScriptInstance& inst = h.instances[i];
        if (!inst.live || !inst.enabled || !inst.started || !inst.on_fixed_update.valid()) continue;
        if (!h.scene->alive(inst.entity)) continue;
        h.call(inst, inst.on_fixed_update, "on_fixed_update", inst.self, dt);
    }
}

void ScriptHost::update(double dt) {
    if (!impl_) return;
    start_pending();
    ENGINE_PROFILE_SCOPE("Scripts: on_update");
    Impl& h = *impl_;
    h.clock += dt;
    bindings::run_timers(h);  // timers first, then on_update
    for (std::size_t i = 0, n = h.instances.size(); i < n; ++i) {
        ScriptInstance& inst = h.instances[i];
        if (!inst.live || !inst.enabled || !inst.started || !inst.on_update.valid()) continue;
        if (!h.scene->alive(inst.entity)) continue;
        h.call(inst, inst.on_update, "on_update", inst.self, dt);
    }
    bindings::deliver_messages(h);  // after every on_update, so a message sent this frame arrives this frame
}

void ScriptHost::on_collision(entt::entity self, entt::entity other, const Collision& info) {
    if (!impl_) return;
    Impl& h = *impl_;
    ScriptInstance* inst = h.running_instance(self);
    if (inst == nullptr || !inst->on_collision.valid()) return;
    sol::table t = h.lua.create_table_with("point", info.point, "normal", info.normal, "speed", info.speed);
    h.call(*inst, inst->on_collision, "on_collision", inst->self, bindings::LuaEntity{h.scene, other}, t);
}

void ScriptHost::on_collision_end(entt::entity self, entt::entity other) {
    if (!impl_) return;
    Impl& h = *impl_;
    ScriptInstance* inst = h.running_instance(self);
    if (inst == nullptr || !inst->on_collision_end.valid()) return;
    h.call(*inst, inst->on_collision_end, "on_collision_end", inst->self, bindings::LuaEntity{h.scene, other});
}

void ScriptHost::on_animation_event(entt::entity self, std::string_view event, std::string_view clip) {
    if (!impl_) return;
    Impl& h = *impl_;
    ScriptInstance* inst = h.running_instance(self);
    if (inst == nullptr || !inst->on_animation_event.valid()) return;
    h.call(*inst, inst->on_animation_event, "on_animation_event", inst->self, event, clip);
}

void ScriptHost::on_trigger(entt::entity self, entt::entity other, bool enter) {
    if (!impl_) return;
    Impl& h = *impl_;
    ScriptInstance* inst = h.running_instance(self);
    if (inst == nullptr) return;
    sol::protected_function& fn = enter ? inst->on_trigger_enter : inst->on_trigger_exit;
    if (!fn.valid()) return;
    h.call(*inst, fn, enter ? "on_trigger_enter" : "on_trigger_exit", inst->self, bindings::LuaEntity{h.scene, other});
}

void ScriptHost::on_entity_destroyed(entt::entity e) {
    if (!impl_) return;
    Impl& h = *impl_;
    const Script* s = h.scene->registry().try_get<Script>(e);
    if (s == nullptr || s->instance == Script::kNoInstance || s->instance >= h.instances.size()) return;
    h.destroy_instance(s->instance, /*run_on_destroy=*/true);
}

std::size_t ScriptHost::reload_script(std::string_view game_path) {
    if (!impl_) return 0;
    Impl& h = *impl_;
    const std::string path = normalize_game_path(game_path);
    h.sources.erase(path);
    bool all = false;
    if (const auto it = h.module_paths.find(path); it != h.module_paths.end()) {
        h.modules.erase(it->second);
        h.module_paths.erase(it);
        all = true;  // any instance may use the module
        h.sources.clear();
    }
    std::size_t count = 0;
    for (std::uint32_t i = 0; i < h.instances.size(); ++i) {
        if (!h.instances[i].live || (!all && h.instances[i].path != path)) continue;
        if (!h.scene->alive(h.instances[i].entity)) continue;
        ++count;
        if (!h.build_instance(h.instances[i])) continue;
        ScriptInstance& inst = h.instances[i];
        inst.started = true;
        h.call(inst, inst.on_start, "on_start", inst.self);
    }
    return count;
}

bool ScriptHost::run_string(std::string_view code, std::string_view chunk_name, std::string* error) {
    if (!impl_) {
        if (error) *error = "the script host is not initialized";
        return false;
    }
    Impl& h = *impl_;
    sol::load_result chunk = h.lua.load(code, std::string(chunk_name), sol::load_mode::text);
    if (!chunk.valid()) {
        sol::error err = chunk;
        if (error) *error = err.what();
        return false;
    }
    sol::environment env(h.lua, sol::create, h.lua.globals());
    sol::protected_function fn = chunk;
    sol::set_environment(env, fn);
    fn.set_error_handler(h.traceback);
    h.reset_budget();
    sol::protected_function_result r = fn();
    if (!r.valid()) {
        sol::error err = r;
        if (error) *error = Impl::summarize_error(err.what());
        return false;
    }
    return true;
}

std::size_t ScriptHost::instance_count() const {
    if (!impl_) return 0;
    std::size_t n = 0;
    for (const auto& i : impl_->instances) n += i.live ? 1 : 0;
    return n;
}

std::size_t ScriptHost::disabled_count() const {
    if (!impl_) return 0;
    std::size_t n = 0;
    for (const auto& i : impl_->instances) n += i.live && !i.enabled ? 1 : 0;
    return n;
}

std::size_t ScriptHost::error_count() const { return impl_ ? impl_->errors : 0; }

}  // namespace engine
