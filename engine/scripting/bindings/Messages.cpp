// Script-to-script access and messages.
//   e:script() -> table or nil         the `self` table of the entity's script (its properties and
//                                      the state it keeps), or nil if the entity has no running script
//   scene.send(target, name, payload)  target: an entity or an id string; name: string; payload: any
//                                      value (optional). Returns true if the target exists, false if it
//                                      does not (nothing happens then). The target script's
//                                      on_message(self, name, payload, sender) runs.
//   scene.broadcast(name, payload)     the same for every script in the scene (the sender included)
// Messages are not delivered inside the call: they are queued and delivered after every
// on_update of the frame, in the order they were sent, and messages sent while delivering are
// delivered in the same pass (at most 1000 per frame; the rest wait for the next frame).
// A message to an entity that was destroyed before delivery, or to a script without on_message,
// is dropped. `payload` tables are passed by reference, not copied; `sender` is the entity that
// was running when the message was sent, or nil. The sender may have destroyed itself after
// sending (a collected coin): then sender:valid() is false and only sender:id() still works.

#include <format>

#include "core/Log.h"
#include "scripting/bindings/Bindings.h"

namespace engine::bindings {
namespace {

constexpr std::size_t kMaxMessagesPerFrame = 1000;

void deliver_one(ScriptHost::Impl& h, entt::entity target, const ScriptMessage& m) {
    if (!h.scene->alive(target)) return;
    const Script* script = h.scene->registry().try_get<Script>(target);
    if (script == nullptr || script->instance >= h.instances.size()) return;
    ScriptInstance& inst = h.instances[script->instance];
    if (!inst.live || !inst.enabled || !inst.started || !inst.on_message.valid()) return;
    sol::object sender = sol::lua_nil;
    if (h.scene->valid(m.sender)) sender = sol::make_object(h.lua, LuaEntity{h.scene, m.sender});
    h.call(inst, inst.on_message, "on_message", inst.self, m.name, m.payload, sender);
}

}  // namespace

void deliver_messages(ScriptHost::Impl& h) {
    if (h.messages.empty()) return;
    std::size_t delivered = 0;
    while (!h.messages.empty() && delivered < kMaxMessagesPerFrame) {
        std::vector<ScriptMessage> batch;
        batch.swap(h.messages);
        for (std::size_t i = 0; i < batch.size(); ++i) {
            if (delivered >= kMaxMessagesPerFrame) {
                // Keep the rest (in order) in front of messages that were sent meanwhile.
                h.messages.insert(h.messages.begin(), std::make_move_iterator(batch.begin() + i),
                                  std::make_move_iterator(batch.end()));
                break;
            }
            ++delivered;
            const ScriptMessage& m = batch[i];
            if (m.target != entt::null) {
                deliver_one(h, m.target, m);
            } else {
                for (std::size_t s = 0; s < h.instances.size(); ++s) {
                    if (h.instances[s].live) deliver_one(h, h.instances[s].entity, m);
                }
            }
        }
    }
    if (!h.messages.empty()) {
        ENGINE_LOG_WARN("Scripts sent more than {} messages in one frame (a message loop?); {} wait for the next "
                        "frame",
                        kMaxMessagesPerFrame, h.messages.size());
    }
}

void bind_messages(ScriptHost::Impl& host) {
    sol::table entity = host.lua["entity"];
    entity["script"] = [&host](const LuaEntity& e, sol::this_state ts) -> sol::object {
        e.require_alive("script");
        const Script* script = e.scene->registry().try_get<Script>(e.e);
        if (script == nullptr || script->instance >= host.instances.size()) return sol::lua_nil;
        const ScriptInstance& inst = host.instances[script->instance];
        if (!inst.live || !inst.self.valid()) return sol::lua_nil;
        return sol::make_object(ts, inst.self);
    };

    auto queue = [&host](entt::entity target, std::string name, sol::object payload) {
        ScriptMessage m;
        m.target = target;
        if (host.current != nullptr) m.sender = host.current->entity;
        m.name = std::move(name);
        m.payload = std::move(payload);
        host.messages.push_back(std::move(m));
    };

    sol::table scene = host.lua["scene"];
    scene["send"] = [&host, queue](sol::object target, std::string name, sol::optional<sol::object> payload) {
        entt::entity e = entt::null;
        if (target.is<LuaEntity>()) {
            e = target.as<const LuaEntity&>().e;
        } else if (target.get_type() == sol::type::string) {
            e = host.scene->find(target.as<std::string_view>());
        } else {
            throw sol::error("scene.send(target, name, payload): target must be an entity or an id string");
        }
        if (!host.scene->alive(e)) return false;
        queue(e, std::move(name), payload ? *payload : sol::make_object(host.lua, sol::lua_nil));
        return true;
    };
    scene["broadcast"] = [&host, queue](std::string name, sol::optional<sol::object> payload) {
        queue(entt::null, std::move(name), payload ? *payload : sol::make_object(host.lua, sol::lua_nil));
    };
}

}  // namespace engine::bindings
