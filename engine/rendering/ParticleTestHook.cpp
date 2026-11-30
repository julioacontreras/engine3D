// TEMPORARY (Phase 6c bring-up): see ParticleTestHook.h.

#include "rendering/ParticleTestHook.h"

#include <cmath>
#include <cstdlib>
#include <memory>
#include <sstream>

#include "core/Log.h"
#include "rendering/ParticleLibrary.h"

namespace engine {
namespace {

constexpr fx::EffectId kTestIdBase = 0xFFFF0000u;

bool parse_vec3(const std::string& s, glm::vec3& out) {
    float x = 0, y = 0, z = 0;
    char c1 = 0, c2 = 0;
    std::istringstream in(s);
    if (!(in >> x >> c1 >> y >> c2 >> z) || c1 != ',' || c2 != ',') return false;
    out = {x, y, z};
    return true;
}

}  // namespace

fx::EffectId ParticleTestHook::register_builtin(const std::string& name) {
    for (const RenderEffectAsset& a : assets_) {
        if (a.name == "builtin:" + name) return a.id;
    }
    std::optional<fx::EffectDesc> d = fx::builtin_effect(name);
    if (!d) return fx::kInvalidEffect;
    RenderEffectAsset a;
    a.id = kTestIdBase + static_cast<fx::EffectId>(assets_.size());
    a.name = "builtin:" + name;
    a.version = 1;
    a.desc = std::make_shared<const fx::EffectDesc>(std::move(*d));
    assets_.push_back(a);
    return a.id;
}

bool ParticleTestHook::init() {
    const char* env = std::getenv("ENGINE_TEST_EFFECTS");
    if (env == nullptr || env[0] == '\0') return false;
    if (const char* w = std::getenv("ENGINE_TEST_WIND"); w != nullptr) parse_vec3(w, wind_);
    if (const char* r = std::getenv("ENGINE_TEST_RATE"); r != nullptr) rate_ = std::strtof(r, nullptr);
    std::istringstream list(env);
    std::string item;
    while (std::getline(list, item, ';')) {
        if (item.empty()) continue;
        Spawn s;
        const std::size_t at = item.find('@');
        s.name = item.substr(0, at);
        if (at != std::string::npos && !parse_vec3(item.substr(at + 1), s.position)) {
            ENGINE_LOG_WARN("ENGINE_TEST_EFFECTS: bad position in '{}'", item);
            continue;
        }
        if (s.name == "magic") {
            s.effect = register_builtin("magic_orb");
            s.secondary = register_builtin("magic_impact");
        } else {
            s.effect = register_builtin(s.name);
        }
        if (s.effect == fx::kInvalidEffect) {
            ENGINE_LOG_WARN("ENGINE_TEST_EFFECTS: unknown effect '{}'", s.name);
            continue;
        }
        spawns_.push_back(s);
    }
    ENGINE_LOG_INFO("ENGINE_TEST_EFFECTS (temporary test hook): {} test effects", spawns_.size());
    return active();
}

void ParticleTestHook::instances(float time, std::vector<RenderEffectInstance>& out) const {
    out.clear();
    std::uint64_t id = 0xFE000000ull;
    for (const Spawn& s : spawns_) {
        RenderEffectInstance in;
        in.id = ++id;
        in.effect = s.effect;
        in.rate_scale = rate_;
        in.world = glm::mat4(1.0f);
        in.world[3] = glm::vec4(s.position, 1.0f);
        if (s.secondary != fx::kInvalidEffect) {
            const float a = time * 2.0944f;  // one turn per 3 s
            in.world[3] = glm::vec4(s.position + glm::vec3(std::cos(a), 0.25f * std::sin(2.0f * a), std::sin(a)), 1.0f);
            out.push_back(in);
            RenderEffectInstance impact;
            impact.id = ++id;
            impact.effect = s.secondary;
            impact.world = glm::mat4(1.0f);
            impact.world[3] = glm::vec4(s.position, 1.0f);
            impact.play_generation = static_cast<std::uint32_t>(time / 1.5f);
            out.push_back(impact);
            continue;
        }
        out.push_back(in);
    }
}

}  // namespace engine
