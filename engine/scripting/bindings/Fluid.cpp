// The scene's particle fluid (Phase 9d): the `fluid` component (docs/scene-format.md), simulated
// and drawn on the GPU (engine/rendering/README.md "Fluid"); the session's FluidController
// (simulation/FluidController.h) queues what scripts ask for until the next fixed step. World
// coordinates in metres. Counts come back from the GPU a few frames late.
//
// fluid.*:
//   fluid.exists() -> bool                    the scene has a fluid
//   fluid.count() -> integer                  live particles (0 without a fluid)
//   fluid.capacity() -> integer               the pool's size (max_particles)
//   fluid.dropped() -> integer                spawns refused because the pool was full
//   fluid.volume() -> number                  m^3 of water (count x spacing^3)
//   fluid.fill_level() -> number or nil       world height the water would reach spread flat over
//                                             the domain's floor
//   fluid.bounds() -> vec3, vec3              the domain's world corners (nil without a fluid)
//   fluid.spawn_block(min, max[, velocity]) -> integer
//                                             a box of water (clipped to the domain); returns the
//                                             particles queued (appear at the next step)
//   fluid.impulse(center, radius, velocity)   particles within radius gain velocity (m/s), fading
//                                             to nothing at the edge
//   fluid.clear()                             removes every particle
//   fluid.emitter_count() -> integer
//   Emitters by 1-based index or by name:
//   fluid.emitter_rate(id) -> number          particles per second now (0 when disabled)
//   fluid.full_rate(id) -> number             the full stream's rate
//   fluid.set_emitter_rate(id, rate)          particles per second (>= 0), or "full"
//   fluid.emitter_enabled(id) -> bool
//   fluid.set_emitter_enabled(id, on)
//   fluid.set_drain_enabled(index, on)        drains by 1-based index

#include <cmath>
#include <format>
#include <optional>
#include <string>
#include <tuple>

#include "scripting/bindings/Bindings.h"
#include "simulation/FluidController.h"

namespace engine::bindings {
namespace {

float finite_arg(double v, const char* fn, const char* name) {
    if (!std::isfinite(v)) throw sol::error(std::format("{}: {} must be a finite number", fn, name));
    return static_cast<float>(v);
}

glm::vec3 finite_vec(const glm::vec3& v, const char* fn, const char* name) {
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
        throw sol::error(std::format("{}: {} must be a vec3 of finite numbers", fn, name));
    }
    return v;
}

fluid::FluidController& controller(ScriptHost::Impl* h, const char* fn) {
    if (h->context.fluid == nullptr || !h->context.fluid->active()) {
        throw sol::error(std::format("{}: the scene has no fluid; give an entity a \"fluid\" component", fn));
    }
    return *h->context.fluid;
}

fluid::FluidController* active(ScriptHost::Impl* h) {
    return h->context.fluid != nullptr && h->context.fluid->active() ? h->context.fluid : nullptr;
}

// An emitter id: a 1-based index or a name.
std::size_t emitter_index(fluid::FluidController& c, const sol::object& id, const char* fn) {
    if (id.is<std::string>()) {
        const std::string name = id.as<std::string>();
        const int i = c.find_emitter(name);
        if (i < 0) throw sol::error(std::format("{}: no emitter named \"{}\"", fn, name));
        return static_cast<std::size_t>(i);
    }
    if (id.get_type() == sol::type::number) {
        const double v = id.as<double>();
        if (!std::isfinite(v) || v != std::floor(v) || v < 1.0 || v > static_cast<double>(c.emitter_count())) {
            throw sol::error(std::format("{}: emitter index must be a whole number in [1, {}], got {}", fn,
                                         c.emitter_count(), v));
        }
        return static_cast<std::size_t>(v) - 1;
    }
    throw sol::error(std::format("{}: an emitter is a 1-based index or a name", fn));
}

}  // namespace

void bind_fluid(ScriptHost::Impl& host) {
    ScriptHost::Impl* h = &host;
    sol::table t = host.lua.create_named_table("fluid");
    t["exists"] = [h]() { return active(h) != nullptr; };
    t["count"] = [h]() -> std::uint32_t { return active(h) != nullptr ? h->context.fluid->count() : 0u; };
    t["capacity"] = [h]() -> std::uint32_t { return active(h) != nullptr ? h->context.fluid->desc().max_particles : 0u; };
    t["dropped"] = [h]() -> std::uint32_t { return active(h) != nullptr ? h->context.fluid->feedback().dropped : 0u; };
    t["volume"] = [h]() -> float { return active(h) != nullptr ? h->context.fluid->volume() : 0.0f; };
    t["fill_level"] = [h]() -> std::optional<float> {
        if (active(h) == nullptr) return std::nullopt;
        return h->context.fluid->fill_level();
    };
    t["bounds"] = [h]() -> std::tuple<std::optional<glm::vec3>, std::optional<glm::vec3>> {
        if (active(h) == nullptr) return {std::nullopt, std::nullopt};
        return {h->context.fluid->domain_min(), h->context.fluid->domain_max()};
    };
    t["spawn_block"] = [h](const glm::vec3& min, const glm::vec3& max, sol::optional<glm::vec3> velocity) {
        constexpr const char* fn = "fluid.spawn_block(min, max[, velocity])";
        fluid::FluidController& c = controller(h, "fluid.spawn_block");
        const glm::vec3 lo = finite_vec(min, fn, "min");
        const glm::vec3 hi = finite_vec(max, fn, "max");
        const glm::vec3 v = velocity ? finite_vec(*velocity, fn, "velocity") : glm::vec3(0.0f);
        std::uint32_t queued = 0;
        std::string error;
        if (!c.spawn_block(lo, hi, v, queued, error)) throw sol::error(std::format("fluid.spawn_block: {}", error));
        return queued;
    };
    t["impulse"] = [h](const glm::vec3& center, double radius, const glm::vec3& velocity) {
        constexpr const char* fn = "fluid.impulse(center, radius, velocity)";
        fluid::FluidController& c = controller(h, "fluid.impulse");
        const float r = finite_arg(radius, fn, "radius");
        if (r <= 0.0f) throw sol::error(std::format("{}: radius must be positive, got {}", fn, r));
        std::string error;
        if (!c.impulse(finite_vec(center, fn, "center"), r, finite_vec(velocity, fn, "velocity"), error)) {
            throw sol::error(std::format("fluid.impulse: {}", error));
        }
    };
    t["clear"] = [h]() { controller(h, "fluid.clear").clear(); };
    t["emitter_count"] = [h]() -> std::size_t { return active(h) != nullptr ? h->context.fluid->emitter_count() : 0u; };
    t["emitter_rate"] = [h](const sol::object& id) {
        fluid::FluidController& c = controller(h, "fluid.emitter_rate");
        return c.emitter_rate(emitter_index(c, id, "fluid.emitter_rate"));
    };
    t["full_rate"] = [h](const sol::object& id) {
        fluid::FluidController& c = controller(h, "fluid.full_rate");
        return fluid::full_rate(c.emitter(emitter_index(c, id, "fluid.full_rate")), fluid::spacing(c.desc()));
    };
    t["set_emitter_rate"] = [h](const sol::object& id, const sol::object& rate) {
        constexpr const char* fn = "fluid.set_emitter_rate(id, rate)";
        fluid::FluidController& c = controller(h, "fluid.set_emitter_rate");
        const std::size_t i = emitter_index(c, id, "fluid.set_emitter_rate");
        if (rate.is<std::string>() && rate.as<std::string>() == "full") {
            c.set_emitter_rate(i, -1.0f);
            return;
        }
        if (rate.get_type() != sol::type::number) {
            throw sol::error(std::format("{}: rate must be a number of particles per second or \"full\"", fn));
        }
        const float r = finite_arg(rate.as<double>(), fn, "rate");
        if (r < 0.0f) throw sol::error(std::format("{}: rate must not be negative, got {}", fn, r));
        c.set_emitter_rate(i, r);
    };
    t["emitter_enabled"] = [h](const sol::object& id) {
        fluid::FluidController& c = controller(h, "fluid.emitter_enabled");
        return c.emitter(emitter_index(c, id, "fluid.emitter_enabled")).enabled;
    };
    t["set_emitter_enabled"] = [h](const sol::object& id, bool on) {
        fluid::FluidController& c = controller(h, "fluid.set_emitter_enabled");
        c.set_emitter_enabled(emitter_index(c, id, "fluid.set_emitter_enabled"), on);
    };
    t["set_drain_enabled"] = [h](double index, bool on) {
        fluid::FluidController& c = controller(h, "fluid.set_drain_enabled");
        const std::size_t n = c.desc().drains.size();
        if (!std::isfinite(index) || index != std::floor(index) || index < 1.0 || index > static_cast<double>(n)) {
            throw sol::error(std::format("fluid.set_drain_enabled: drain index must be a whole number in [1, {}], got {}",
                                         n, index));
        }
        c.set_drain_enabled(static_cast<std::size_t>(index) - 1, on);
    };
}

}  // namespace engine::bindings
