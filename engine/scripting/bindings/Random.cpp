// random.*: random numbers that can be made deterministic. One generator per scene; it starts
// with a random seed, and random.seed(n) restarts it from n so a game plays the same every time
// (the same seed gives the same numbers on every platform).
//   random.seed(n)            n: integer (any number is truncated)
//   random.range(a, b) -> number   float in [a, b) (a and b in either order)
//   random.int(a, b) -> integer    whole number in [a, b], both ends included
//   random.chance(p) -> boolean    true with probability p (0 to 1)
//   random.pick(list) -> value     a random element of a sequence, or nil if it is empty
// Lua's own math.random is still there, but it is not seedable in the same way: use random.*.

#include <algorithm>
#include <cmath>
#include <format>

#include "scripting/bindings/Bindings.h"

namespace engine::bindings {
namespace {

double unit(std::mt19937_64& rng) { return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0); }

double finite_arg(double v, const char* function, const char* what) {
    if (!std::isfinite(v)) throw sol::error(std::format("{}: {} must be a finite number", function, what));
    return v;
}

}  // namespace

void bind_random(ScriptHost::Impl& host) {
    sol::table random = host.lua.create_named_table("random");
    random["seed"] = [&host](double n) {
        finite_arg(n, "random.seed(n)", "n");
        host.rng.seed(static_cast<std::uint64_t>(static_cast<std::int64_t>(n)));
    };
    random["range"] = [&host](double a, double b) {
        finite_arg(a, "random.range(a, b)", "a");
        finite_arg(b, "random.range(a, b)", "b");
        const double lo = std::min(a, b), hi = std::max(a, b);
        return lo + (hi - lo) * unit(host.rng);
    };
    random["int"] = [&host](double a, double b) -> lua_Integer {
        finite_arg(a, "random.int(a, b)", "a");
        finite_arg(b, "random.int(a, b)", "b");
        const std::int64_t lo = static_cast<std::int64_t>(std::ceil(std::min(a, b)));
        const std::int64_t hi = static_cast<std::int64_t>(std::floor(std::max(a, b)));
        if (hi < lo) throw sol::error("random.int(a, b): there is no whole number between a and b");
        const std::uint64_t span = static_cast<std::uint64_t>(hi - lo) + 1;
        return lo + static_cast<std::int64_t>(host.rng() % span);
    };
    random["chance"] = [&host](double p) { return unit(host.rng) < p; };
    random["pick"] = [&host](sol::table list) -> sol::object {
        const std::size_t n = list.size();
        if (n == 0) return sol::lua_nil;
        return list[1 + host.rng() % n];
    };
}

}  // namespace engine::bindings
