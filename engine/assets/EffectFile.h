#pragma once

// Particle effect files (Phase 6c): JSON in the game's effects/ folder (or a "builtin:<name>"
// reference) -> fx::EffectDesc. The format is documented in docs/effects.md.
//
// Problems are reported like the scene loader does, each message prefixed with the file and
// the key path ("effects/campfire.json: emitters[0].spawn.rate: expected a number in [0, 1e6]
// of particles per second, got the string \"fast\"; keeping 70"):
// - Fatal (no effect): the file is missing, not JSON, not an object, an unresolvable
//   "extends" (missing file, cycle, unknown built-in). On a hot reload the previous
//   version of the effect stays.
// - Errors: a bad value. The effect still loads; the field keeps the value it had (the
//   default, or the one of the "extends" base), as the message says.
// - Warnings: unknown keys (typos).
//
// Pure functions (no GPU, no asset manager): they run on worker threads.

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "rendering/ParticleEffect.h"

namespace engine::fx {

inline constexpr std::string_view kBuiltinPrefix = "builtin:";

struct EffectParseResult {
    std::optional<EffectDesc> effect;  // empty after a fatal error
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
    bool ok() const { return effect.has_value(); }
};

// True for "builtin:<name>" (the name is not checked).
inline bool is_builtin_reference(std::string_view ref) { return ref.starts_with(kBuiltinPrefix); }

// Parses effect JSON. `file` labels the messages (the game-relative path). `game_folder`
// resolves "extends" references to other effect files (empty: only built-ins).
EffectParseResult parse_effect(std::string_view text, std::string_view file, const std::filesystem::path& game_folder);

// A reference as components write it: "builtin:fire" or a game-relative file such as
// "effects/campfire.json" (read and parsed, "extends" followed).
EffectParseResult load_effect(const std::filesystem::path& game_folder, std::string_view reference);

// The inverse of parse_effect (the particle editor saves with it): JSON text that parse_effect
// reads back to the same description, without errors or warnings. Only the fields that differ
// from the defaults are written, so the file stays short and readable; never an "extends" (the
// effect is written whole). Custom textures are written by path. Emitter names must be unique
// and not empty: in a file, an emitter named like an earlier one patches it.
std::string write_effect(const EffectDesc& desc);

// Copy of `desc` with every emitter's `loop` forced (the particles component's "loop"
// override). Forcing a loop off also makes bursts that repeat forever (cycles 0) run once.
EffectDesc with_loop_override(const EffectDesc& desc, bool loop);

}  // namespace engine::fx
