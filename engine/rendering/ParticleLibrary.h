#pragma once

// Built-in effect library (Phase 6c; README "Particles"): reference descriptions that work
// with the built-in textures. Plain data (rendering/ParticleEffect.h), no GPU code: the
// effect file loader can start from one of these ("base": "fire") and a game can register
// them by name. Names: fire, smoke, rain, snow, sparks, dust_motes, magic_orb, magic_impact,
// fracture, fracture_wood.

#include <optional>
#include <span>
#include <string_view>

#include "rendering/ParticleEffect.h"

namespace engine::fx {

std::span<const std::string_view> builtin_effect_names();
// The named effect, or nothing for an unknown name.
std::optional<EffectDesc> builtin_effect(std::string_view name);

}  // namespace engine::fx
