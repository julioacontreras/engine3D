#pragma once

// Internal (include from .cpp files only: it pulls in nlohmann/json through core/JsonUtil.h).
// JSON value -> anim::AnimationGraph, for inline definitions in a scene's animator component
// (scene/SceneJson.cpp). Files and text: animation/AnimationGraphFile.h. The format is
// documented in docs/animation.md.

#include <memory>
#include <string_view>

#include "animation/AnimationGraph.h"
#include "animation/AnimationGraphFile.h"
#include "core/JsonUtil.h"

namespace engine::anim {

// Parses a definition object. `path` prefixes the messages (a key path).
// Returns null (with an error in `diag`) when the value cannot be used at all.
std::shared_ptr<const AnimationGraph> parse_animation_graph(const json::Value& value, std::string_view path,
                                                            json::Diagnostics& diag);

}  // namespace engine::anim
