#pragma once

// Internal (include from .cpp files only: it pulls in nlohmann/json through core/JsonUtil.h).
// JSON value -> anim::AnimationGraph, for inline definitions in a scene's animator component
// (scene/SceneJson.cpp). Files and text: animation/AnimationGraphFile.h. The format is
// documented in docs/animation.md.

#include <memory>
#include <string_view>

#include "animation/AnimationGraph.h"
#include "animation/AnimationGraphFile.h"
#include "animation/IkRig.h"
#include "animation/RootMotion.h"
#include "core/JsonUtil.h"

namespace engine::anim {

// Parses a definition object. `path` prefixes the messages (a key path).
// Returns null (with an error in `diag`) when the value cannot be used at all.
std::shared_ptr<const AnimationGraph> parse_animation_graph(const json::Value& value, std::string_view path,
                                                            json::Diagnostics& diag);

// The animator's "root_motion" value: true / false, a bone name, or { "enabled", "bone",
// "vertical", "rotation" }. Returns false (root motion off) for an unusable value.
bool parse_root_motion(const json::Value& value, std::string_view path, json::Diagnostics& diag, RootMotionConfig& out);

// The animator's "ik" object (chains, pelvis, max_step, smoothing, foot_alignment, feet, look_at).
bool parse_ik(const json::Value& value, std::string_view path, json::Diagnostics& diag, IkDesc& out);

}  // namespace engine::anim
