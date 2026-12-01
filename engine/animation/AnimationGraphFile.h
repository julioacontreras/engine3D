#pragma once

// Animation state machine files (Phase 8): text or a game-relative file ("animations/fox.json")
// -> anim::AnimationGraph. The format is documented in docs/animation.md. Pure functions (no
// asset manager, no GPU): the asset manager runs load_animation_graph on a worker thread.
//
// Problems are reported like the scene loader does: "<file>: <key path>: <what is wrong>;
// <what was done instead>". A bad state, transition or condition is skipped with an error;
// the graph is unusable (null) only when the file cannot be read, is not JSON, is not an
// object or has no valid state.

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "animation/AnimationGraph.h"

namespace engine::anim {

struct GraphParseResult {
    std::shared_ptr<const AnimationGraph> graph;  // null after a fatal error
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
    bool ok() const { return graph != nullptr; }
};

// Parses a definition file's text; `file` (game-relative) prefixes the messages.
GraphParseResult parse_animation_graph_text(std::string_view text, std::string_view file);

// Reads and parses a game-relative file such as "animations/fox.json".
GraphParseResult load_animation_graph(const std::filesystem::path& game_folder, std::string_view relative);

}  // namespace engine::anim
