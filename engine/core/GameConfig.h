#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

// The subset of a game's game.json the engine reads in Phase 1:
//
//   {
//     "name": "Hello",
//     "window": { "title": "Hello", "width": 1280, "height": 720 },
//     "preview_model": "assets/WaterBottle/WaterBottle.glb"
//   }
//
// "preview_model" is TEMPORARY (Phase 2-3): a glTF file, relative to the game folder,
// that the renderer shows until Phase 4 brings scenes. It will be removed then.
//
// Other keys (start scene, settings) are accepted and ignored until Phase 4 brings
// the real scene/serialization layer. If "window.title" is missing the game name is
// used as the title.
struct GameConfig {
    static constexpr std::int32_t kMinWindowSize = 64;
    static constexpr std::int32_t kMaxWindowSize = 16384;

    std::string name = "Untitled";
    std::string window_title = "Engine";
    std::int32_t window_width = 1280;   // logical points, not pixels
    std::int32_t window_height = 720;
    std::string preview_model;  // temporary, see above; empty = none
};

struct GameConfigResult {
    GameConfig config;
    bool name_from_file = false;
    bool title_from_file = false;
    bool size_from_file = false;
    std::vector<std::string> warnings;  // bad values that fell back to defaults
    std::string error;                  // non-empty: the document was not valid JSON
    bool ok() const { return error.empty(); }
};

// Parses the text of a game.json. On a syntax error, config holds the defaults and
// error says where parsing stopped.
GameConfigResult parse_game_config(std::string_view json);

}  // namespace engine
