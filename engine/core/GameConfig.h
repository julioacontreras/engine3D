#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

// The subset of a game's game.json the engine reads in Phase 1:
//
//   {
//     "name": "Hello",
//     "window": { "title": "Hello", "width": 1280, "height": 720 },
//     "preview_model": "assets/WaterBottle/WaterBottle.glb",
//     "environment": "assets/environment/studio_small_09_1k.hdr",
//     "environment_rotation": 90,
//     "camera": { "position": [0, 1, 3], "target": [0, 0, 0], "exposure": 0.0 }
//   }
//
// TEMPORARY keys (Phase 2-3), removed when Phase 4 brings scenes:
// - "preview_model": a glTF file, relative to the game folder, that the renderer shows.
// - "environment": an equirectangular Radiance .hdr file, relative to the game folder,
//   used for image-based lighting and the background. Without it the renderer uses a
//   built-in neutral sky gradient.
// - "environment_rotation": rotation of the environment about +Y in degrees (default 0),
//   to place its sun; lighting, reflections and background rotate together.
// - "camera": the initial camera. "position" and "target" are world-space [x, y, z]
//   arrays and must be given together; "exposure" is an exposure offset in EV stops
//   (default 0). Without it the camera frames the preview model.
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
    std::string environment;    // temporary, see above; empty = none
    float environment_rotation_degrees = 0.0f;  // temporary, see above

    struct Camera {
        std::array<float, 3> position{0.0f, 0.0f, 0.0f};
        std::array<float, 3> target{0.0f, 0.0f, 0.0f};
    };
    std::optional<Camera> camera;       // temporary, see above
    std::optional<float> exposure_ev;   // temporary: camera.exposure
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
