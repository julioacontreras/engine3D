#pragma once

#include <filesystem>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "audio/AudioTypes.h"  // plain data

namespace engine {

// A game's main.json (the game folder's manifest):
//
//   {
//     "name": "Hello",
//     "start_scene": "scenes/main.json",
//     "window": { "title": "Hello", "width": 1280, "height": 720 },
//     "render": { "anti_aliasing": "taa", "render_scale": 0.67, "vsync": true, "show_debug_overlay": true }
//   }
//
// - "name": the game's name; also the window title when "window.title" is missing.
// - "start_scene": the scene loaded at startup, relative to the game folder. Without it
//   the engine starts with an empty scene (and says so in the log).
// - "window": initial window title and size in points (width and height together).
// - "render": "anti_aliasing" is "taa" (default), "upscaler" (temporal upscaling, MetalFX
//   on macOS) or "off"; "render_scale" is the internal resolution fraction used with the
//   upscaler, in [0.34, 1] (default 0.67); "vsync" (default true); "show_debug_overlay" (default true)
//   is whether the debug overlay (stats windows) is visible at start; F1 toggles it, and the
//   game HUD (hud.text) is drawn either way. "present_rate" is "auto" (default), "display" or a
//   number of Hz; "taa_render_scale" in [0.5, 1] renders below native resolution with TAA
//   reconstructing the full image (default 1). "quality" is "low", "medium" (default) or
//   "high" (engine/rendering/RenderQuality.h); the other "render" values win over its settings.
// - "ui": the game UI's assets (Lua ui.*, engine/scripting/README.md "Game UI"):
//     "ui": { "fonts": { "title": { "file": "assets/fonts/Title.ttf", "sizes": [32, 72] },
//                        "body": "assets/fonts/Body.ttf" },
//             "images": "assets/ui" }
//   "fonts" names TrueType fonts for the `font` fields of ui.* calls ("default" and "bold", the
//   engine's Inter, are always there); each is baked at its "sizes" in points (default 16, 26,
//   42); text of other sizes uses the nearest, scaled. "images" is a folder (or a list of
//   folders) of PNG and JPEG images, loaded at startup, that ui.image and the icons of buttons
//   name by their path in the game ("assets/ui/sword.png"). Without "ui", ui.* still draws,
//   with the debug overlay's font.
// - "quit_on_escape" (default true): Escape quits the game, for quick tests. Games with a pause
//   menu on Escape set it to false and quit with game.quit().
// - "audio": linear volumes of the mixer buses "master", "music", "sfx" and "ambient" in [0, 4]
//   (default 1; scripts change them with audio.set_bus_volume), and "voices", how many sounds
//   can play at once, in [8, 256] (default 64; the pool is allocated at startup).
//
// Every key is optional. Bad values and unknown keys produce warnings and fall back to
// the defaults; only a document that is not valid JSON (or not an object) is an error.
// The ENGINE_AA, ENGINE_RENDER_SCALE, ENGINE_VSYNC and ENGINE_DEBUG_OVERLAY environment variables still
// override the render settings during development (see engine/rendering/README.md).
//
// The Phase 2-3 keys "preview_model", "environment", "environment_rotation" and "camera"
// were removed in Phase 4: scenes provide models, the environment and the camera
// (docs/scene-format.md). They produce a warning that says so.
struct GameConfig {
    static constexpr std::int32_t kMinWindowSize = 64;
    static constexpr std::int32_t kMaxWindowSize = 16384;
    static constexpr float kMinRenderScale = 0.34f;

    enum class AntiAliasing : std::uint8_t { Default, Taa, Upscaler, Off };

    std::string name = "Untitled";
    std::string window_title = "Engine";
    std::int32_t window_width = 1280;   // logical points, not pixels
    std::int32_t window_height = 720;
    std::string start_scene;            // relative to the game folder; empty = none

    AntiAliasing anti_aliasing = AntiAliasing::Default;  // Default = the renderer's choice
    // Render quality preset (engine/rendering/RenderQuality.h); Default = medium.
    enum class Quality : std::uint8_t { Default, Low, Medium, High };
    Quality quality = Quality::Default;
    std::optional<float> render_scale;                    // empty = the renderer's default
    // Level-of-detail bias: log2 of the screen-space error threshold in pixels (0 = 1 px,
    // +1 = coarser levels at half the distance). "render": { "lod_bias": 0.5 }, in [-4, 6];
    // empty = the render quality's (-0.5 in medium).
    std::optional<float> lod_bias;
    // Dithered cross-fade between levels of detail (engine/rendering/LodCrossFade.h); empty =
    // the render quality's (on in medium and high). "render": { "lod_crossfade": false }.
    std::optional<bool> lod_crossfade;
    // Present rate with vsync: Auto (default) drops to a steady divisor of the display rate
    // (120 -> 60 Hz) while the GPU cannot hold it; Display presents at every refresh; Fixed
    // presents at present_fixed_hz (the display rate divided down to at most that).
    // "render": { "present_rate": "auto" | "display" | 60 }.
    enum class PresentRate : std::uint8_t { Default, Auto, Display, Fixed };
    PresentRate present_rate = PresentRate::Default;
    double present_fixed_hz = 60.0;
    // Internal resolution fraction for native TAA (TAA reconstructs to full resolution),
    // in [0.5, 1]; empty = the renderer's default (1). "render": { "taa_render_scale": 0.8 }.
    std::optional<float> taa_render_scale;
    bool vsync = true;
    bool show_debug_overlay = true;
    audio::AudioSettings audio;  // "audio"

    // "ui" (game UI assets).
    struct UiFont {
        std::string name;
        std::string file;         // relative to the game folder
        std::vector<float> sizes;  // points; empty = the default sizes
    };
    bool ui = false;  // the "ui" section is present: the default fonts are baked for the game UI
    std::vector<UiFont> ui_fonts;
    std::vector<std::string> ui_image_folders;  // relative to the game folder
    bool quit_on_escape = true;
};

struct GameConfigResult {
    GameConfig config;
    bool name_from_file = false;
    bool title_from_file = false;
    bool size_from_file = false;
    std::vector<std::string> warnings;  // "key.path: problem" for bad values and unknown keys
    std::string error;                  // non-empty: the document was not usable ("line L, column C: ...")
    bool ok() const { return error.empty(); }
};

// Parses the text of a main.json. On an error, config holds the defaults.
GameConfigResult parse_game_config(std::string_view json);

// The manifest of a simulation folder: main.json, or the old name game.json when only that exists
// (projects made before the rename). main.json when neither exists.
inline std::filesystem::path manifest_path(const std::filesystem::path& folder) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(folder / "main.json", ec) && std::filesystem::is_regular_file(folder / "game.json", ec)) {
        return folder / "game.json";
    }
    return folder / "main.json";
}

}  // namespace engine
