#pragma once

// The game UI of one frame as plain draw commands (no ImGui or GPU types): what the Lua
// `ui.*` API (engine/ui/UiContext.h) produced and the renderer draws over the game image
// (DebugOverlay::build_game_ui). Coordinates are points inside the game's viewport, origin
// at its top-left corner. Colors are sRGB in [0, 1] with straight alpha.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace engine::ui {

struct Color {
    float r = 1.0f, g = 1.0f, b = 1.0f, a = 1.0f;
};

struct Rect {
    float x = 0.0f, y = 0.0f, w = 0.0f, h = 0.0f;
    bool contains(float px, float py) const { return px >= x && py >= y && px < x + w && py < y + h; }
};

// Where text sits in its rectangle, per axis: 0 start, 0.5 centre, 1 end.
struct TextAlign {
    float x = 0.0f, y = 0.0f;
};

enum class CmdType : std::uint8_t {
    Rect,      // rounded rectangle: fill (vertical gradient to fill2 when fill2.a >= 0), border, drop shadow
    Text,      // text in `rect` (w = 0: rect.x, rect.y is the point the text is aligned to)
    Image,     // an image of the game (path in the string buffer), tinted by `fill`, rounded by `radius`
    Circle,    // circle inscribed in `rect`: fill, border
    Pie,       // filled pie inscribed in `rect`, clockwise from 12 o'clock, `amount` of a turn (0..1)
    PushClip,  // clip what follows to `rect` (intersected with the current clip)
    PopClip,
};

struct DrawCmd {
    CmdType type = CmdType::Rect;
    Rect rect;
    Color fill;
    Color fill2{0.0f, 0.0f, 0.0f, -1.0f};  // gradient bottom colour; a < 0 = flat fill
    Color border{0.0f, 0.0f, 0.0f, 0.0f};
    float border_width = 0.0f;
    float radius = 0.0f;        // corner radius (Rect, Image)
    float shadow = 0.0f;        // Rect: soft drop shadow size; Text: shadow offset (0 = none)
    Color shadow_color{0.0f, 0.0f, 0.0f, 0.5f};
    float amount = 1.0f;        // Pie: fraction of a turn
    // Text and Image: a range of UiFrame::strings (the text, or the image's game-relative path).
    std::uint32_t str_begin = 0, str_size = 0;
    std::uint8_t font = 0;      // index into the font names the context was given
    float font_size = 16.0f;    // points
    TextAlign align;
    float wrap = 0.0f;          // Text: wrap width in points (0 = no wrapping)
    float outline = 0.0f;       // Text: outline thickness in points (shadow_color), 0 = none
};

struct UiFrame {
    std::vector<DrawCmd> cmds;
    std::string strings;
    float view_width = 0.0f, view_height = 0.0f;  // points
    float scale = 1.0f;                           // points per UI unit (1280x720 reference)

    std::string_view str(const DrawCmd& c) const { return std::string_view(strings).substr(c.str_begin, c.str_size); }
    bool empty() const { return cmds.empty(); }
    void clear() {  // keeps capacity
        cmds.clear();
        strings.clear();
    }
};

}  // namespace engine::ui
