#pragma once

#include <string>
#include <string_view>

#include <imgui.h>

// Look of the editor: the light theme, the fonts, small vector icons (drawn with the draw
// list, so there is no icon font to ship) and a few widgets shared by the panels.
// Sizes are in points (the overlay bakes its fonts at the display's pixel density).
namespace engine::editor::ui {

struct Theme {
    ImU32 background = IM_COL32(240, 240, 242, 255);  // the window behind the panels
    ImU32 panel = IM_COL32(255, 255, 255, 255);
    ImU32 text = IM_COL32(24, 24, 27, 255);
    ImU32 muted = IM_COL32(113, 113, 122, 255);
    ImU32 faint = IM_COL32(161, 161, 170, 255);
    ImU32 bubble = IM_COL32(244, 244, 245, 255);
    ImU32 border = IM_COL32(228, 228, 231, 255);
    ImU32 hover = IM_COL32(244, 244, 245, 255);
    ImU32 selected = IM_COL32(236, 236, 238, 255);
    ImU32 accent = IM_COL32(37, 99, 235, 255);
    ImU32 send_active = IM_COL32(39, 39, 42, 255);
    ImU32 send_idle = IM_COL32(190, 190, 196, 255);
    ImU32 error_bg = IM_COL32(254, 242, 242, 255);
    ImU32 error_text = IM_COL32(185, 28, 28, 255);
    ImU32 code_bg = IM_COL32(244, 244, 245, 255);
    ImU32 ok = IM_COL32(22, 163, 74, 255);
};
const Theme& theme();

// Fonts 2 and 3 of the overlay's atlas (Inter regular and semibold). Call once the context exists.
void init_fonts();
ImFont* regular();
ImFont* semibold();
// ImGui style for the secondary windows (light, rounded).
void apply_style();

// Pixels per point of the display (the atlas is baked at this density).
float display_scale();
// Pushes `font` at `points` (the atlas holds it at 15 points; other sizes are scaled from that).
void push_font(ImFont* font, float points);
void pop_font();

enum class Icon { Chat, History, NewChat, Plus, ArrowUp, Stop, ChevronRight, ChevronDown, Game, Document, Code, Close, Folder, File, Menu, Check, Reload, Image, Copy, Trash, Sparkle, Cube };
void draw_icon(ImDrawList* dl, Icon icon, ImVec2 center, float size, ImU32 color, float thickness = 1.6f);
// A square icon button; returns true when clicked. `size` is the hit box, `icon_size` the icon.
bool icon_button(const char* id, Icon icon, float size, float icon_size, ImU32 color, float rounding = 8.0f);
// A rounded toggle button with a text label, 30 points high (the drawing windows' toolbars);
// returns true when clicked.
bool pill(const char* label, bool selected, bool enabled = true);

// Fills the corners of a rectangle outside a rounded rectangle of the same size with `color`:
// makes a rounded window out of a square image (the game) drawn underneath.
void corner_masks(ImDrawList* dl, ImVec2 min, ImVec2 max, float radius, ImU32 color, bool top, bool bottom);

// "Claude Opus 5.5" from a model id such as "claude-opus-5-5-20260101"; the id itself otherwise.
std::string pretty_model_name(std::string_view id);
// "just now", "5 min ago", "3 h ago", "2 days ago".
std::string time_ago(long long seconds_ago);

}  // namespace engine::editor::ui
