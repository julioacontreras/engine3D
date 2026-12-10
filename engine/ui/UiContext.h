#pragma once

// Immediate-mode game UI (the Lua `ui.*` API, engine/scripting/README.md "Game UI"). Scripts
// describe the UI every frame from on_update; nothing is created or destroyed. Each call
// places an element, records its draw commands into the frame's UiFrame and, for buttons,
// sliders and toggles, answers from this frame's input (clicked, new value).
//
// Units. Sizes and offsets are UI units of a 1280 x 720 reference screen, scaled uniformly
// to the game's viewport (scale = min(width / 1280, height / 720) points per unit), so a
// layout keeps its proportions at any resolution; anchors stick elements to the edges of
// their parent (the viewport, or a group).
//
// Placement. An element has an anchor in its parent ("top_left" ... "bottom_right", or
// "center"): the anchor point of the element sits on the same point of the parent, moved
// by (x, y). Inside a group with a layout ("vertical", "horizontal", "grid") elements
// without x and y are placed one after another instead, and in a vertical layout an
// element without w fills the group's width.
//
// Input. The element on top under the mouse (the last one placed) is hovered; a button is
// clicked when the mouse button goes down and up on it. A group with `modal` takes all
// input: elements outside it are not hovered while it is shown. Groups with `menu` take
// part in keyboard and gamepad navigation: the arrow keys, Tab, the d-pad and the left
// stick move the focus between their buttons, sliders and toggles; Enter, Space or the
// gamepad's south button activates, left and right change a focused slider. Mouse input is
// ignored while the mouse is captured (mouse look).
//
// Hover and keyboard activation act with one frame of delay (the topmost element under
// the mouse is only known once the whole frame is placed); clicks and drags do not.
// Nothing here allocates in steady state except the first frame an element id is seen.

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "ui/UiFrame.h"

namespace engine {
class Input;
}

namespace engine::ui {

inline constexpr float kReferenceWidth = 1280.0f;
inline constexpr float kReferenceHeight = 720.0f;

enum class Layout : std::uint8_t { None, Vertical, Horizontal, Grid };

// Placement of any element (UI units).
struct Box {
    std::string_view id;  // optional: tells apart elements with the same text
    std::optional<float> x, y, w, h;
    float anchor_x = 0.0f, anchor_y = 0.0f;  // 0 left/top, 0.5 centre, 1 right/bottom
    float alpha = 1.0f;
};

// Colors and sizes elements use when a call does not give its own (ui.set_theme).
struct Theme {
    Color text{0.95f, 0.93f, 0.88f, 1.0f};
    Color text_dim{0.70f, 0.68f, 0.62f, 1.0f};
    Color accent{0.96f, 0.76f, 0.32f, 1.0f};
    Color panel{0.07f, 0.08f, 0.10f, 0.82f};
    Color panel2{0.03f, 0.03f, 0.05f, 0.88f};  // gradient bottom
    Color panel_border{0.55f, 0.45f, 0.28f, 0.85f};
    Color button{0.16f, 0.15f, 0.17f, 0.92f};
    Color button2{0.08f, 0.08f, 0.10f, 0.92f};
    Color button_hover{0.27f, 0.24f, 0.20f, 0.95f};
    Color button_border{0.50f, 0.42f, 0.27f, 0.9f};
    Color focus{1.0f, 0.82f, 0.40f, 1.0f};
    Color disabled{0.45f, 0.45f, 0.45f, 1.0f};
    Color bar_back{0.02f, 0.02f, 0.03f, 0.75f};
    Color shadow{0.0f, 0.0f, 0.0f, 0.55f};
    float radius = 8.0f;
    float border = 1.5f;
    float text_size = 18.0f;
    std::uint8_t font = 0;        // body text
    std::uint8_t title_font = 0;  // group titles
};

struct PanelSpec {
    Box box;
    std::optional<Color> fill, fill2, border;
    std::optional<float> border_width, radius;
    float shadow = 0.0f;  // drop shadow size (units)
    std::string_view image;  // optional background image
    bool block = true;       // takes the mouse (elements below are not hovered)
};

struct GroupSpec {
    PanelSpec panel;
    bool background = false;  // draw `panel` (fill, border, image) behind the children
    Layout layout = Layout::None;
    float spacing = 8.0f;     // units between laid-out children
    float padding = 0.0f;     // units inside the edges
    int columns = 1;          // Grid
    bool menu = false;        // children take part in keyboard / gamepad navigation
    bool modal = false;
    bool clip = false;        // children are cut at the group's edges
    std::string_view title;   // drawn at the top of the panel (title_size units)
    float title_size = 24.0f;
};

struct TextSpec {
    Box box;
    std::string_view text;
    std::optional<std::uint8_t> font;
    std::optional<float> size;
    std::optional<Color> color;
    std::optional<TextAlign> align;  // default: from the anchor (top_right anchors align right)
    bool shadow = true;
    float outline = 0.0f;
    bool wrap = false;  // wrap at the box width (needs w)
};

struct BarSpec {
    Box box;
    float value = 1.0f;  // 0..1
    std::optional<Color> color, color2, back, border;
    std::string_view label;
    std::optional<float> label_size;
    std::optional<float> radius;
    bool smooth = true;  // the fill eases toward the value, and a lighter trail shows what was lost
    int segments = 0;    // thin separators (for example per 10 % of health)
};

enum class ButtonStyle : std::uint8_t { Normal, Text, Icon, Tab };

struct ButtonSpec {
    Box box;
    std::string_view text;
    std::string_view icon;  // image path
    std::optional<float> icon_size;
    std::optional<std::uint8_t> font;
    std::optional<float> size;  // text size
    ButtonStyle style = ButtonStyle::Normal;
    std::optional<TextAlign> align;
    std::optional<Color> color, text_color, border;
    std::optional<float> radius;
    bool circle = false;
    bool disabled = false;
    bool selected = false;
    std::string_view hotkey;  // small label in the bottom-right corner
    float cooldown = 0.0f;    // 0..1: a dark sweep over the button (it stays clickable)
    std::string_view cooldown_text;
    std::string_view caption;  // small text under an icon
};

struct SliderSpec {
    Box box;
    std::string_view label;
    float value = 0.0f, min = 0.0f, max = 1.0f, step = 0.0f;
    std::string_view display;  // text shown for the value; empty = the number
    std::optional<Color> color;
};

struct ToggleSpec {
    Box box;
    std::string_view label;
    bool value = false;
};

struct ImageSpec {
    Box box;
    std::string_view src;
    std::optional<Color> tint;
    float radius = 0.0f;
    bool circle = false;
    std::optional<Color> border;
    float border_width = 0.0f;
};

struct CircleSpec {
    Box box;
    std::optional<Color> fill, border;
    float border_width = 0.0f;
};

struct Interaction {
    bool hovered = false;
    bool held = false;
    bool clicked = false;
    bool focused = false;
};

class UiContext {
public:
    // Font names the `font` fields refer to (index = DrawCmd::font). Index 0 is the default.
    void set_fonts(std::vector<std::string> names) { fonts_ = std::move(names); }
    // Index of a font name, or nullopt.
    std::optional<std::uint8_t> font_index(std::string_view name) const;
    Theme& theme() { return theme_; }

    // `input` may be null (no interaction). Sizes in points; `dt` in seconds (animations).
    void begin_frame(const Input* input, bool mouse_captured, float view_width, float view_height, float dt);
    // Closes groups left open, resolves navigation for the next frame.
    void end_frame();
    // Forgets focus and per-element state (a new scene).
    void reset();
    const UiFrame& frame() const { return frame_; }

    void begin_group(const GroupSpec& spec);
    bool end_group();  // false: no group was open
    void panel(const PanelSpec& spec);
    void text(const TextSpec& spec);
    void bar(const BarSpec& spec);
    Interaction button(const ButtonSpec& spec);
    float slider(const SliderSpec& spec, bool& changed);
    bool toggle(const ToggleSpec& spec, bool& changed);
    void image(const ImageSpec& spec);
    void circle(const CircleSpec& spec);

    // Whether the mouse is over the UI (an element that takes the mouse), as of the last
    // complete frame or anything placed so far in this one. Games skip their own clicks then.
    bool mouse_over() const { return mouse_over_prev_ || mouse_over_now_; }
    // The viewport in UI units (1280 x 720 when the window has that aspect ratio).
    float width_units() const { return scale_ > 0.0f ? view_w_ / scale_ : kReferenceWidth; }
    float height_units() const { return scale_ > 0.0f ? view_h_ / scale_ : kReferenceHeight; }
    float scale() const { return scale_; }
    bool navigating() const { return nav_active_; }

private:
    struct Group {
        Rect rect;   // outer
        Rect inner;  // minus padding
        Layout layout = Layout::None;
        float spacing = 0.0f;
        int columns = 1;
        int index = 0;        // children laid out so far
        float cursor = 0.0f;  // points along the layout axis
        float row_extent = 0.0f;
        float alpha = 1.0f;
        bool menu = false;
        bool modal = false;
        bool clip = false;
        std::uint32_t id = 0;
    };
    struct Focusable {
        std::uint32_t id;
        Rect rect;
        bool slider;
    };
    struct ElementState {
        float shown = -1.0f;  // smoothed bar value
        float trail = -1.0f;
        float hover = 0.0f;   // 0..1 hover animation
        std::uint64_t seen = 0;
    };

    Rect place(const Box& box, float default_w, float default_h);
    std::uint32_t make_id(const Box& box, std::string_view text);
    Interaction interact(std::uint32_t id, const Rect& r, bool focusable, bool disabled, bool slider = false);
    ElementState& state(std::uint32_t id);
    float group_alpha() const { return groups_.empty() ? 1.0f : groups_.back().alpha; }
    bool in_menu() const;
    bool in_modal() const;
    bool input_allowed() const;  // not shadowed by a modal group of the previous frame

    std::uint32_t add_string(std::string_view s, std::uint32_t& size);
    void draw_rect(const Rect& r, Color fill, Color fill2, Color border, float border_width, float radius,
                   float shadow, float alpha);
    void draw_text(const Rect& r, std::string_view s, std::uint8_t font, float size, Color color, TextAlign align,
                   float alpha, bool shadow, float outline = 0.0f, float wrap = 0.0f);
    void draw_image(const Rect& r, std::string_view path, Color tint, float radius, float alpha);
    void draw_circle(const Rect& r, Color fill, Color border, float border_width, float alpha);
    void draw_pie(const Rect& r, float amount, Color fill, float alpha);
    void push_clip(const Rect& r);
    void pop_clip();

    std::vector<std::string> fonts_;
    Theme theme_;
    UiFrame frame_;
    std::vector<Group> groups_;
    float view_w_ = kReferenceWidth, view_h_ = kReferenceHeight, scale_ = 1.0f;
    std::uint64_t frame_number_ = 0;
    float dt_ = 0.0f;

    // Input of this frame.
    const Input* input_ = nullptr;
    bool mouse_valid_ = false;
    float mouse_x_ = 0.0f, mouse_y_ = 0.0f;
    bool mouse_pressed_ = false, mouse_down_ = false, mouse_released_ = false;

    // Hover: the topmost element under the mouse, decided at the end of the previous frame.
    std::uint32_t hover_prev_ = 0, hover_now_ = 0;
    bool mouse_over_prev_ = false, mouse_over_now_ = false;
    std::uint32_t active_ = 0;  // mouse went down on it, not released yet
    bool modal_prev_ = false, modal_now_ = false;

    // Navigation.
    std::vector<Focusable> focusables_;
    std::vector<std::uint32_t> used_ids_;
    std::uint32_t focus_ = 0;
    std::uint32_t activate_ = 0;  // activated by keyboard / gamepad at the end of the previous frame
    int nav_step_ = 0;            // slider change requested at the end of the previous frame (-1, 0, 1)
    std::uint32_t nav_step_target_ = 0;
    bool nav_active_ = false;     // a menu is shown
    float stick_repeat_ = 0.0f;
    int stick_dir_ = -1;
    float last_mouse_x_ = -1.0f, last_mouse_y_ = -1.0f;

    std::unordered_map<std::uint32_t, ElementState> states_;
    std::uint32_t anon_counter_ = 0;
};

}  // namespace engine::ui
