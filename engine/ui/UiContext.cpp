#include "ui/UiContext.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "platform/Input.h"

namespace engine::ui {
namespace {

constexpr std::uint32_t kFnvOffset = 2166136261u;
constexpr std::uint32_t kFnvPrime = 16777619u;

std::uint32_t fnv(std::uint32_t h, std::string_view s) {
    for (char c : s) h = (h ^ static_cast<std::uint8_t>(c)) * kFnvPrime;
    return h;
}

std::uint32_t fnv(std::uint32_t h, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) h = (h ^ ((v >> (8 * i)) & 0xFFu)) * kFnvPrime;
    return h;
}

Color mix(Color a, Color b, float t) {
    return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t, a.a + (b.a - a.a) * t};
}

Color scaled(Color c, float k) { return {c.r * k, c.g * k, c.b * k, c.a}; }

Color with_alpha(Color c, float a) { return {c.r, c.g, c.b, c.a * a}; }

Color lighter(Color c, float t) { return mix(c, Color{1.0f, 1.0f, 1.0f, c.a}, t); }

bool any_gamepad_pressed(const Input& in, GamepadButton b) {
    for (std::uint32_t s = 0; s < kMaxGamepads; ++s) {
        if (in.gamepad_connected(s) && in.gamepad_pressed(s, b)) return true;
    }
    return false;
}

float any_gamepad_axis(const Input& in, GamepadAxis a) {
    float best = 0.0f;
    for (std::uint32_t s = 0; s < kMaxGamepads; ++s) {
        if (!in.gamepad_connected(s)) continue;
        const float v = in.gamepad_axis(s, a);
        if (std::fabs(v) > std::fabs(best)) best = v;
    }
    return best;
}

Rect inset(Rect r, float d) { return {r.x + d, r.y + d, std::max(0.0f, r.w - 2 * d), std::max(0.0f, r.h - 2 * d)}; }

}  // namespace

std::optional<std::uint8_t> UiContext::font_index(std::string_view name) const {
    for (std::size_t i = 0; i < fonts_.size() && i < 255; ++i) {
        if (fonts_[i] == name) return static_cast<std::uint8_t>(i);
    }
    return std::nullopt;
}

void UiContext::reset() {
    states_.clear();
    focus_ = activate_ = nav_step_target_ = 0;
    nav_step_ = 0;
    hover_prev_ = hover_now_ = active_ = 0;
    mouse_over_prev_ = mouse_over_now_ = modal_prev_ = modal_now_ = false;
}

void UiContext::begin_frame(const Input* input, bool mouse_captured, float view_width, float view_height, float dt) {
    ++frame_number_;
    frame_.clear();
    groups_.clear();
    focusables_.clear();
    used_ids_.clear();
    anon_counter_ = 0;
    dt_ = std::clamp(dt, 0.0f, 0.1f);
    view_w_ = std::max(view_width, 1.0f);
    view_h_ = std::max(view_height, 1.0f);
    scale_ = std::min(view_w_ / kReferenceWidth, view_h_ / kReferenceHeight);
    frame_.view_width = view_w_;
    frame_.view_height = view_h_;
    frame_.scale = scale_;

    input_ = input;
    mouse_valid_ = input != nullptr && !mouse_captured;
    mouse_pressed_ = mouse_down_ = mouse_released_ = false;
    if (input != nullptr) {
        const Vec2f p = input->mouse_position();
        mouse_x_ = p.x;
        mouse_y_ = p.y;
        mouse_pressed_ = input->mouse_pressed(MouseButton::Left);
        mouse_down_ = input->mouse_down(MouseButton::Left);
        mouse_released_ = input->mouse_released(MouseButton::Left);
    }
    if (!mouse_valid_) mouse_pressed_ = mouse_down_ = mouse_released_ = false;
}

std::uint32_t UiContext::make_id(const Box& box, std::string_view text) {
    std::uint32_t h = groups_.empty() ? kFnvOffset : groups_.back().id;
    if (!box.id.empty()) {
        h = fnv(fnv(h, "id:"), box.id);
    } else if (!text.empty()) {
        h = fnv(fnv(h, "text:"), text);
    } else {
        h = fnv(fnv(h, "anon:"), anon_counter_++);
    }
    // Two elements with the same text in one group: the second gets a different id.
    std::uint32_t unique = h == 0 ? 1 : h;
    for (std::uint32_t n = 1; std::find(used_ids_.begin(), used_ids_.end(), unique) != used_ids_.end(); ++n) {
        unique = fnv(h, n);
        if (unique == 0) unique = 1;
    }
    used_ids_.push_back(unique);
    return unique;
}

UiContext::ElementState& UiContext::state(std::uint32_t id) {
    ElementState& s = states_[id];
    s.seen = frame_number_;
    return s;
}

bool UiContext::in_menu() const {
    for (const Group& g : groups_) {
        if (g.menu) return true;
    }
    return false;
}

bool UiContext::in_modal() const {
    for (const Group& g : groups_) {
        if (g.modal) return true;
    }
    return false;
}

bool UiContext::input_allowed() const { return !modal_prev_ || in_modal(); }

Rect UiContext::place(const Box& box, float default_w, float default_h) {
    const Rect parent = groups_.empty() ? Rect{0.0f, 0.0f, view_w_, view_h_} : groups_.back().inner;
    Group* g = groups_.empty() ? nullptr : &groups_.back();
    const float s = scale_;
    const bool flow = g != nullptr && g->layout != Layout::None && !box.x && !box.y;
    float w = box.w ? *box.w * s : -1.0f;
    const float h = box.h ? *box.h * s : default_h * s;
    if (w < 0.0f) w = (flow && g->layout == Layout::Vertical) ? parent.w : default_w * s;

    Rect r{0.0f, 0.0f, w, h};
    if (flow) {
        switch (g->layout) {
            case Layout::Vertical:
                r.x = parent.x + (parent.w - w) * box.anchor_x;
                r.y = parent.y + g->cursor;
                g->cursor += h + g->spacing;
                break;
            case Layout::Horizontal:
                r.x = parent.x + g->cursor;
                r.y = parent.y + (parent.h - h) * box.anchor_y;
                g->cursor += w + g->spacing;
                break;
            case Layout::Grid: {
                const int columns = std::max(1, g->columns);
                const int col = g->index % columns;
                if (col == 0 && g->index > 0) {
                    g->cursor += g->row_extent + g->spacing;
                    g->row_extent = 0.0f;
                }
                r.x = parent.x + static_cast<float>(col) * (w + g->spacing);
                r.y = parent.y + g->cursor;
                g->row_extent = std::max(g->row_extent, h);
                break;
            }
            case Layout::None: break;
        }
        ++g->index;
    } else {
        const float px = parent.x + parent.w * box.anchor_x + box.x.value_or(0.0f) * s;
        const float py = parent.y + parent.h * box.anchor_y + box.y.value_or(0.0f) * s;
        r.x = px - w * box.anchor_x;
        r.y = py - h * box.anchor_y;
    }
    return r;
}

Interaction UiContext::interact(std::uint32_t id, const Rect& r, bool focusable, bool disabled, bool slider) {
    Interaction it;
    const bool allowed = input_allowed();
    const bool inside = mouse_valid_ && r.contains(mouse_x_, mouse_y_);
    if (inside && allowed) {
        hover_now_ = id;
        mouse_over_now_ = true;
    }
    if (disabled) return it;
    it.hovered = inside && allowed && hover_prev_ == id;
    if (it.hovered && mouse_pressed_) active_ = id;
    it.held = active_ == id && mouse_down_;
    if (active_ == id && mouse_released_ && inside && allowed) it.clicked = true;

    if (focusable && allowed && in_menu()) {
        focusables_.push_back({id, r, slider});
        const bool moved = std::fabs(mouse_x_ - last_mouse_x_) + std::fabs(mouse_y_ - last_mouse_y_) > 0.5f;
        if (it.hovered && (moved || mouse_pressed_)) focus_ = id;
        it.focused = nav_active_ && focus_ == id;
        if (activate_ == id) it.clicked = true;
    }
    return it;
}

std::uint32_t UiContext::add_string(std::string_view s, std::uint32_t& size) {
    constexpr std::size_t kMaxBytes = 64 * 1024;  // per frame: the buffer never grows past this
    const std::size_t room = frame_.strings.size() < kMaxBytes ? kMaxBytes - frame_.strings.size() : 0;
    const std::string_view kept = s.substr(0, std::min(s.size(), room));
    const auto begin = static_cast<std::uint32_t>(frame_.strings.size());
    frame_.strings.append(kept);
    size = static_cast<std::uint32_t>(kept.size());
    return begin;
}

void UiContext::draw_rect(const Rect& r, Color fill, Color fill2, Color border, float border_width, float radius,
                          float shadow, float alpha) {
    if (r.w <= 0.0f || r.h <= 0.0f) return;
    DrawCmd c;
    c.type = CmdType::Rect;
    c.rect = r;
    c.fill = with_alpha(fill, alpha);
    c.fill2 = fill2.a >= 0.0f ? with_alpha(fill2, alpha) : fill2;
    c.border = with_alpha(border, alpha);
    c.border_width = border_width * scale_;
    c.radius = radius * scale_;
    c.shadow = shadow * scale_;
    c.shadow_color = with_alpha(theme_.shadow, alpha);
    frame_.cmds.push_back(c);
}

void UiContext::draw_text(const Rect& r, std::string_view s, std::uint8_t font, float size, Color color,
                          TextAlign align, float alpha, bool shadow, float outline, float wrap) {
    if (s.empty() || color.a * alpha <= 0.0f) return;
    DrawCmd c;
    c.type = CmdType::Text;
    c.rect = r;
    c.fill = with_alpha(color, alpha);
    c.font = font;
    c.font_size = size * scale_;
    c.align = align;
    c.shadow = shadow ? std::max(1.0f, size * scale_ * 0.07f) : 0.0f;
    c.shadow_color = with_alpha(Color{0.0f, 0.0f, 0.0f, 0.75f}, alpha);
    c.outline = outline * scale_;
    c.wrap = wrap;
    c.str_begin = add_string(s, c.str_size);
    frame_.cmds.push_back(c);
}

void UiContext::draw_image(const Rect& r, std::string_view path, Color tint, float radius, float alpha) {
    if (path.empty() || r.w <= 0.0f || r.h <= 0.0f) return;
    DrawCmd c;
    c.type = CmdType::Image;
    c.rect = r;
    c.fill = with_alpha(tint, alpha);
    c.radius = radius;
    c.str_begin = add_string(path, c.str_size);
    frame_.cmds.push_back(c);
}

void UiContext::draw_circle(const Rect& r, Color fill, Color border, float border_width, float alpha) {
    DrawCmd c;
    c.type = CmdType::Circle;
    c.rect = r;
    c.fill = with_alpha(fill, alpha);
    c.border = with_alpha(border, alpha);
    c.border_width = border_width * scale_;
    frame_.cmds.push_back(c);
}

void UiContext::draw_pie(const Rect& r, float amount, Color fill, float alpha) {
    if (amount <= 0.0f) return;
    DrawCmd c;
    c.type = CmdType::Pie;
    c.rect = r;
    c.fill = with_alpha(fill, alpha);
    c.amount = std::min(amount, 1.0f);
    frame_.cmds.push_back(c);
}

void UiContext::push_clip(const Rect& r) {
    DrawCmd c;
    c.type = CmdType::PushClip;
    c.rect = r;
    frame_.cmds.push_back(c);
}

void UiContext::pop_clip() {
    DrawCmd c;
    c.type = CmdType::PopClip;
    frame_.cmds.push_back(c);
}

// ---- Elements ------------------------------------------------------------------------------

void UiContext::panel(const PanelSpec& spec) {
    const Rect r = place(spec.box, 200.0f, 100.0f);
    const float a = spec.box.alpha * group_alpha();
    if (spec.block) {
        const std::uint32_t id = make_id(spec.box, {});
        interact(id, r, false, false);
    }
    const Color fill = spec.fill.value_or(theme_.panel);
    const Color fill2 = spec.fill2 ? *spec.fill2 : (spec.fill ? Color{0, 0, 0, -1} : theme_.panel2);
    const float radius = spec.radius.value_or(theme_.radius);
    draw_rect(r, fill, fill2, spec.border.value_or(theme_.panel_border), spec.border_width.value_or(theme_.border),
              radius, spec.shadow, a);
    if (!spec.image.empty()) draw_image(inset(r, spec.border_width.value_or(theme_.border) * scale_), spec.image,
                                        Color{}, radius * scale_, a);
}

void UiContext::begin_group(const GroupSpec& spec) {
    const Rect r = place(spec.panel.box, 300.0f, 200.0f);
    const float alpha = spec.panel.box.alpha * group_alpha();
    if (spec.background) {
        if (spec.panel.block) {
            const std::uint32_t id = make_id(spec.panel.box, spec.title);
            interact(id, r, false, false);
        }
        const Color fill = spec.panel.fill.value_or(theme_.panel);
        const Color fill2 = spec.panel.fill2 ? *spec.panel.fill2 : (spec.panel.fill ? Color{0, 0, 0, -1} : theme_.panel2);
        const float radius = spec.panel.radius.value_or(theme_.radius);
        draw_rect(r, fill, fill2, spec.panel.border.value_or(theme_.panel_border),
                  spec.panel.border_width.value_or(theme_.border), radius, spec.panel.shadow, alpha);
        if (!spec.panel.image.empty()) draw_image(r, spec.panel.image, Color{}, radius * scale_, alpha);
    }
    Group g;
    g.rect = r;
    g.inner = inset(r, spec.padding * scale_);
    if (!spec.title.empty()) {
        const float th = spec.title_size * 1.7f * scale_;
        draw_text(Rect{g.inner.x, g.inner.y, g.inner.w, th}, spec.title, theme_.title_font, spec.title_size,
                  theme_.accent, TextAlign{0.5f, 0.5f}, alpha, true);
        g.inner.y += th;
        g.inner.h = std::max(0.0f, g.inner.h - th);
    }
    g.layout = spec.layout;
    g.spacing = spec.spacing * scale_;
    g.columns = spec.columns;
    g.alpha = alpha;
    g.menu = spec.menu;
    g.modal = spec.modal;
    g.clip = spec.clip;
    const std::uint32_t parent = groups_.empty() ? kFnvOffset : groups_.back().id;
    g.id = fnv(fnv(parent, "group:"), !spec.panel.box.id.empty() ? spec.panel.box.id : spec.title);
    if (spec.panel.box.id.empty() && spec.title.empty()) g.id = fnv(g.id, anon_counter_++);
    if (spec.modal) {
        modal_now_ = true;
        // A modal group takes the mouse everywhere: nothing under it is hovered.
        if (mouse_valid_) {
            hover_now_ = g.id;
            mouse_over_now_ = true;
        }
    }
    if (g.clip) push_clip(g.rect);
    groups_.push_back(g);
}

bool UiContext::end_group() {
    if (groups_.empty()) return false;
    if (groups_.back().clip) pop_clip();
    groups_.pop_back();
    return true;
}

void UiContext::text(const TextSpec& spec) {
    const float size = spec.size.value_or(theme_.text_size);
    const bool flowing = !groups_.empty() && groups_.back().layout != Layout::None && !spec.box.x && !spec.box.y;
    const Rect r = place(spec.box, 0.0f, flowing ? size * 1.35f : 0.0f);
    TextAlign align = spec.align.value_or(TextAlign{spec.box.anchor_x, spec.box.anchor_y});
    if (flowing && !spec.align) align = TextAlign{spec.box.anchor_x, 0.5f};
    const float a = spec.box.alpha * group_alpha();
    draw_text(r, spec.text, spec.font.value_or(theme_.font), size, spec.color.value_or(theme_.text), align, a,
              spec.shadow, spec.outline, spec.wrap ? r.w : 0.0f);
}

void UiContext::bar(const BarSpec& spec) {
    const Rect r = place(spec.box, 240.0f, 18.0f);
    const float a = spec.box.alpha * group_alpha();
    const std::uint32_t id = make_id(spec.box, spec.label);
    ElementState& st = state(id);
    const float v = std::clamp(std::isfinite(spec.value) ? spec.value : 0.0f, 0.0f, 1.0f);
    if (st.shown < 0.0f || !spec.smooth) {
        st.shown = st.trail = v;
    } else {
        st.shown += (v - st.shown) * std::min(1.0f, dt_ * 12.0f);
        if (v >= st.trail) {
            st.trail = v;
            st.hover = 0.0f;  // the trail's wait
        } else {
            st.hover += dt_;
            if (st.hover > 0.45f) st.trail = std::max(v, st.trail - dt_ * 0.6f);
        }
    }
    const Color color = spec.color.value_or(theme_.accent);
    const Color color2 = spec.color2.value_or(scaled(color, 0.55f));
    const float radius = spec.radius.value_or(std::min(theme_.radius, r.h / scale_ * 0.5f));
    draw_rect(r, spec.back.value_or(theme_.bar_back), Color{0, 0, 0, -1}, Color{0, 0, 0, 0}, 0.0f, radius, 0.0f, a);
    const Rect inner = inset(r, std::max(1.0f, 1.5f * scale_));
    const float inner_radius = std::max(0.0f, radius - 1.5f);
    if (st.trail > st.shown + 0.002f) {
        draw_rect(Rect{inner.x, inner.y, inner.w * st.trail, inner.h}, with_alpha(lighter(color, 0.55f), 0.8f),
                  Color{0, 0, 0, -1}, Color{0, 0, 0, 0}, 0.0f, inner_radius, 0.0f, a);
    }
    if (st.shown > 0.001f) {
        const Rect fill{inner.x, inner.y, inner.w * st.shown, inner.h};
        draw_rect(fill, lighter(color, 0.12f), color2, Color{0, 0, 0, 0}, 0.0f, inner_radius, 0.0f, a);
        // Gloss on the upper half.
        draw_rect(Rect{fill.x, fill.y, fill.w, fill.h * 0.45f}, Color{1, 1, 1, 0.22f}, Color{1, 1, 1, 0.02f},
                  Color{0, 0, 0, 0}, 0.0f, inner_radius, 0.0f, a);
    }
    for (int i = 1; i < spec.segments; ++i) {
        const float x = inner.x + inner.w * static_cast<float>(i) / static_cast<float>(spec.segments);
        draw_rect(Rect{x - 0.5f * scale_, inner.y, 1.0f * scale_, inner.h}, Color{0, 0, 0, 0.35f}, Color{0, 0, 0, -1},
                  Color{0, 0, 0, 0}, 0.0f, 0.0f, 0.0f, a);
    }
    if (const Color border = spec.border.value_or(Color{0, 0, 0, 0}); border.a > 0.0f) {
        draw_rect(r, Color{0, 0, 0, 0}, Color{0, 0, 0, -1}, border, theme_.border, radius, 0.0f, a);
    }
    if (!spec.label.empty()) {
        const float size = spec.label_size.value_or(std::max(10.0f, r.h / scale_ * 0.72f));
        draw_text(r, spec.label, theme_.font, size, theme_.text, TextAlign{0.5f, 0.5f}, a, true);
    }
}

Interaction UiContext::button(const ButtonSpec& spec) {
    const bool icon_style = spec.style == ButtonStyle::Icon;
    const float default_w = icon_style ? 64.0f : (spec.style == ButtonStyle::Tab ? 90.0f : 240.0f);
    const float default_h = icon_style ? 64.0f : (spec.style == ButtonStyle::Tab ? 30.0f : 46.0f);
    const Rect r = place(spec.box, default_w, default_h);
    const float a = spec.box.alpha * group_alpha() * (spec.disabled ? 0.55f : 1.0f);
    const std::uint32_t id = make_id(spec.box, !spec.text.empty() ? spec.text : spec.icon);
    const Interaction it = interact(id, r, true, spec.disabled);
    ElementState& st = state(id);
    const bool lit = it.hovered || it.focused;
    st.hover += ((lit ? 1.0f : 0.0f) - st.hover) * std::min(1.0f, dt_ * 14.0f);
    const float h = st.hover;

    const float text_size = spec.size.value_or(spec.style == ButtonStyle::Text ? 26.0f
                                               : spec.style == ButtonStyle::Tab ? 15.0f
                                                                                : theme_.text_size);
    const std::uint8_t font = spec.font.value_or(theme_.font);
    Color text_color = spec.text_color.value_or(theme_.text);
    if (spec.disabled) text_color = theme_.disabled;
    const float radius = spec.circle ? 0.0f : spec.radius.value_or(theme_.radius);
    const float press = it.held ? 0.85f : 1.0f;

    switch (spec.style) {
        case ButtonStyle::Text: {
            // A menu entry: text only, lit and nudged right when hovered or focused, with a
            // small marker on its left.
            const Color c = mix(spec.text_color.value_or(theme_.text_dim), theme_.focus, h);
            const float nudge = 10.0f * scale_ * h;
            TextAlign align = spec.align.value_or(TextAlign{0.0f, 0.5f});
            Rect tr = r;
            tr.x += nudge;
            if (h > 0.01f) {
                const float d = 7.0f * scale_;
                const float cx = r.x - 14.0f * scale_ + nudge * 0.5f;
                draw_circle(Rect{cx - d * 0.5f, r.y + r.h * 0.5f - d * 0.5f, d, d}, theme_.focus, Color{0, 0, 0, 0},
                            0.0f, a * h);
                draw_text(tr, spec.text, font, text_size, with_alpha(theme_.focus, 0.35f * h), align, a, false,
                          2.5f * h);
            }
            draw_text(tr, spec.text, font, text_size, scaled(c, press), align, a, true);
            break;
        }
        case ButtonStyle::Tab: {
            const Color c = spec.selected ? theme_.accent : mix(theme_.text_dim, theme_.text, h);
            if (spec.selected || h > 0.01f) {
                draw_rect(r, with_alpha(theme_.button_hover, spec.selected ? 0.8f : 0.5f * h), Color{0, 0, 0, -1},
                          Color{0, 0, 0, 0}, 0.0f, 4.0f, 0.0f, a);
            }
            if (spec.selected) {
                draw_rect(Rect{r.x + r.w * 0.15f, r.y + r.h - 2.5f * scale_, r.w * 0.7f, 2.5f * scale_}, theme_.accent,
                          Color{0, 0, 0, -1}, Color{0, 0, 0, 0}, 0.0f, 1.0f, 0.0f, a);
            }
            draw_text(r, spec.text, font, text_size, c, spec.align.value_or(TextAlign{0.5f, 0.5f}), a, true);
            break;
        }
        case ButtonStyle::Normal:
        case ButtonStyle::Icon: {
            Color fill = spec.color.value_or(theme_.button);
            Color fill2 = spec.color ? scaled(*spec.color, 0.55f) : theme_.button2;
            fill = scaled(mix(fill, theme_.button_hover, 0.6f * h), press);
            fill2 = scaled(mix(fill2, theme_.button_hover, 0.3f * h), press);
            Color border = spec.border.value_or(theme_.button_border);
            if (spec.selected) border = theme_.accent;
            border = mix(border, theme_.focus, h);
            const float bw = theme_.border * (1.0f + 0.6f * h);
            if (spec.circle) {
                if (h > 0.01f) {
                    const float g = 5.0f * scale_ * h;
                    draw_circle(Rect{r.x - g, r.y - g, r.w + 2 * g, r.h + 2 * g}, with_alpha(theme_.focus, 0.18f * h),
                                Color{0, 0, 0, 0}, 0.0f, a);
                }
                draw_circle(r, mix(fill, fill2, 0.4f), border, bw, a);
            } else {
                if (h > 0.01f) {
                    // Soft glow around a lit button.
                    draw_rect(r, Color{0, 0, 0, 0}, Color{0, 0, 0, -1}, with_alpha(theme_.focus, 0.25f * h),
                              4.0f * h, radius + 2.0f, 0.0f, a);
                }
                draw_rect(r, fill, fill2, border, bw, radius, 3.0f, a);
            }
            float icon_box = 0.0f;
            if (!spec.icon.empty()) {
                const float has_caption = spec.caption.empty() ? 0.0f : 1.0f;
                const float side = spec.icon_size ? *spec.icon_size * scale_
                                                  : std::min(r.w, r.h) * (spec.text.empty() ? 0.68f : 0.6f) -
                                                        has_caption * 10.0f * scale_;
                icon_box = side;
                Rect ir{r.x + (r.w - side) * 0.5f, r.y + (r.h - side) * 0.5f - has_caption * 7.0f * scale_, side, side};
                if (!spec.text.empty() && !icon_style) ir.x = r.x + 10.0f * scale_;
                const Color tint = spec.disabled ? Color{0.6f, 0.6f, 0.6f, 1.0f} : lighter(Color{0.92f, 0.92f, 0.92f, 1.0f}, h);
                draw_image(ir, spec.icon, scaled(tint, press), spec.circle ? side * 0.5f : 0.0f, a);
            }
            if (!spec.text.empty()) {
                Rect tr = r;
                TextAlign align = spec.align.value_or(TextAlign{0.5f, 0.5f});
                if (icon_box > 0.0f && !icon_style) {
                    tr.x += icon_box + 16.0f * scale_;
                    tr.w -= icon_box + 22.0f * scale_;
                    if (!spec.align) align = TextAlign{0.0f, 0.5f};
                }
                draw_text(tr, spec.text, font, text_size, mix(text_color, Color{1, 1, 1, 1}, 0.3f * h), align, a, true);
            }
            if (!spec.caption.empty()) {
                draw_text(Rect{r.x, r.y + r.h - 18.0f * scale_, r.w, 14.0f * scale_}, spec.caption, theme_.font, 11.5f,
                          mix(theme_.text, Color{1, 1, 1, 1}, h), TextAlign{0.5f, 0.5f}, a, true);
            }
            if (spec.cooldown > 0.0f) {
                push_clip(inset(r, 1.0f * scale_));
                const float d = std::sqrt(r.w * r.w + r.h * r.h);
                draw_pie(Rect{r.x + (r.w - d) * 0.5f, r.y + (r.h - d) * 0.5f, d, d}, std::clamp(spec.cooldown, 0.0f, 1.0f),
                         Color{0.0f, 0.0f, 0.02f, 0.62f}, a);
                pop_clip();
                if (!spec.cooldown_text.empty()) {
                    draw_text(r, spec.cooldown_text, font, std::max(12.0f, r.h / scale_ * 0.36f), Color{1, 1, 1, 1},
                              TextAlign{0.5f, 0.5f}, a, true, 1.2f);
                }
            }
            if (!spec.hotkey.empty()) {
                draw_text(Rect{r.x, r.y, r.w - 4.0f * scale_, r.h - 2.0f * scale_}, spec.hotkey, theme_.font, 12.0f,
                          Color{1, 1, 1, 0.95f}, TextAlign{1.0f, 1.0f}, a, true, 1.0f);
            }
            break;
        }
    }
    return it;
}

float UiContext::slider(const SliderSpec& spec, bool& changed) {
    changed = false;
    const Rect r = place(spec.box, 420.0f, 38.0f);
    const float a = spec.box.alpha * group_alpha();
    const std::uint32_t id = make_id(spec.box, spec.label);
    const float lo = std::min(spec.min, spec.max), hi = std::max(spec.min, spec.max);
    const float range = hi - lo;
    float value = std::clamp(std::isfinite(spec.value) ? spec.value : lo, lo, hi);

    const bool has_label = !spec.label.empty();
    const float label_w = has_label ? r.w * 0.38f : 0.0f;
    const float value_w = 64.0f * scale_;
    const Rect track_area{r.x + label_w, r.y, std::max(0.0f, r.w - label_w - value_w), r.h};
    const Interaction it = interact(id, r, true, false, true);
    ElementState& st = state(id);
    st.hover += (((it.hovered || it.focused || it.held) ? 1.0f : 0.0f) - st.hover) * std::min(1.0f, dt_ * 14.0f);

    const float knob = 9.0f * scale_;
    const float x0 = track_area.x + knob, x1 = track_area.x + track_area.w - knob;
    float target = value;
    if (it.held && x1 > x0 && range > 0.0f) {
        target = lo + std::clamp((mouse_x_ - x0) / (x1 - x0), 0.0f, 1.0f) * range;
    }
    if (nav_step_ != 0 && nav_step_target_ == id && range > 0.0f) {
        const float step = spec.step > 0.0f ? spec.step : range / 20.0f;
        target = value + static_cast<float>(nav_step_) * step;
    }
    if (spec.step > 0.0f) target = lo + std::round((target - lo) / spec.step) * spec.step;
    target = std::clamp(target, lo, hi);
    if (target != value) {
        value = target;
        changed = true;
    }

    const float h = st.hover;
    if (h > 0.01f) {
        draw_rect(r, with_alpha(theme_.button_hover, 0.45f * h), Color{0, 0, 0, -1}, with_alpha(theme_.focus, 0.6f * h),
                  1.0f, 6.0f, 0.0f, a);
    }
    if (has_label) {
        draw_text(Rect{r.x + 12.0f * scale_, r.y, label_w - 12.0f * scale_, r.h}, spec.label, theme_.font,
                  theme_.text_size * 0.9f, mix(theme_.text_dim, theme_.text, h), TextAlign{0.0f, 0.5f}, a, true);
    }
    const float t = range > 0.0f ? (value - lo) / range : 0.0f;
    const float ty = r.y + r.h * 0.5f, th = 6.0f * scale_;
    const Color accent = spec.color.value_or(theme_.accent);
    draw_rect(Rect{x0, ty - th * 0.5f, x1 - x0, th}, theme_.bar_back, Color{0, 0, 0, -1}, with_alpha(theme_.panel_border, 0.6f),
              1.0f, 3.0f, 0.0f, a);
    draw_rect(Rect{x0, ty - th * 0.5f, (x1 - x0) * t, th}, lighter(accent, 0.1f), scaled(accent, 0.7f),
              Color{0, 0, 0, 0}, 0.0f, 3.0f, 0.0f, a);
    const float kx = x0 + (x1 - x0) * t;
    const float kr = knob * (1.0f + 0.15f * h);
    draw_circle(Rect{kx - kr, ty - kr, 2 * kr, 2 * kr}, mix(Color{0.92f, 0.88f, 0.8f, 1}, Color{1, 1, 1, 1}, h),
                mix(scaled(accent, 0.6f), theme_.focus, h), 2.0f, a);
    std::string number;
    std::string_view shown = spec.display;
    if (shown.empty()) {
        number = (spec.step >= 1.0f || (range >= 10.0f && spec.step == 0.0f)) ? std::format("{}", std::lround(value))
                                                                           : std::format("{:.2f}", value);
        shown = number;
    }
    draw_text(Rect{r.x + r.w - value_w, r.y, value_w - 10.0f * scale_, r.h}, shown, theme_.font,
              theme_.text_size * 0.85f, theme_.text, TextAlign{1.0f, 0.5f}, a, true);
    return value;
}

bool UiContext::toggle(const ToggleSpec& spec, bool& changed) {
    const Rect r = place(spec.box, 420.0f, 38.0f);
    const float a = spec.box.alpha * group_alpha();
    const std::uint32_t id = make_id(spec.box, spec.label);
    const Interaction it = interact(id, r, true, false);
    ElementState& st = state(id);
    st.hover += (((it.hovered || it.focused) ? 1.0f : 0.0f) - st.hover) * std::min(1.0f, dt_ * 14.0f);
    bool value = spec.value;
    changed = it.clicked;
    if (changed) value = !value;
    // The knob slides: `trail` holds its position (0 off, 1 on).
    if (st.trail < 0.0f) st.trail = value ? 1.0f : 0.0f;
    st.trail += ((value ? 1.0f : 0.0f) - st.trail) * std::min(1.0f, dt_ * 16.0f);

    const float h = st.hover;
    if (h > 0.01f) {
        draw_rect(r, with_alpha(theme_.button_hover, 0.45f * h), Color{0, 0, 0, -1}, with_alpha(theme_.focus, 0.6f * h),
                  1.0f, 6.0f, 0.0f, a);
    }
    draw_text(Rect{r.x + 12.0f * scale_, r.y, r.w * 0.7f, r.h}, spec.label, theme_.font, theme_.text_size * 0.9f,
              mix(theme_.text_dim, theme_.text, h), TextAlign{0.0f, 0.5f}, a, true);
    const float sw = 46.0f * scale_, sh = 24.0f * scale_;
    const Rect pill{r.x + r.w - sw - 10.0f * scale_, r.y + (r.h - sh) * 0.5f, sw, sh};
    const Color on = theme_.accent;
    draw_rect(pill, mix(theme_.bar_back, scaled(on, 0.8f), st.trail), Color{0, 0, 0, -1},
              mix(theme_.panel_border, theme_.focus, h), 1.5f, sh / scale_ * 0.5f, 0.0f, a);
    const float d = sh - 6.0f * scale_;
    const float kx = pill.x + 3.0f * scale_ + (sw - 6.0f * scale_ - d) * st.trail;
    draw_circle(Rect{kx, pill.y + 3.0f * scale_, d, d}, Color{0.95f, 0.93f, 0.9f, 1}, Color{0, 0, 0, 0.3f}, 1.0f, a);
    return value;
}

void UiContext::image(const ImageSpec& spec) {
    const Rect r = place(spec.box, 64.0f, 64.0f);
    const float a = spec.box.alpha * group_alpha();
    const float radius = spec.circle ? std::min(r.w, r.h) * 0.5f : spec.radius * scale_;
    draw_image(r, spec.src, spec.tint.value_or(Color{}), radius, a);
    if (spec.border && spec.border_width > 0.0f) {
        if (spec.circle) {
            draw_circle(r, Color{0, 0, 0, 0}, *spec.border, spec.border_width, a);
        } else {
            draw_rect(r, Color{0, 0, 0, 0}, Color{0, 0, 0, -1}, *spec.border, spec.border_width, spec.radius, 0.0f, a);
        }
    }
}

void UiContext::circle(const CircleSpec& spec) {
    const Rect r = place(spec.box, 12.0f, 12.0f);
    const float a = spec.box.alpha * group_alpha();
    draw_circle(r, spec.fill.value_or(theme_.accent), spec.border.value_or(Color{0, 0, 0, 0}), spec.border_width, a);
}

// ---- End of frame: hover and navigation for the next one ------------------------------------

void UiContext::end_frame() {
    while (!groups_.empty()) end_group();
    hover_prev_ = hover_now_;
    hover_now_ = 0;
    mouse_over_prev_ = mouse_over_now_;
    mouse_over_now_ = false;
    modal_prev_ = modal_now_;
    modal_now_ = false;
    if (!mouse_down_) active_ = 0;
    activate_ = 0;
    nav_step_ = 0;
    nav_step_target_ = 0;
    if (mouse_valid_) {
        last_mouse_x_ = mouse_x_;
        last_mouse_y_ = mouse_y_;
    }

    nav_active_ = !focusables_.empty();
    if (!nav_active_) {
        focus_ = 0;
    } else {
        const auto find = [this](std::uint32_t id) {
            return std::find_if(focusables_.begin(), focusables_.end(), [id](const Focusable& f) { return f.id == id; });
        };
        if (find(focus_) == focusables_.end()) focus_ = focusables_.front().id;

        // Directions: 0 up, 1 down, 2 left, 3 right.
        int dir = -1;
        bool activate = false, next = false, prev = false;
        if (input_ != nullptr) {
            const Input& in = *input_;
            if (in.key_pressed(Key::Up) || any_gamepad_pressed(in, GamepadButton::DpadUp)) dir = 0;
            if (in.key_pressed(Key::Down) || any_gamepad_pressed(in, GamepadButton::DpadDown)) dir = 1;
            if (in.key_pressed(Key::Left) || any_gamepad_pressed(in, GamepadButton::DpadLeft)) dir = 2;
            if (in.key_pressed(Key::Right) || any_gamepad_pressed(in, GamepadButton::DpadRight)) dir = 3;
            if (in.key_pressed(Key::Tab)) {
                const bool shift = in.key_down(Key::LeftShift) || in.key_down(Key::RightShift);
                (shift ? prev : next) = true;
            }
            activate = in.key_pressed(Key::Enter) || in.key_pressed(Key::KeypadEnter) || in.key_pressed(Key::Space) ||
                       any_gamepad_pressed(in, GamepadButton::South);
            // Left stick: a push moves once, holding it repeats.
            const float sx = any_gamepad_axis(in, GamepadAxis::LeftX), sy = any_gamepad_axis(in, GamepadAxis::LeftY);
            int stick = -1;
            if (std::fabs(sy) > 0.55f && std::fabs(sy) >= std::fabs(sx)) stick = sy < 0.0f ? 0 : 1;
            if (std::fabs(sx) > 0.55f && std::fabs(sx) > std::fabs(sy)) stick = sx < 0.0f ? 2 : 3;
            if (stick < 0) {
                stick_dir_ = -1;
            } else if (stick != stick_dir_) {
                stick_dir_ = stick;
                stick_repeat_ = 0.38f;
                if (dir < 0) dir = stick;
            } else {
                stick_repeat_ -= dt_;
                if (stick_repeat_ <= 0.0f) {
                    stick_repeat_ = 0.12f;
                    if (dir < 0) dir = stick;
                }
            }
        }
        const auto cur = find(focus_);
        if (activate) activate_ = focus_;
        if ((dir == 2 || dir == 3) && cur->slider) {
            nav_step_ = dir == 2 ? -1 : 1;
            nav_step_target_ = focus_;
        } else if (next || prev) {
            const auto n = static_cast<std::ptrdiff_t>(focusables_.size());
            const std::ptrdiff_t i = (cur - focusables_.begin() + (next ? 1 : n - 1)) % n;
            focus_ = focusables_[static_cast<std::size_t>(i)].id;
        } else if (dir >= 0) {
            // Nearest element in that direction (distance across the direction counts double).
            const float cx = cur->rect.x + cur->rect.w * 0.5f, cy = cur->rect.y + cur->rect.h * 0.5f;
            float best = 1e30f;
            std::uint32_t best_id = 0;
            for (const Focusable& f : focusables_) {
                if (f.id == focus_) continue;
                const float dx = f.rect.x + f.rect.w * 0.5f - cx, dy = f.rect.y + f.rect.h * 0.5f - cy;
                const float along = dir == 0 ? -dy : dir == 1 ? dy : dir == 2 ? -dx : dx;
                const float across = (dir <= 1) ? std::fabs(dx) : std::fabs(dy);
                if (along <= 1.0f) continue;
                const float score = along + 2.0f * across;
                if (score < best) {
                    best = score;
                    best_id = f.id;
                }
            }
            if (best_id == 0 && dir <= 1) {
                // Wrap around a vertical list: the farthest element the other way.
                float extreme = dir == 1 ? 1e30f : -1e30f;
                for (const Focusable& f : focusables_) {
                    const float y = f.rect.y + f.rect.h * 0.5f;
                    if ((dir == 1 && y < extreme) || (dir == 0 && y > extreme)) {
                        extreme = y;
                        best_id = f.id;
                    }
                }
            }
            if (best_id != 0) focus_ = best_id;
        }
    }
    focusables_.clear();

    // Forget elements not seen for a while (about two seconds at 60 Hz).
    if (frame_number_ % 256 == 0) {
        std::erase_if(states_, [this](const auto& kv) { return frame_number_ - kv.second.seen > 120; });
    }
}

}  // namespace engine::ui
