// Game UI (engine/ui/UiContext.h; engine/scripting/README.md "Game UI"). Immediate mode: call
// the functions every frame from on_update; what is not called is not shown. Every element
// takes one table of options:
//
//   placement (UI units of a 1280 x 720 screen, scaled to the window):
//     anchor = "top_left" | "top" | "top_right" | "left" | "center" | "right" | "bottom_left" |
//              "bottom" | "bottom_right"   where in its parent (the screen, or a group) it sits
//     x, y   offset from the anchor        w, h   size        alpha   0..1
//     id     tells apart two elements with the same text
//   colors: "#rrggbb", "#rrggbbaa", or { r, g, b [, a] } in 0..1
//
//   ui.panel{ fill, fill2 (gradient bottom), border, border_width, radius, shadow, image }
//   ui.begin_group{ ...panel options, background = bool, layout = "vertical" | "horizontal" |
//       "grid", spacing, padding, columns, menu = bool, modal = bool, clip = bool, title,
//       title_size }  ...  ui.end_group()
//   ui.group(options, function() ... end)    begin_group, the function, end_group
//   ui.text{ text, size, font, color, align = "left" | "center" | "right", valign = "top" |
//       "middle" | "bottom", shadow = bool, outline, wrap = bool }  (or ui.text("...", options))
//       Text may switch color inline: "{#ffcc00}Aria:{} hello".
//   ui.bar{ value (0..1), color, color2, back, border, label, label_size, radius, smooth = bool,
//       segments }
//   ui.button{ text, icon (image), icon_size, font, text_size, style = "normal" | "text" |
//       "icon" | "tab", align, color, text_color, border, radius, circle = bool, disabled,
//       selected, hotkey, cooldown (0..1), cooldown_text, caption } -> clicked, hovered
//   ui.slider{ label, value, min, max, step, display, color } -> value, changed
//   ui.toggle{ label, value } -> value, changed
//   ui.image{ src, size, tint, radius, circle = bool, border, border_width }
//   ui.circle{ size, fill, border, border_width }
//   ui.mouse_over() -> bool     the mouse is over the UI (skip the game's own clicks)
//   ui.size() -> w, h           the screen in UI units
//   ui.navigating() -> bool     a menu group is shown (arrows, Enter and the gamepad drive it)
//   ui.set_theme{ text, text_dim, accent, panel, panel2, panel_border, button, button2,
//       button_hover, button_border, focus, disabled, bar_back, shadow, radius, border,
//       text_size, font, title_font }
//   game.quit()                 ends the game after this frame

#include <cmath>
#include <format>

#include "core/Log.h"
#include "scripting/bindings/Bindings.h"
#include "ui/UiContext.h"

namespace engine::bindings {
namespace {

std::string normalize(std::string_view name) {
    std::string out;
    out.reserve(name.size());
    for (char c : name) {
        if (c == '_' || c == ' ' || c == '-') continue;
        out += static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    }
    return out;
}

[[noreturn]] void fail(std::string_view fn, std::string_view message) {
    throw sol::error(std::format("ui.{}: {}", fn, message));
}

std::optional<float> number(const sol::table& t, const char* key, std::string_view fn) {
    const sol::object o = t[key];
    if (!o.valid() || o.get_type() == sol::type::lua_nil) return std::nullopt;
    if (o.get_type() != sol::type::number) fail(fn, std::format("{} must be a number", key));
    const double v = o.as<double>();
    if (!std::isfinite(v)) fail(fn, std::format("{} must be a finite number", key));
    return static_cast<float>(v);
}

bool flag(const sol::table& t, const char* key, bool fallback) {
    const sol::object o = t[key];
    if (!o.valid() || o.get_type() == sol::type::lua_nil) return fallback;
    return o.as<bool>();
}

std::string_view str(const sol::table& t, const char* key, std::string_view fn) {
    const sol::object o = t[key];
    if (!o.valid() || o.get_type() == sol::type::lua_nil) return {};
    if (o.get_type() == sol::type::string) return o.as<std::string_view>();
    if (o.get_type() == sol::type::number) fail(fn, std::format("{} must be a string (use tostring for numbers)", key));
    fail(fn, std::format("{} must be a string", key));
}

int hex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::optional<ui::Color> color(const sol::table& t, const char* key, std::string_view fn) {
    const sol::object o = t[key];
    if (!o.valid() || o.get_type() == sol::type::lua_nil) return std::nullopt;
    if (o.get_type() == sol::type::string) {
        const std::string_view s = o.as<std::string_view>();
        std::string_view h = s.starts_with('#') ? s.substr(1) : s;
        float v[4] = {1, 1, 1, 1};
        if (h.size() == 3) {
            for (int i = 0; i < 3; ++i) {
                const int d = hex(h[static_cast<std::size_t>(i)]);
                if (d < 0) fail(fn, std::format("{} \"{}\" is not a color", key, s));
                v[i] = static_cast<float>(d * 17) / 255.0f;
            }
        } else if (h.size() == 6 || h.size() == 8) {
            for (std::size_t i = 0; i < h.size() / 2; ++i) {
                const int a = hex(h[2 * i]), b = hex(h[2 * i + 1]);
                if (a < 0 || b < 0) fail(fn, std::format("{} \"{}\" is not a color", key, s));
                v[i] = static_cast<float>(a * 16 + b) / 255.0f;
            }
        } else {
            fail(fn, std::format("{} \"{}\" is not a color: use \"#rrggbb\" or \"#rrggbbaa\"", key, s));
        }
        return ui::Color{v[0], v[1], v[2], v[3]};
    }
    if (o.get_type() == sol::type::table) {
        const sol::table c = o.as<sol::table>();
        const auto comp = [&](int i, float fallback) {
            const sol::object x = c[i];
            return x.get_type() == sol::type::number ? static_cast<float>(x.as<double>()) : fallback;
        };
        return ui::Color{comp(1, 1), comp(2, 1), comp(3, 1), comp(4, 1)};
    }
    fail(fn, std::format("{} must be a color (\"#rrggbb\" or {{r, g, b, a}})", key));
}

void anchor(std::string_view name, float& ax, float& ay, std::string_view fn) {
    const std::string n = normalize(name);
    struct A {
        const char* name;
        float x, y;
    };
    static constexpr A kAnchors[] = {
        {"topleft", 0, 0},       {"top", 0.5f, 0},         {"topcenter", 0.5f, 0},    {"topright", 1, 0},
        {"left", 0, 0.5f},       {"centerleft", 0, 0.5f},  {"center", 0.5f, 0.5f},   {"middle", 0.5f, 0.5f},
        {"right", 1, 0.5f},      {"centerright", 1, 0.5f}, {"bottomleft", 0, 1},      {"bottom", 0.5f, 1},
        {"bottomcenter", 0.5f, 1}, {"bottomright", 1, 1},
    };
    for (const A& a : kAnchors) {
        if (n == a.name) {
            ax = a.x;
            ay = a.y;
            return;
        }
    }
    fail(fn, std::format("unknown anchor \"{}\"; expected top_left, top, top_right, left, center, right, "
                         "bottom_left, bottom or bottom_right",
                         name));
}

ui::Box box(const sol::table& t, std::string_view fn, bool size_is_square = false) {
    ui::Box b;
    b.id = str(t, "id", fn);
    b.x = number(t, "x", fn);
    b.y = number(t, "y", fn);
    b.w = number(t, "w", fn);
    b.h = number(t, "h", fn);
    if (size_is_square) {
        if (const auto s = number(t, "size", fn)) {
            if (!b.w) b.w = s;
            if (!b.h) b.h = s;
        }
    }
    if (const std::string_view a = str(t, "anchor", fn); !a.empty()) anchor(a, b.anchor_x, b.anchor_y, fn);
    b.alpha = std::clamp(number(t, "alpha", fn).value_or(1.0f), 0.0f, 1.0f);
    for (const char* key : {"w", "h"}) {
        const std::optional<float>& v = key[0] == 'w' ? b.w : b.h;
        if (v && *v < 0.0f) fail(fn, std::format("{} must not be negative", key));
    }
    return b;
}

std::optional<ui::TextAlign> text_align(const sol::table& t, std::string_view fn, float default_y) {
    const std::string_view h = str(t, "align", fn), v = str(t, "valign", fn);
    if (h.empty() && v.empty()) return std::nullopt;
    ui::TextAlign a{0.0f, default_y};
    if (!h.empty()) {
        const std::string n = normalize(h);
        if (n == "left") a.x = 0.0f;
        else if (n == "center" || n == "centre") a.x = 0.5f;
        else if (n == "right") a.x = 1.0f;
        else fail(fn, std::format("align \"{}\": expected left, center or right", h));
    }
    if (!v.empty()) {
        const std::string n = normalize(v);
        if (n == "top") a.y = 0.0f;
        else if (n == "middle" || n == "center") a.y = 0.5f;
        else if (n == "bottom") a.y = 1.0f;
        else fail(fn, std::format("valign \"{}\": expected top, middle or bottom", v));
    }
    return a;
}

std::optional<std::uint8_t> font(const ui::UiContext& ctx, const sol::table& t, std::string_view fn) {
    const std::string_view name = str(t, "font", fn);
    if (name.empty()) return std::nullopt;
    const auto i = ctx.font_index(name);
    if (!i) fail(fn, std::format("unknown font \"{}\"; fonts are \"default\", \"bold\" and those of game.json ui.fonts", name));
    return i;
}

ui::PanelSpec panel_spec(const sol::table& t, std::string_view fn) {
    ui::PanelSpec p;
    p.box = box(t, fn);
    p.fill = color(t, "fill", fn);
    p.fill2 = color(t, "fill2", fn);
    p.border = color(t, "border", fn);
    p.border_width = number(t, "border_width", fn);
    p.radius = number(t, "radius", fn);
    p.shadow = std::max(0.0f, number(t, "shadow", fn).value_or(0.0f));
    p.image = str(t, "image", fn);
    p.block = flag(t, "block", true);
    return p;
}

sol::table require_table(const sol::object& o, std::string_view fn) {
    if (o.get_type() != sol::type::table) fail(fn, "expected a table of options, e.g. ui." + std::string(fn) + "{ ... }");
    return o.as<sol::table>();
}

}  // namespace

void bind_ui(ScriptHost::Impl& host) {
    sol::table api = host.lua.create_named_table("ui");
    ui::UiContext* ctx = host.context.ui;

    api["panel"] = [ctx](sol::object o) {
        const sol::table t = require_table(o, "panel");
        if (ctx) ctx->panel(panel_spec(t, "panel"));
    };
    const auto begin_group = [ctx](sol::object o) {
        const std::string_view fn = "begin_group";
        const sol::table t = require_table(o, fn);
        ui::GroupSpec g;
        g.panel = panel_spec(t, fn);
        g.background = flag(t, "background", false);
        if (const std::string_view l = str(t, "layout", fn); !l.empty()) {
            const std::string n = normalize(l);
            if (n == "vertical") g.layout = ui::Layout::Vertical;
            else if (n == "horizontal") g.layout = ui::Layout::Horizontal;
            else if (n == "grid") g.layout = ui::Layout::Grid;
            else if (n == "none") g.layout = ui::Layout::None;
            else fail(fn, std::format("layout \"{}\": expected vertical, horizontal, grid or none", l));
        }
        g.spacing = number(t, "spacing", fn).value_or(8.0f);
        g.padding = number(t, "padding", fn).value_or(0.0f);
        g.columns = std::max(1, static_cast<int>(number(t, "columns", fn).value_or(1.0f)));
        g.menu = flag(t, "menu", false);
        g.modal = flag(t, "modal", false);
        g.clip = flag(t, "clip", false);
        g.title = str(t, "title", fn);
        g.title_size = number(t, "title_size", fn).value_or(24.0f);
        if (ctx) ctx->begin_group(g);
    };
    api["begin_group"] = begin_group;
    api["end_group"] = [ctx] {
        if (ctx && !ctx->end_group()) throw sol::error("ui.end_group: no group is open (call ui.begin_group first)");
    };
    api["group"] = [ctx, begin_group](sol::object o, sol::protected_function body) {
        begin_group(o);
        const sol::protected_function_result r = body();
        if (ctx) ctx->end_group();
        if (!r.valid()) {
            const sol::error e = r;
            throw sol::error(e.what());
        }
    };
    api["text"] = [ctx](sol::object first, sol::object second) {
        const std::string_view fn = "text";
        sol::table t;
        std::string_view text;
        if (first.get_type() == sol::type::string || first.get_type() == sol::type::number) {
            if (second.get_type() == sol::type::table) t = second.as<sol::table>();
            text = first.get_type() == sol::type::string ? first.as<std::string_view>() : std::string_view{};
            if (first.get_type() == sol::type::number) fail(fn, "the text must be a string (use tostring for numbers)");
        } else {
            t = require_table(first, fn);
            text = str(t, "text", fn);
        }
        if (!ctx) return;
        ui::TextSpec s;
        s.text = text;
        if (t.valid()) {
            s.box = box(t, fn);
            s.font = font(*ctx, t, fn);
            s.size = number(t, "size", fn);
            s.color = color(t, "color", fn);
            s.align = text_align(t, fn, s.box.anchor_y);
            s.shadow = flag(t, "shadow", true);
            s.outline = number(t, "outline", fn).value_or(0.0f);
            s.wrap = flag(t, "wrap", false);
        }
        ctx->text(s);
    };
    api["bar"] = [ctx](sol::object o) {
        const std::string_view fn = "bar";
        const sol::table t = require_table(o, fn);
        ui::BarSpec s;
        s.box = box(t, fn);
        s.value = number(t, "value", fn).value_or(1.0f);
        s.color = color(t, "color", fn);
        s.color2 = color(t, "color2", fn);
        s.back = color(t, "back", fn);
        s.border = color(t, "border", fn);
        s.label = str(t, "label", fn);
        s.label_size = number(t, "label_size", fn);
        s.radius = number(t, "radius", fn);
        s.smooth = flag(t, "smooth", true);
        s.segments = static_cast<int>(std::clamp(number(t, "segments", fn).value_or(0.0f), 0.0f, 100.0f));
        if (ctx) ctx->bar(s);
    };
    api["button"] = [ctx](sol::object o) {
        const std::string_view fn = "button";
        const sol::table t = require_table(o, fn);
        ui::ButtonSpec s;
        s.box = box(t, fn);
        s.text = str(t, "text", fn);
        s.icon = str(t, "icon", fn);
        s.icon_size = number(t, "icon_size", fn);
        s.size = number(t, "text_size", fn);
        if (const std::string_view st = str(t, "style", fn); !st.empty()) {
            const std::string n = normalize(st);
            if (n == "normal") s.style = ui::ButtonStyle::Normal;
            else if (n == "text") s.style = ui::ButtonStyle::Text;
            else if (n == "icon") s.style = ui::ButtonStyle::Icon;
            else if (n == "tab") s.style = ui::ButtonStyle::Tab;
            else fail(fn, std::format("style \"{}\": expected normal, text, icon or tab", st));
        }
        s.align = text_align(t, fn, 0.5f);
        s.color = color(t, "color", fn);
        s.text_color = color(t, "text_color", fn);
        s.border = color(t, "border", fn);
        s.radius = number(t, "radius", fn);
        s.circle = flag(t, "circle", false);
        s.disabled = flag(t, "disabled", false);
        s.selected = flag(t, "selected", false);
        s.hotkey = str(t, "hotkey", fn);
        s.cooldown = number(t, "cooldown", fn).value_or(0.0f);
        s.cooldown_text = str(t, "cooldown_text", fn);
        s.caption = str(t, "caption", fn);
        if (!ctx) return std::make_tuple(false, false);
        s.font = font(*ctx, t, fn);
        const ui::Interaction it = ctx->button(s);
        return std::make_tuple(it.clicked, it.hovered || it.focused);
    };
    api["slider"] = [ctx](sol::object o) {
        const std::string_view fn = "slider";
        const sol::table t = require_table(o, fn);
        ui::SliderSpec s;
        s.box = box(t, fn);
        s.label = str(t, "label", fn);
        s.min = number(t, "min", fn).value_or(0.0f);
        s.max = number(t, "max", fn).value_or(1.0f);
        s.value = number(t, "value", fn).value_or(s.min);
        s.step = std::max(0.0f, number(t, "step", fn).value_or(0.0f));
        s.display = str(t, "display", fn);
        s.color = color(t, "color", fn);
        bool changed = false;
        const float v = ctx ? ctx->slider(s, changed) : s.value;
        return std::make_tuple(static_cast<double>(v), changed);
    };
    api["toggle"] = [ctx](sol::object o) {
        const std::string_view fn = "toggle";
        const sol::table t = require_table(o, fn);
        ui::ToggleSpec s;
        s.box = box(t, fn);
        s.label = str(t, "label", fn);
        s.value = flag(t, "value", false);
        bool changed = false;
        const bool v = ctx ? ctx->toggle(s, changed) : s.value;
        return std::make_tuple(v, changed);
    };
    api["image"] = [ctx](sol::object o) {
        const std::string_view fn = "image";
        const sol::table t = require_table(o, fn);
        ui::ImageSpec s;
        s.box = box(t, fn, true);
        s.src = str(t, "src", fn);
        if (s.src.empty()) fail(fn, "src (the image's path in the game, e.g. \"assets/ui/portrait.png\") is required");
        s.tint = color(t, "tint", fn);
        s.radius = number(t, "radius", fn).value_or(0.0f);
        s.circle = flag(t, "circle", false);
        s.border = color(t, "border", fn);
        s.border_width = number(t, "border_width", fn).value_or(s.border ? 2.0f : 0.0f);
        if (ctx) ctx->image(s);
    };
    api["circle"] = [ctx](sol::object o) {
        const std::string_view fn = "circle";
        const sol::table t = require_table(o, fn);
        ui::CircleSpec s;
        s.box = box(t, fn, true);
        s.fill = color(t, "fill", fn);
        s.border = color(t, "border", fn);
        s.border_width = number(t, "border_width", fn).value_or(s.border ? 1.5f : 0.0f);
        if (ctx) ctx->circle(s);
    };
    api["mouse_over"] = [ctx] { return ctx != nullptr && ctx->mouse_over(); };
    api["navigating"] = [ctx] { return ctx != nullptr && ctx->navigating(); };
    api["size"] = [ctx] {
        return ctx ? std::make_tuple(static_cast<double>(ctx->width_units()), static_cast<double>(ctx->height_units()))
                   : std::make_tuple(static_cast<double>(ui::kReferenceWidth), static_cast<double>(ui::kReferenceHeight));
    };
    api["set_theme"] = [ctx](sol::object o) {
        const std::string_view fn = "set_theme";
        const sol::table t = require_table(o, fn);
        if (!ctx) return;
        ui::Theme& th = ctx->theme();
        const struct {
            const char* key;
            ui::Color* c;
        } colors[] = {{"text", &th.text},       {"text_dim", &th.text_dim},         {"accent", &th.accent},
                      {"panel", &th.panel},     {"panel2", &th.panel2},             {"panel_border", &th.panel_border},
                      {"button", &th.button},   {"button2", &th.button2},           {"button_hover", &th.button_hover},
                      {"button_border", &th.button_border}, {"focus", &th.focus}, {"disabled", &th.disabled},
                      {"bar_back", &th.bar_back}, {"shadow", &th.shadow}};
        for (const auto& c : colors) {
            if (const auto v = color(t, c.key, fn)) *c.c = *v;
        }
        if (const auto v = number(t, "radius", fn)) th.radius = std::max(0.0f, *v);
        if (const auto v = number(t, "border", fn)) th.border = std::max(0.0f, *v);
        if (const auto v = number(t, "text_size", fn)) th.text_size = std::max(4.0f, *v);
        if (const auto f = font(*ctx, t, fn)) th.font = *f;
        if (const std::string_view name = str(t, "title_font", fn); !name.empty()) {
            const auto i = ctx->font_index(name);
            if (!i) fail(fn, std::format("unknown font \"{}\"", name));
            th.title_font = *i;
        }
    };

    sol::table game = host.lua.create_named_table("game");
    game["quit"] = [&host] {
        if (host.context.request_quit) {
            host.context.request_quit();
        } else {
            ENGINE_LOG_WARN("game.quit(): not available here");
        }
    };
}

}  // namespace engine::bindings
