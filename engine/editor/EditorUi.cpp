#include "editor/EditorUi.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <vector>

namespace engine::editor::ui {
namespace {
ImFont* g_regular = nullptr;
ImFont* g_semibold = nullptr;
}  // namespace

const Theme& theme() {
    static const Theme t;
    return t;
}

void init_fonts() {
    ImFontAtlas* atlas = ImGui::GetIO().Fonts;
    g_regular = atlas->Fonts.Size > 2 ? atlas->Fonts[2] : nullptr;
    g_semibold = atlas->Fonts.Size > 3 ? atlas->Fonts[3] : g_regular;
}

ImFont* regular() { return g_regular; }
ImFont* semibold() { return g_semibold; }

float display_scale() {
    const float s = ImGui::GetStyle().FontScaleMain;
    return s > 0.0f ? 1.0f / s : 1.0f;
}

void push_font(ImFont* font, float points) { ImGui::PushFont(font, points * display_scale()); }
void pop_font() { ImGui::PopFont(); }

void apply_style() {
    const Theme& t = theme();
    ImGuiStyle& s = ImGui::GetStyle();
    ImGui::StyleColorsLight(&s);
    s.WindowRounding = 12.0f;
    s.ChildRounding = 10.0f;
    s.FrameRounding = 8.0f;
    s.PopupRounding = 10.0f;
    s.GrabRounding = 6.0f;
    s.ScrollbarRounding = 6.0f;
    s.TabRounding = 8.0f;
    s.WindowBorderSize = 0.0f;
    s.PopupBorderSize = 1.0f;
    s.FrameBorderSize = 0.0f;
    s.WindowPadding = ImVec2(14.0f, 12.0f);
    s.FramePadding = ImVec2(10.0f, 6.0f);
    s.ItemSpacing = ImVec2(8.0f, 8.0f);
    s.ScrollbarSize = 8.0f;
    ImVec4* c = s.Colors;
    auto col = [](ImU32 v) { return ImGui::ColorConvertU32ToFloat4(v); };
    c[ImGuiCol_Text] = col(t.text);
    c[ImGuiCol_TextDisabled] = col(t.muted);
    c[ImGuiCol_WindowBg] = col(t.panel);
    c[ImGuiCol_ChildBg] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_PopupBg] = col(t.panel);
    c[ImGuiCol_Border] = col(t.border);
    c[ImGuiCol_FrameBg] = col(t.bubble);
    c[ImGuiCol_FrameBgHovered] = col(t.selected);
    c[ImGuiCol_FrameBgActive] = col(t.selected);
    c[ImGuiCol_TitleBg] = col(t.panel);
    c[ImGuiCol_TitleBgActive] = col(t.panel);
    c[ImGuiCol_TitleBgCollapsed] = col(t.panel);
    c[ImGuiCol_MenuBarBg] = col(t.panel);
    c[ImGuiCol_ScrollbarBg] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_ScrollbarGrab] = col(IM_COL32(212, 212, 216, 255));
    c[ImGuiCol_ScrollbarGrabHovered] = col(IM_COL32(180, 180, 186, 255));
    c[ImGuiCol_ScrollbarGrabActive] = col(IM_COL32(150, 150, 156, 255));
    c[ImGuiCol_Button] = col(t.bubble);
    c[ImGuiCol_ButtonHovered] = col(t.selected);
    c[ImGuiCol_ButtonActive] = col(IM_COL32(226, 226, 230, 255));
    c[ImGuiCol_Header] = col(t.selected);
    c[ImGuiCol_HeaderHovered] = col(t.hover);
    c[ImGuiCol_HeaderActive] = col(t.selected);
    c[ImGuiCol_Separator] = col(t.border);
    c[ImGuiCol_CheckMark] = col(t.send_active);
    c[ImGuiCol_SliderGrab] = col(t.send_active);
    c[ImGuiCol_SliderGrabActive] = col(t.accent);
    c[ImGuiCol_TextSelectedBg] = ImVec4(0.15f, 0.39f, 0.92f, 0.25f);
    c[ImGuiCol_ResizeGrip] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_PlotLines] = col(t.muted);
    c[ImGuiCol_PlotHistogram] = col(t.accent);
}

void draw_icon(ImDrawList* dl, Icon icon, ImVec2 c, float s, ImU32 col, float th) {
    const float h = s * 0.5f;
    auto P = [&](float x, float y) { return ImVec2(c.x + x * s, c.y + y * s); };
    switch (icon) {
        case Icon::Chat: {
            dl->AddRect(P(-0.5f, -0.46f), P(0.5f, 0.28f), col, s * 0.24f, 0, th);
            dl->PathClear();
            dl->PathLineTo(P(-0.22f, 0.27f));
            dl->PathLineTo(P(-0.3f, 0.5f));
            dl->PathLineTo(P(0.0f, 0.28f));
            dl->PathStroke(col, 0, th);
            break;
        }
        case Icon::History: {
            dl->PathClear();
            dl->PathArcTo(c, h * 0.95f, 3.55f, 3.55f + 5.5f, 24);
            dl->PathStroke(col, 0, th);
            dl->AddLine(P(0.0f, -0.24f), P(0.0f, 0.0f), col, th);
            dl->AddLine(P(0.0f, 0.0f), P(0.2f, 0.13f), col, th);
            dl->PathClear();  // the arrow head at the open end of the arc
            dl->PathLineTo(P(-0.5f, -0.33f));
            dl->PathLineTo(P(-0.5f, -0.05f));
            dl->PathLineTo(P(-0.22f, -0.05f));
            dl->PathStroke(col, 0, th);
            break;
        }
        case Icon::NewChat: {
            dl->PathClear();
            dl->PathLineTo(P(0.12f, -0.46f));
            dl->PathLineTo(P(-0.3f, -0.46f));
            dl->PathArcTo(P(-0.3f + 0.0f, -0.3f), s * 0.16f, -1.5708f, -3.1416f, 6);
            dl->PathLineTo(P(-0.46f, 0.3f));
            dl->PathArcTo(P(-0.3f, 0.3f), s * 0.16f, 3.1416f, 1.5708f, 6);
            dl->PathLineTo(P(0.3f, 0.46f));
            dl->PathArcTo(P(0.3f, 0.3f), s * 0.16f, 1.5708f, 0.0f, 6);
            dl->PathLineTo(P(0.46f, -0.05f));
            dl->PathStroke(col, 0, th);
            dl->AddLine(P(-0.05f, 0.08f), P(0.42f, -0.4f), col, th * 1.4f);
            dl->AddLine(P(-0.12f, 0.15f), P(-0.05f, 0.08f), col, th * 1.4f);
            break;
        }
        case Icon::Plus:
            dl->AddLine(P(-0.42f, 0.0f), P(0.42f, 0.0f), col, th);
            dl->AddLine(P(0.0f, -0.42f), P(0.0f, 0.42f), col, th);
            break;
        case Icon::ArrowUp:
            dl->AddLine(P(0.0f, 0.42f), P(0.0f, -0.4f), col, th * 1.2f);
            dl->PathClear();
            dl->PathLineTo(P(-0.32f, -0.1f));
            dl->PathLineTo(P(0.0f, -0.42f));
            dl->PathLineTo(P(0.32f, -0.1f));
            dl->PathStroke(col, 0, th * 1.2f);
            break;
        case Icon::Stop: dl->AddRectFilled(P(-0.36f, -0.36f), P(0.36f, 0.36f), col, s * 0.12f); break;
        case Icon::ChevronRight:
            dl->PathClear();
            dl->PathLineTo(P(-0.18f, -0.34f));
            dl->PathLineTo(P(0.18f, 0.0f));
            dl->PathLineTo(P(-0.18f, 0.34f));
            dl->PathStroke(col, 0, th);
            break;
        case Icon::ChevronDown:
            dl->PathClear();
            dl->PathLineTo(P(-0.34f, -0.16f));
            dl->PathLineTo(P(0.0f, 0.2f));
            dl->PathLineTo(P(0.34f, -0.16f));
            dl->PathStroke(col, 0, th);
            break;
        case Icon::Game:
            dl->AddRect(P(-0.5f, -0.28f), P(0.5f, 0.3f), col, s * 0.3f, 0, th);
            dl->AddLine(P(-0.26f, 0.0f), P(-0.06f, 0.0f), col, th);
            dl->AddLine(P(-0.16f, -0.1f), P(-0.16f, 0.1f), col, th);
            dl->AddCircleFilled(P(0.18f, -0.02f), s * 0.05f, col);
            dl->AddCircleFilled(P(0.3f, 0.08f), s * 0.05f, col);
            break;
        case Icon::Document:
            dl->PathClear();
            dl->PathLineTo(P(0.22f, -0.5f));
            dl->PathLineTo(P(-0.34f, -0.5f));
            dl->PathLineTo(P(-0.34f, 0.5f));
            dl->PathLineTo(P(0.34f, 0.5f));
            dl->PathLineTo(P(0.34f, -0.36f));
            dl->PathLineTo(P(0.22f, -0.5f));
            dl->PathLineTo(P(0.22f, -0.36f));
            dl->PathLineTo(P(0.34f, -0.36f));
            dl->PathStroke(col, 0, th);
            dl->AddLine(P(-0.16f, -0.06f), P(0.16f, -0.06f), col, th);
            dl->AddLine(P(-0.16f, 0.16f), P(0.16f, 0.16f), col, th);
            break;
        case Icon::Code:
            dl->PathClear();
            dl->PathLineTo(P(-0.26f, -0.3f));
            dl->PathLineTo(P(-0.56f, 0.0f));
            dl->PathLineTo(P(-0.26f, 0.3f));
            dl->PathStroke(col, 0, th);
            dl->PathClear();
            dl->PathLineTo(P(0.26f, -0.3f));
            dl->PathLineTo(P(0.56f, 0.0f));
            dl->PathLineTo(P(0.26f, 0.3f));
            dl->PathStroke(col, 0, th);
            dl->AddLine(P(0.1f, -0.38f), P(-0.1f, 0.38f), col, th);
            break;
        case Icon::Close:
            dl->AddLine(P(-0.3f, -0.3f), P(0.3f, 0.3f), col, th);
            dl->AddLine(P(-0.3f, 0.3f), P(0.3f, -0.3f), col, th);
            break;
        case Icon::Folder:
            dl->PathClear();
            dl->PathLineTo(P(-0.5f, -0.3f));
            dl->PathLineTo(P(-0.5f, 0.36f));
            dl->PathLineTo(P(0.5f, 0.36f));
            dl->PathLineTo(P(0.5f, -0.2f));
            dl->PathLineTo(P(0.05f, -0.2f));
            dl->PathLineTo(P(-0.05f, -0.34f));
            dl->PathLineTo(P(-0.5f, -0.34f));
            dl->PathStroke(col, ImDrawFlags_Closed, th);
            break;
        case Icon::File:
            dl->AddRect(P(-0.34f, -0.46f), P(0.34f, 0.46f), col, s * 0.08f, 0, th);
            break;
        case Icon::Image:
            dl->AddRect(P(-0.46f, -0.38f), P(0.46f, 0.38f), col, s * 0.08f, 0, th);
            dl->AddCircle(P(0.18f, -0.14f), s * 0.08f, col, 0, th);
            dl->PathClear();
            dl->PathLineTo(P(-0.46f, 0.3f));
            dl->PathLineTo(P(-0.12f, -0.02f));
            dl->PathLineTo(P(0.16f, 0.24f));
            dl->PathLineTo(P(0.28f, 0.12f));
            dl->PathLineTo(P(0.46f, 0.3f));
            dl->PathStroke(col, 0, th);
            break;
        case Icon::Copy:
            dl->AddRect(P(-0.1f, -0.1f), P(0.42f, 0.44f), col, s * 0.08f, 0, th);
            dl->PathClear();
            dl->PathLineTo(P(-0.22f, 0.2f));
            dl->PathLineTo(P(-0.42f, 0.2f));
            dl->PathLineTo(P(-0.42f, -0.44f));
            dl->PathLineTo(P(0.2f, -0.44f));
            dl->PathLineTo(P(0.2f, -0.26f));
            dl->PathStroke(col, 0, th);
            break;
        case Icon::Trash:
            dl->AddLine(P(-0.44f, -0.28f), P(0.44f, -0.28f), col, th);
            dl->AddLine(P(-0.14f, -0.28f), P(-0.14f, -0.44f), col, th);
            dl->AddLine(P(0.14f, -0.28f), P(0.14f, -0.44f), col, th);
            dl->AddLine(P(-0.14f, -0.44f), P(0.14f, -0.44f), col, th);
            dl->PathClear();
            dl->PathLineTo(P(-0.32f, -0.28f));
            dl->PathLineTo(P(-0.26f, 0.46f));
            dl->PathLineTo(P(0.26f, 0.46f));
            dl->PathLineTo(P(0.32f, -0.28f));
            dl->PathStroke(col, 0, th);
            break;
        case Icon::Menu:
            for (float y : {-0.28f, 0.0f, 0.28f}) dl->AddLine(P(-0.4f, y), P(0.4f, y), col, th);
            break;
        case Icon::Cube: {
            // An isometric cube (the Scene tab).
            const ImVec2 top(P(0.0f, -0.44f)), right(P(0.4f, -0.22f)), left(P(-0.4f, -0.22f));
            const ImVec2 mid(P(0.0f, 0.0f)), right_b(P(0.4f, 0.24f)), left_b(P(-0.4f, 0.24f)), bottom(P(0.0f, 0.46f));
            dl->PathClear();
            dl->PathLineTo(top);
            dl->PathLineTo(right);
            dl->PathLineTo(right_b);
            dl->PathLineTo(bottom);
            dl->PathLineTo(left_b);
            dl->PathLineTo(left);
            dl->PathStroke(col, ImDrawFlags_Closed, th);
            dl->AddLine(left, mid, col, th);
            dl->AddLine(right, mid, col, th);
            dl->AddLine(mid, bottom, col, th);
            break;
        }
        case Icon::Sparkle: {
            // A four-pointed star and two small dots (particles).
            dl->PathClear();
            dl->PathLineTo(P(-0.1f, -0.46f));
            dl->PathLineTo(P(0.0f, -0.12f));
            dl->PathLineTo(P(0.24f, -0.02f));
            dl->PathLineTo(P(0.0f, 0.08f));
            dl->PathLineTo(P(-0.1f, 0.42f));
            dl->PathLineTo(P(-0.2f, 0.08f));
            dl->PathLineTo(P(-0.44f, -0.02f));
            dl->PathLineTo(P(-0.2f, -0.12f));
            dl->PathStroke(col, ImDrawFlags_Closed, th);
            dl->AddCircleFilled(P(0.32f, -0.34f), th * 0.9f, col);
            dl->AddCircleFilled(P(0.34f, 0.34f), th * 0.7f, col);
            break;
        }
        case Icon::Check:
            dl->PathClear();
            dl->PathLineTo(P(-0.38f, 0.02f));
            dl->PathLineTo(P(-0.12f, 0.28f));
            dl->PathLineTo(P(0.4f, -0.3f));
            dl->PathStroke(col, 0, th * 1.2f);
            break;
        case Icon::Reload:
            dl->PathClear();
            dl->PathArcTo(c, h * 0.8f, 0.6f, 0.6f + 4.9f, 20);
            dl->PathStroke(col, 0, th);
            dl->PathClear();
            dl->PathLineTo(P(0.3f, -0.5f));
            dl->PathLineTo(P(0.42f, -0.2f));
            dl->PathLineTo(P(0.1f, -0.22f));
            dl->PathStroke(col, 0, th);
            break;
    }
}

bool icon_button(const char* id, Icon icon, float size, float icon_size, ImU32 color, float rounding) {
    const ImVec2 p = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton(id, ImVec2(size, size));
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (hovered) dl->AddRectFilled(p, ImVec2(p.x + size, p.y + size), theme().hover, rounding);
    draw_icon(dl, icon, ImVec2(p.x + size * 0.5f, p.y + size * 0.5f), icon_size, color);
    return ImGui::IsItemClicked();
}

bool pill(const char* label, bool selected, bool enabled) {
    const Theme& t = theme();
    push_font(regular(), 14.0f);
    const ImVec2 ts = ImGui::CalcTextSize(label, nullptr, true);
    const ImVec2 size(ts.x + 24.0f, 30.0f);
    const ImVec2 p = ImGui::GetCursorScreenPos();
    ImGui::BeginDisabled(!enabled);
    const bool clicked = ImGui::InvisibleButton(label, size);
    ImGui::EndDisabled();
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (selected) {
        dl->AddRectFilled(p, ImVec2(p.x + size.x, p.y + size.y), t.send_active, 15.0f);
    } else if (hovered && enabled) {
        dl->AddRectFilled(p, ImVec2(p.x + size.x, p.y + size.y), t.hover, 15.0f);
    }
    const ImU32 col = selected ? IM_COL32(255, 255, 255, 255) : (enabled ? t.text : t.faint);
    dl->AddText(ImVec2(p.x + 12.0f, p.y + (size.y - ts.y) * 0.5f), col, label);
    pop_font();
    return clicked && enabled;
}

void corner_masks(ImDrawList* dl, ImVec2 mn, ImVec2 mx, float r, ImU32 color, bool top, bool bottom) {
    constexpr float kPi = 3.14159265f;
    constexpr int kSteps = 14;
    // The part of the corner square outside the quarter circle: a fan of triangles from the
    // square's corner to the arc.
    auto corner = [&](ImVec2 corner_pos, ImVec2 centre, float a0, float a1) {
        ImVec2 prev(centre.x + std::cos(a0) * r, centre.y + std::sin(a0) * r);
        for (int i = 1; i <= kSteps; ++i) {
            const float a = a0 + (a1 - a0) * static_cast<float>(i) / static_cast<float>(kSteps);
            const ImVec2 p(centre.x + std::cos(a) * r, centre.y + std::sin(a) * r);
            dl->AddTriangleFilled(corner_pos, prev, p, color);
            prev = p;
        }
    };
    if (top) {
        corner(mn, ImVec2(mn.x + r, mn.y + r), kPi * 1.5f, kPi);
        corner(ImVec2(mx.x, mn.y), ImVec2(mx.x - r, mn.y + r), kPi * 1.5f, kPi * 2.0f);
    }
    if (bottom) {
        corner(ImVec2(mn.x, mx.y), ImVec2(mn.x + r, mx.y - r), kPi, kPi * 0.5f);
        corner(mx, ImVec2(mx.x - r, mx.y - r), 0.0f, kPi * 0.5f);
    }
}

std::string pretty_model_name(std::string_view id) {
    if (id.empty()) return {};
    std::string_view s = id;
    if (!s.starts_with("claude-")) return std::string(id);
    s.remove_prefix(7);
    std::vector<std::string> parts;
    for (std::size_t pos = 0; pos <= s.size();) {
        const std::size_t dash = s.find('-', pos);
        const std::size_t end = dash == std::string_view::npos ? s.size() : dash;
        parts.emplace_back(s.substr(pos, end - pos));
        if (dash == std::string_view::npos) break;
        pos = dash + 1;
    }
    std::string name = "Claude";
    std::string version;
    for (const std::string& p : parts) {
        const bool numeric = !p.empty() && std::all_of(p.begin(), p.end(), [](char ch) { return std::isdigit(static_cast<unsigned char>(ch)); });
        if (numeric && p.size() >= 6) continue;  // a date
        if (numeric) {
            version += (version.empty() ? "" : ".") + p;
        } else if (!p.empty()) {
            std::string w = p;
            w[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(w[0])));
            name += " " + w;
        }
    }
    if (!version.empty()) name += " " + version;
    return name;
}

std::string time_ago(long long s) {
    if (s < 60) return "just now";
    if (s < 3600) return std::to_string(s / 60) + " min ago";
    if (s < 86400) return std::to_string(s / 3600) + " h ago";
    return std::to_string(s / 86400) + (s / 86400 == 1 ? " day ago" : " days ago");
}

}  // namespace engine::editor::ui
