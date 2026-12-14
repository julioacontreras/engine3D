#include "editor/CurveWidgets.h"

#include <algorithm>
#include <cmath>

#include <imgui.h>

#include "editor/EditorUi.h"
#include "editor/ParticleEditing.h"

namespace engine::editor {
namespace {

constexpr float kGraphHeight = 96.0f;
constexpr float kBarHeight = 22.0f;
constexpr float kMarker = 6.0f;

// Linear to display (sRGB-ish), clamped: for drawing only.
ImU32 display_color(const glm::vec3& linear) {
    auto enc = [](float c) { return std::pow(std::clamp(c, 0.0f, 1.0f), 1.0f / 2.2f); };
    return ImGui::ColorConvertFloat4ToU32(ImVec4(enc(linear.x), enc(linear.y), enc(linear.z), 1.0f));
}

// Selected key and the key being dragged, kept in the window's state storage under the widget's id.
struct KeyState {
    ImGuiStorage* storage;
    ImGuiID sel_id, drag_id;
    int selected() const { return storage->GetInt(sel_id, 0); }
    void select(int i) { storage->SetInt(sel_id, i); }
    int dragging() const { return storage->GetInt(drag_id, -1); }
    void drag(int i) { storage->SetInt(drag_id, i); }
};

KeyState key_state() {
    return {ImGui::GetStateStorage(), ImGui::GetID("##selected"), ImGui::GetID("##dragging")};
}

}  // namespace

bool curve_editor(const char* id, fx::Curve& c, float lo, float hi, float view_lo, float view_hi, const char* unit) {
    bool changed = false;
    ImGui::PushID(id);
    KeyState st = key_state();
    if (c.count == 0) c = fx::Curve::constant(std::clamp(1.0f, lo, hi));
    float top = view_hi, bottom = view_lo;
    for (std::uint32_t i = 0; i < c.count; ++i) {
        const float v = c.keys[i].value;
        top = std::max(top, v + std::abs(v) * 0.1f);
        bottom = std::min(bottom, v - std::abs(v) * 0.1f);
    }
    top = std::min(top, hi);
    bottom = std::max(bottom, lo);
    const float span = std::max(top - bottom, 1e-4f);

    const ui::Theme& t = ui::theme();
    const float width = std::max(ImGui::GetContentRegionAvail().x, 120.0f);
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    const ImVec2 p1(p0.x + width, p0.y + kGraphHeight);
    ImGui::InvisibleButton("##graph", ImVec2(width, kGraphHeight), ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p0, p1, t.code_bg, 6.0f);
    dl->AddRect(p0, p1, t.border, 6.0f);
    auto to_screen = [&](float tt, float v) {
        return ImVec2(p0.x + tt * width, p1.y - (v - bottom) / span * kGraphHeight);
    };
    // Grid: quarters of the age, and the value 1 (the neutral multiplier) when shown.
    for (int k = 1; k < 4; ++k) {
        const float x = p0.x + width * static_cast<float>(k) / 4.0f;
        dl->AddLine(ImVec2(x, p0.y), ImVec2(x, p1.y), t.border);
    }
    if (bottom < 1.0f && top > 1.0f) {
        const float y = to_screen(0.0f, 1.0f).y;
        dl->AddLine(ImVec2(p0.x, y), ImVec2(p1.x, y), t.faint);
    }
    // The baked samples, as the GPU interpolates them.
    const auto baked = fx::bake(c);
    for (int i = 0; i < 64; ++i) {
        const float a = static_cast<float>(i) / 64.0f, b = static_cast<float>(i + 1) / 64.0f;
        dl->AddLine(to_screen(a, fx::sample_baked(baked, a)), to_screen(b, fx::sample_baked(baked, b)), t.accent, 2.0f);
    }
    // Keys.
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    int hovered_key = -1;
    for (std::uint32_t i = 0; i < c.count; ++i) {
        const ImVec2 k = to_screen(c.keys[i].t, c.keys[i].value);
        if (hovered && std::abs(mouse.x - k.x) <= kMarker + 2.0f && std::abs(mouse.y - k.y) <= kMarker + 2.0f) hovered_key = static_cast<int>(i);
    }
    for (std::uint32_t i = 0; i < c.count; ++i) {
        const ImVec2 k = to_screen(c.keys[i].t, c.keys[i].value);
        const bool sel = static_cast<int>(i) == st.selected();
        dl->AddCircleFilled(k, kMarker, sel ? t.accent : t.panel);
        dl->AddCircle(k, kMarker, static_cast<int>(i) == hovered_key ? t.text : t.accent, 0, 1.6f);
    }
    auto mouse_value = [&] {
        const float tt = (mouse.x - p0.x) / width;
        const float v = bottom + (p1.y - mouse.y) / kGraphHeight * span;
        return std::pair<float, float>(std::clamp(tt, 0.0f, 1.0f), std::clamp(v, lo, hi));
    };
    if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && hovered_key >= 0) {
        st.select(hovered_key);
        st.drag(hovered_key);
    } else if (hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && hovered_key < 0) {
        const auto [tt, v] = mouse_value();
        const int k = add_curve_key(c, tt, v, lo, hi);
        if (k >= 0) {
            st.select(k);
            changed = true;
        }
    } else if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right) && hovered_key >= 0 && c.count > 1) {
        remove_curve_key(c, hovered_key);
        st.select(0);
        changed = true;
    }
    if (st.dragging() >= 0) {
        if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 1.0f)) {
            const auto [tt, v] = mouse_value();
            const int k = set_curve_key(c, st.dragging(), tt, v, lo, hi);
            st.drag(k);
            st.select(k);
            changed = true;
        } else if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            st.drag(-1);
        }
    }
    if (hovered) {
        if (hovered_key >= 0) {
            ImGui::SetTooltip("age %.2f: %.3g%s\nDrag to move, right-click to remove", c.keys[hovered_key].t, c.keys[hovered_key].value, unit);
        } else {
            ImGui::SetTooltip("Double-click to add a key (%u of %zu)", c.count, fx::kMaxCurveKeys);
        }
    }
    // The selected key's exact values.
    int sel = std::clamp(st.selected(), 0, static_cast<int>(c.count) - 1);
    float tt = c.keys[sel].t, v = c.keys[sel].value;
    ImGui::SetNextItemWidth(width * 0.3f);
    const bool tc = ImGui::DragFloat("##t", &tt, 0.005f, 0.0f, 1.0f, "age %.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(width * 0.35f);
    const bool vc = ImGui::DragFloat("##v", &v, std::max(span, 0.01f) / 200.0f, lo, hi, "%.3g", ImGuiSliderFlags_AlwaysClamp);
    if (tc || vc) {
        st.select(set_curve_key(c, sel, tt, v, lo, hi));
        changed = true;
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(c.count <= 1);
    if (ImGui::SmallButton("Constant")) {
        c = fx::Curve::constant(v);
        st.select(0);
        changed = true;
    }
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("One value over the whole lifetime");
    ImGui::PopID();
    return changed;
}

bool gradient_editor(const char* id, fx::Gradient& g) {
    bool changed = false;
    ImGui::PushID(id);
    KeyState st = key_state();
    if (g.count == 0) g = fx::Gradient::constant(glm::vec3(1.0f));
    const ui::Theme& t = ui::theme();
    const float width = std::max(ImGui::GetContentRegionAvail().x, 120.0f);
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    const float h = kBarHeight + kMarker * 2.0f + 4.0f;
    ImGui::InvisibleButton("##bar", ImVec2(width, h), ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 b1(p0.x + width, p0.y + kBarHeight);
    constexpr int kSteps = 48;
    for (int i = 0; i < kSteps; ++i) {
        const float a = static_cast<float>(i) / kSteps, b = static_cast<float>(i + 1) / kSteps;
        const ImU32 ca = display_color(g.evaluate(a)), cb = display_color(g.evaluate(b));
        dl->AddRectFilledMultiColor(ImVec2(p0.x + a * width, p0.y), ImVec2(p0.x + b * width, b1.y), ca, cb, cb, ca);
    }
    dl->AddRect(p0, b1, t.border);
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    int hovered_key = -1;
    for (std::uint32_t i = 0; i < g.count; ++i) {
        const float x = p0.x + g.keys[i].t * width;
        if (hovered && std::abs(mouse.x - x) <= kMarker + 2.0f && mouse.y >= b1.y - 4.0f) hovered_key = static_cast<int>(i);
    }
    for (std::uint32_t i = 0; i < g.count; ++i) {
        const float x = p0.x + g.keys[i].t * width;
        const ImVec2 a(x, b1.y + 1.0f), l(x - kMarker, b1.y + kMarker * 2.0f + 2.0f), r(x + kMarker, b1.y + kMarker * 2.0f + 2.0f);
        dl->AddTriangleFilled(a, r, l, display_color(g.keys[i].color));
        const bool sel = static_cast<int>(i) == st.selected();
        dl->AddTriangle(a, r, l, sel ? t.accent : static_cast<int>(i) == hovered_key ? t.text : t.muted, sel ? 2.0f : 1.2f);
    }
    const float mouse_t = std::clamp((mouse.x - p0.x) / width, 0.0f, 1.0f);
    if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && hovered_key >= 0) {
        st.select(hovered_key);
        st.drag(hovered_key);
    } else if (hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && hovered_key < 0) {
        const int k = add_gradient_key(g, mouse_t, g.evaluate(mouse_t));
        if (k >= 0) {
            st.select(k);
            changed = true;
        }
    } else if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right) && hovered_key >= 0 && g.count > 1) {
        remove_gradient_key(g, hovered_key);
        st.select(0);
        changed = true;
    }
    if (st.dragging() >= 0) {
        if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 1.0f)) {
            const int d = st.dragging();
            const int k = set_gradient_key(g, d, mouse_t, g.keys[d].color);
            st.drag(k);
            st.select(k);
            changed = true;
        } else if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            st.drag(-1);
        }
    }
    if (hovered) {
        ImGui::SetTooltip(hovered_key >= 0 ? "Drag to move, right-click to remove" : "Double-click to add a color (%u of %zu)", g.count,
                          fx::kMaxCurveKeys);
    }
    const int sel = std::clamp(st.selected(), 0, static_cast<int>(g.count) - 1);
    glm::vec3 color = g.keys[sel].color;
    float tt = g.keys[sel].t;
    const bool cc = ImGui::ColorEdit3("##color", &color.x, ImGuiColorEditFlags_HDR | ImGuiColorEditFlags_Float | ImGuiColorEditFlags_NoInputs);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Linear color; above 1 glows (HDR, feeds the bloom)");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(width * 0.3f);
    const bool tc = ImGui::DragFloat("##t", &tt, 0.005f, 0.0f, 1.0f, "age %.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(width * 0.3f);
    float brightness = std::max({color.x, color.y, color.z});
    const float before = brightness;
    const bool bc = ImGui::DragFloat("##hdr", &brightness, 0.01f, 0.0f, 100.0f, "x %.2f", ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Brightness (the largest component): above 1 is HDR");
    if (bc && before > 0.0f) color *= brightness / before;
    if (bc && before <= 0.0f) color = glm::vec3(brightness);
    if (cc || tc || bc) {
        st.select(set_gradient_key(g, sel, tt, color));
        changed = true;
    }
    ImGui::PopID();
    return changed;
}

}  // namespace engine::editor
